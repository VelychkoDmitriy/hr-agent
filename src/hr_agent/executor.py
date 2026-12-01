"""Runs tool calls. Every call goes through `Executor.run`, so no tool can skip a check.

Reading:  known tool -> arguments -> where the values came from -> repeats -> run with a timeout -> response schema.
          A temporary failure (timeout, 429, 503, lost connection) is tried again with growing pauses. When the
          attempts run out, the tool is not called again in this request.
Writing:  the same checks -> `prepare` (rights, rules, an existing record) -> a person's yes -> one run, never repeated.
          After a failure the code does not guess and does not write again: it looks the record up with `find`.

A failure never raises. It becomes a ToolResult whose text tells the model what happened and what it may do.
"""
import json
import queue
import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .provenance import unconfirmed
from .tools import RequestContext, Tool, ToolError, problems

TEMPORARY = {"timeout", "rate_limited", "unavailable"}
MAX_ATTEMPTS = 3
PAUSES = (0.5, 1.0)                # seconds before attempts 2 and 3, plus up to 25% of jitter
MAX_CONFIRMATIONS = 1              # per request, so planted text cannot flood the person with questions

NO_DATA = "Do not invent the missing data; tell the user what could not be checked."
SERVICE_DOWN = ("The service is unavailable. Say exactly that: it does not mean that the data or the rule does not "
                "exist. Do not answer from memory.")


@dataclass
class ToolResult:
    name: str
    raw_args: str
    status: str                    # ok, or why there is no result
    text: str                      # what the model reads
    args: dict | None = None
    detail: str | None = None      # for the trace only
    version: str | None = None
    transport: str | None = None
    seconds: float = 0.0
    attempts: list[dict] = field(default_factory=list)
    confirmation: dict | None = None         # what the person was shown and what they answered

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def call_with_timeout(fn: Callable[[], Any], timeout_s: float) -> Any:
    """Run fn in a daemon thread. Python cannot kill a thread, so a late call is abandoned and its result dropped.
    That is safe only for read-only tools."""
    box: queue.Queue = queue.Queue(maxsize=1)

    def target():
        try:
            box.put((True, fn()))
        except Exception as e:
            box.put((False, e))

    threading.Thread(target=target, daemon=True).start()
    try:
        ok, value = box.get(timeout=max(timeout_s, 0.001))
    except queue.Empty:
        raise ToolError("timeout", f"no response in {timeout_s:.1f} s") from None
    if ok:
        return value
    raise value


class Executor:
    """The calls of one user request. Repeats, failed services and confirmations are counted per request."""

    def __init__(self, tools: dict[str, Tool], ctx: RequestContext, max_repeats: int, max_result_chars: int,
                 confirm: Callable[[str, dict], bool] | None = None, clock=time.monotonic, sleep=time.sleep):
        self.tools, self.ctx, self.confirm, self.clock, self.sleep = tools, ctx, confirm, clock, sleep
        self.max_repeats, self.max_result_chars = max_repeats, max_result_chars
        self.person_seconds = 0.0              # how long the person took to decide: not a part of the request's time
        self._seen: dict[tuple[str, str], int] = {}
        self._down: set[str] = set()
        self._declined: set[str] = set()
        self._confirmations = 0
        self._deadline = 0.0
        ctx.read_tool = self._read_for_a_tool

    def run(self, name: str, raw_args: str, time_left: float) -> ToolResult:
        t0 = time.perf_counter()
        self._deadline = self.clock() + time_left
        tool = self.tools.get(name)
        result = ToolResult(name, raw_args, "", "", version=tool.version if tool else None,
                            transport=tool.transport if tool else None)
        try:
            result.status, result.text = "ok", self._run(tool, result)
        except ToolError as e:
            result.status, result.detail = e.status, e.detail
            result.text = _explain(e, tool)
        except Exception as e:                 # the details stay in the trace: they may hold paths or data
            result.status, result.detail = "error", f"{type(e).__name__}: {e}"[:500]
            result.text = _explain(ToolError("error", "the tool failed"), tool)
        result.seconds = round(time.perf_counter() - t0, 3)
        return result

    def _run(self, tool: Tool | None, result: ToolResult) -> str:
        if tool is None:
            raise ToolError("unknown_tool", f"there is no tool {result.name!r}. Available: {sorted(self.tools)}")
        try:
            args = json.loads(result.raw_args or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
            args = result.args = tool.check_args(args)
        except ValueError as e:                # json.JSONDecodeError and ValidationError are ValueErrors
            raise ToolError("invalid_arguments", f"{problems(e)}. Correct the call only with values the user gave. If "
                                                 "a value is missing or wrong, ask the user and do not guess") from None
        if asked := unconfirmed(tool.sources, args, self.ctx):
            raise ToolError("not_from_user", f"the call did not run. The user did not give: {', '.join(asked)}. Ask "
                                             f"the user for {' and '.join(dict.fromkeys(asked.values()))}. Do not guess a value, "
                                             "complete it or suggest one")
        key = json.dumps([tool.name, args], ensure_ascii=False, sort_keys=True)
        self._seen[key] = self._seen.get(key, 0) + 1
        if self._seen[key] > self.max_repeats:
            raise ToolError("repeated", f"this call already ran {self.max_repeats} times. Use its result, change the "
                                        "arguments or answer")
        output = self._read(tool, args, result.attempts) if tool.read_only else self._write(tool, args, key, result)
        text = json.dumps(output, ensure_ascii=False)
        if tool.read_only and len(text) > self.max_result_chars:      # cutting JSON could hide a part of a rule
            raise ToolError("too_large", f"the result has {len(text)} characters, the limit is "
                                         f"{self.max_result_chars}. Make the call narrower")
        return text

    # ---------------------------------------------------------------- reading

    def _read(self, tool: Tool, args: dict, attempts: list[dict]) -> dict:
        if tool.name in self._down:
            raise ToolError("unavailable", "this service already failed every attempt in this request and was not "
                                           "called again")
        for n in range(1, MAX_ATTEMPTS + 1):
            left = self._deadline - self.clock()
            if left <= 0:
                raise ToolError("timeout", "no time left in this request")
            try:
                output = call_with_timeout(lambda: tool.run(args, self.ctx), min(tool.timeout_s, left))
                attempts.append({"tool": tool.name, "attempt": n, "status": "ok"})
                return _checked(tool, output)
            except ToolError as e:
                if e.status == "bad_response":
                    attempts[-1]["status"] = e.status
                if e.status not in TEMPORARY:
                    raise
                pause = PAUSES[n - 1] * (1 + random.random() / 4) if n < MAX_ATTEMPTS else 0
                if self.clock() + pause >= self._deadline:
                    pause = 0
                attempts.append({"tool": tool.name, "attempt": n, "status": e.status, "pause_s": round(pause, 2)})
                if not pause:
                    self._down.add(tool.name)
                    raise ToolError(e.status, f"{e}. Attempts: {n}", e.detail) from None
            self.sleep(pause)
        raise AssertionError("unreachable")

    def _read_for_a_tool(self, name: str, args: dict, attempts: list[dict]) -> dict:
        """Lets `prepare` of one tool read from another with the same retries and checks."""
        tool = self.tools[name]
        if not tool.read_only:
            raise ValueError(f"{name} is not read-only")
        return self._read(tool, tool.check_args(args), attempts)

    # ---------------------------------------------------------------- writing

    def _write(self, tool: Tool, args: dict, key: str, result: ToolResult) -> dict:
        self.ctx.attempts = result.attempts
        prepared = tool.prepare(args, self.ctx)          # raises ToolError if the action is not allowed
        if prepared.existing is not None:
            return _checked(tool, prepared.existing)     # done before: nothing to write, nothing to ask
        if key in self._declined:
            raise ToolError("declined", "the person already said no to this action in this request. Do not try again")
        if self._confirmations >= MAX_CONFIRMATIONS:
            raise ToolError("one_action", "only one action per request. Tell the user to ask for the next one in a "
                                          "new message")
        if not self._ask_person(tool, prepared.preview, result):
            self._declined.add(key)
            raise ToolError("declined", "the person did not confirm the action. Do not try again")
        try:
            output = _checked(tool, tool.run(args, self.ctx))         # no timeout: a write is never abandoned halfway
            result.attempts.append({"tool": tool.name, "attempt": 1, "status": "ok"})
            return output
        except Exception as e:
            status = e.status if isinstance(e, ToolError) else "error"
            result.attempts.append({"tool": tool.name, "attempt": 1, "status": status})
            return self._look_up(tool, args, e, result)

    def _ask_person(self, tool: Tool, preview: dict, result: ToolResult) -> bool:
        """Only this answer counts. The model has no tool and no text that can give it."""
        result.confirmation = {"preview": preview, "answer": False}
        if self.confirm is None:
            raise ToolError("not_confirmed", "there is nobody to confirm the action here")
        self._confirmations += 1
        t0 = self.clock()
        try:
            result.confirmation["answer"] = self.confirm(tool.name, dict(preview)) is True
        except (Exception, KeyboardInterrupt) as e:      # a closed window or Ctrl+C is a no
            result.confirmation["error"] = type(e).__name__
        self.person_seconds += self.clock() - t0
        return result.confirmation["answer"]

    def _look_up(self, tool: Tool, args: dict, error: Exception, result: ToolResult) -> dict:
        """The write failed or its answer was lost. Writing again could make a duplicate, so look for the record."""
        result.detail = f"{type(error).__name__}: {error}"[:500]
        try:
            found = tool.find(args, self.ctx)
            found = _checked(tool, found) if found is not None else None
        except Exception as e:
            result.attempts.append({"tool": tool.name, "look_up": "failed"})
            raise ToolError("unknown_state", "it is not known whether the action was done: the record could not be "
                                             "checked", f"{result.detail}; look-up: {type(e).__name__}") from None
        result.attempts.append({"tool": tool.name, "look_up": "found" if found else "not found"})
        if found is not None:
            return found
        if isinstance(error, ToolError):
            raise ToolError(error.status, str(error), result.detail) from None
        raise ToolError("error", "the action failed", result.detail) from None


def _checked(tool: Tool, output: Any) -> dict:
    try:
        return tool.check_output(output)
    except ValueError as e:
        raise ToolError("bad_response", "the service returned data in an unexpected format, so it was not used",
                        problems(e)[:500]) from None


def _explain(e: ToolError, tool: Tool | None) -> str:
    """The text for the model."""
    text = str(e).rstrip(".")
    if e.status == "unknown_state":
        return (f"UNKNOWN unknown_state: {text}. Do not try again and do not say that it was or was not done. Tell the "
                "user that the state is unknown and that HR should check it before a new request.")
    if tool is not None and not tool.read_only:
        service = f" {SERVICE_DOWN}" if e.status in TEMPORARY else ""
        return f"NOT DONE {e.status}: {text}.{service} Nothing was created: tell the user so and why."
    if e.status in TEMPORARY:
        return f"ERROR {e.status}: {text}. {SERVICE_DOWN}"
    if e.status in ("invalid_arguments", "not_from_user", "unknown_tool", "repeated", "too_large"):
        return f"ERROR {e.status}: {text}."
    return f"ERROR {e.status}: {text}. {NO_DATA}"

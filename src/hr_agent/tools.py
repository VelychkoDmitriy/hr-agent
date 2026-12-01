"""Tool contract and the executor: every call goes through `Executor.run`, so no tool can skip a check.

unknown tool -> arguments -> where their values came from -> run with a timeout -> response schema. A failure never raises: it becomes a ToolResult
whose text tells the model what went wrong and what it may do.
"""
import json
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from pydantic import BaseModel, ValidationError

from .provenance import unconfirmed


class ToolError(Exception):
    """An expected failure. `status` goes to the trace, the message goes to the model."""

    def __init__(self, status: str, message: str):
        super().__init__(message)
        self.status = status


@dataclass
class RequestContext:
    """State of one user request. The model cannot write to it."""
    user_text: str                                             # only what the person wrote
    caller_id: str | None = None                               # the signed-in user, set by the application
    today: date = field(default_factory=date.today)
    sources: dict[str, dict] = field(default_factory=dict)     # "S1" -> the chunk a search returned
    seen_ids: set[str] = field(default_factory=set)            # employee codes the HR system itself returned


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    version: str
    input_schema: dict
    check_args: Callable[[dict], dict]           # raises ValueError
    check_output: Callable[[Any], dict]          # raises ValueError
    run: Callable[[dict, RequestContext], Any]
    timeout_s: float
    sources: dict[str, str]                      # parameter -> where its value may come from, see provenance.py
    read_only: bool = True
    transport: str = "local"

    def spec(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.input_schema}}


def local_tool(name: str, description: str, version: str, args: type[BaseModel], output: type[BaseModel],
               run: Callable[[dict, RequestContext], Any], timeout_s: float, sources: dict[str, str],
               read_only: bool = True) -> Tool:
    """A tool whose arguments and response are Pydantic models (both must forbid extra fields)."""
    for model in (args, output):
        if model.model_config.get("extra") != "forbid":
            raise ValueError(f"{name}: {model.__name__} must forbid extra fields")
    return Tool(name=name, description=description, version=version, input_schema=args.model_json_schema(),
                check_args=lambda a: args.model_validate(a).model_dump(mode="json"),
                check_output=lambda o: output.model_validate(o).model_dump(mode="json"),
                run=run, timeout_s=timeout_s, sources=sources, read_only=read_only)


@dataclass
class ToolResult:
    name: str
    raw_args: str
    status: str            # ok | unknown_tool | invalid_arguments | not_from_user | timeout | error | bad_response | repeated | not_run
    text: str              # what the model reads
    args: dict | None = None
    detail: str | None = None      # for the trace only
    version: str | None = None
    transport: str | None = None
    seconds: float = 0.0

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def problems(e: ValueError) -> str:
    if isinstance(e, ValidationError):
        return "; ".join(f"{'.'.join(map(str, x['loc'])) or 'arguments'}: {x['msg']}" for x in e.errors()[:5])
    return str(e)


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
    """Runs the calls of one request. A new one is made for every request, so repeats are counted per request."""

    def __init__(self, tools: dict[str, Tool], ctx: RequestContext, max_repeats: int, max_result_chars: int):
        self.tools, self.ctx = tools, ctx
        self.max_repeats, self.max_result_chars = max_repeats, max_result_chars
        self._seen: dict[tuple[str, str], int] = {}

    def run(self, name: str, raw_args: str, time_left: float) -> ToolResult:
        t0 = time.perf_counter()
        result = self._run(name, raw_args, time_left)
        result.seconds = round(time.perf_counter() - t0, 3)
        return result

    def _run(self, name: str, raw_args: str, time_left: float) -> ToolResult:
        tool = self.tools.get(name)
        if tool is None:
            return ToolResult(name, raw_args, "unknown_tool",
                              f"ERROR unknown_tool: there is no tool {name!r}. Available: {sorted(self.tools)}.")

        def result(status: str, text: str, args: dict | None = None, detail: str | None = None) -> ToolResult:
            return ToolResult(name, raw_args, status, text, args, detail, tool.version, tool.transport)

        try:
            args = json.loads(raw_args or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
            args = tool.check_args(args)
        except ValueError as e:                       # json.JSONDecodeError and ValidationError are ValueErrors
            return result("invalid_arguments",
                          f"ERROR invalid_arguments: {problems(e)}. Correct the call only with values the user gave. "
                          "If a value is missing or wrong, ask the user and do not guess.")

        if asked := unconfirmed(tool.sources, args, self.ctx):
            return result("not_from_user",
                          f"ERROR not_from_user: the call did not run. The user did not give: {', '.join(asked)}. Ask "
                          f"the user for {' and '.join(asked.values())}. Do not guess a value, complete it or suggest "
                          "one.", args)

        key = (name, json.dumps(args, ensure_ascii=False, sort_keys=True))
        self._seen[key] = self._seen.get(key, 0) + 1
        if self._seen[key] > self.max_repeats:
            return result("repeated", f"ERROR repeated: this call already ran {self.max_repeats} times. Use its "
                                      "result, change the arguments or answer.", args)

        try:
            if tool.read_only:
                output = call_with_timeout(lambda: tool.run(args, self.ctx), min(tool.timeout_s, time_left))
            else:                                     # never abandoned halfway: it must finish and report
                output = tool.run(args, self.ctx)
        except ToolError as e:
            return result(e.status, f"ERROR {e.status}: {e}. Do not invent the missing data; tell the user what "
                                    "could not be checked.", args)
        except Exception as e:                        # the details stay in the trace: they may hold paths or data
            return result("error", "ERROR error: the tool failed. Do not invent the missing data; tell the user what "
                                   "could not be checked.", args, f"{type(e).__name__}: {e}"[:500])

        try:
            output = tool.check_output(output)
        except ValueError as e:
            return result("bad_response", "ERROR bad_response: the service returned data in an unexpected format, so "
                                          "it was not used. Do not guess the data; tell the user.", args,
                          problems(e)[:500])
        text = json.dumps(output, ensure_ascii=False)
        if len(text) > self.max_result_chars:         # cutting JSON could hide a part of a rule without a trace
            return result("too_large", f"ERROR too_large: the result has {len(text)} characters, the limit is "
                                       f"{self.max_result_chars}. Make the call narrower.", args)
        return result("ok", text, args)


def lint(tools: dict[str, Tool]) -> list[str]:
    """Problems in tool descriptions: too short, no 'when not to use it', a parameter without a description."""
    found = []
    for t in tools.values():
        if len(t.description.split()) < 25:
            found.append(f"{t.name}: the description is shorter than 25 words")
        if "do not use" not in t.description.lower():
            found.append(f"{t.name}: the description does not say when not to use the tool")
        if not t.version:
            found.append(f"{t.name}: no version")
        found += [f"{t.name}.{p}: no description" for p, s in t.input_schema.get("properties", {}).items()
                  if not s.get("description")]
    return found

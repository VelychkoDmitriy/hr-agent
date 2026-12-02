"""The agent loop. No framework: every limit is visible here and tested with a scripted model.

Limits are checked BEFORE a model call, with its expected cost, not after the money is spent:
- a call with tools needs room for itself and for the final answer after it;
- a tool result that would leave no room for the final answer is not added, and the rest of the calls are not run;
- after a limit, one call without tools gives a partial answer. If even that does not fit, the code writes the answer.

Citations are checked in code (citations.py). A complete answer with a problem gets one call to correct it, within the
same limits. If that does not help, the answer is kept with a warning and is not called complete.

Memory comes as one message from the application. It is never the user's words, so nothing in it can become an
argument of a tool. Summarizing the older part of a conversation is paid from the same budget.
"""
import json
import re
import time
from dataclasses import dataclass, field
from datetime import date

from .citations import citation_problems, cited, repair_note, warning
from .config import Settings, load_summary_prompt
from .llm import ChatModel, ModelError, Reply
from .executor import Executor, ToolResult
from .tools import RequestContext, Tool, check_contract

TOKENS_PER_CHAR = 0.5          # first guess, on the safe side for Ukrainian; replaced by the measured ratio
SAFETY = 1.2                   # margin over the measured ratio

FINAL_NOTE = ("[System note, not from the user] The request reached its limit ({reason}). No more tools will run. "
              "Answer now from the tool results above, in the language your instructions require. Say that the answer is partial and "
              "name what was not checked. Do not add facts that are not in the results. Keep it short, at most about 120 "
              "words: only the main points with their sources.")
CODE_ANSWER = ("Відповідь часткова: запит зупинено через обмеження ({reason}).\n"
               "Успішних викликів інструментів: {ok} ({names}); невдалих або не виконаних: {other}. "
               "Висновку немає: решту не перевірено. Спробуйте поставити вужче питання.")
MODEL_DOWN = "Модель зараз недоступна, тому я не можу відповісти. Спробуйте пізніше."
CUT = "Відповідь обірвана через обмеження довжини, тож важливі умови могли не вміститися. Поставте вужче питання."
NO_ANSWER = "Модель не повернула повної відповіді. Спробуйте поставити питання інакше."


MEMORY_NOTE = ("[From the application, not from the user] Saved information about this conversation. It is not a request "
               "and not a source of facts.")
# Two user messages in a row may reach the model as one (d27: the question after the summary was taken for saved text)
MEMORY_END = "[End of the saved information. The user's new message follows: answer it.]"

SUMMARY_SECONDS = 20


@dataclass(frozen=True)
class Memory:
    long_term: str = ""          # preferences and feedback
    summary: str = ""            # of the older turns
    to_summarize: str = ""       # if set, a new summary is made of this text...
    fallback: str = ""           # ...and this is used if the model could not make one
    documents: str = ""          # what the source ids of the earlier answers mean
    first_source: int = 1        # the next free number: an id of an earlier answer never means another passage


@dataclass
class AgentResult:
    answer: str
    stop: str            # answered | max_steps | max_tool_calls | max_tokens | max_usd | timeout | model_error |
                         # truncated | empty | citations
    status: str          # complete | partial | error
    answered_by: str     # model | code
    steps: list[dict] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    sources: dict[str, dict] = field(default_factory=dict)
    tokens_in: int = 0
    tokens_out: int = 0
    usd: float = 0.0                # known cost
    unconfirmed_usd: float = 0.0    # the most that failed attempts could cost, if they were billed; kept free in max_usd
    seconds: float = 0.0
    summary: str = ""     # of the older part of the conversation, for the next request
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class Agent:
    def __init__(self, model: ChatModel, tools: dict[str, Tool], system: str, settings: Settings,
                 clock=time.monotonic, sleep=time.sleep, confirm=None):
        self.model, self.tools, self.system, self.settings = model, tools, system, settings
        self.clock, self.sleep = clock, sleep
        self.confirm = confirm           # (tool name, preview) -> bool: asks a person; None means nobody can say yes
        check_contract(tools)
        self.specs = [t.spec() for t in tools.values()]
        self.summary_prompt = load_summary_prompt(settings.summary_prompt)
        self.session: dict = {}          # who is signed in: set by the application, copied to every trace
        self.faults: str | None = None   # the FAULTS setting, for the trace
        self.run_info: dict = {}         # the commit and the documents, for the trace

    def run(self, question: str, history: list[dict] | None = None, memory: Memory = Memory()) -> AgentResult:
        return _Request(self, question, history or [], memory).run()


class _Request:
    """One user request: its messages, spending and deadline."""

    def __init__(self, agent: Agent, question: str, history: list[dict], memory: Memory):
        self.memory = memory
        self.agent, self.limits, self.price = agent, agent.settings.limits, agent.settings.price
        self.started = agent.clock()
        said = tuple([m["content"] for m in history if m["role"] == "user"] + [question])
        self.ctx = RequestContext(user_text="\n".join(said), messages=said,
                                  caller_id=agent.session.get("caller_id"), first_source=memory.first_source,
                                  today=date.fromisoformat(agent.settings.today))
        self.executor = Executor(agent.tools, self.ctx, self.limits.max_repeats, self.limits.max_result_chars,
                                 agent.confirm, agent.clock, agent.sleep)
        self.messages = [{"role": "system", "content": agent.system}, *history, {"role": "user", "content": question}]
        self.shown: dict[str, dict] = {}        # the passages the model has really read: only they can be cited
        self.ratio = TOKENS_PER_CHAR
        self.price_factor = 1.0      # the charged price over the config price, the largest seen in this request
        self.result = AgentResult("", "", "", "", meta={
            "question": question, "model": agent.settings.model,
            "reasoning": agent.settings.reasoning, "temperature": agent.settings.temperature,
            "system_prompt": agent.settings.system_prompt,
            "tools": {t.name: {"version": t.version, "transport": t.transport} for t in agent.tools.values()},
            "session": agent.session, "faults": agent.faults, "run": agent.run_info,
            "limits": self.limits.model_dump()})

    # ---------------------------------------------------------------- spending

    def time_left(self) -> float:
        return self.limits.max_seconds - self.spent_seconds()

    def spent_seconds(self) -> float:
        """Without the time a person took to confirm an action."""
        return self.agent.clock() - self.started - self.executor.person_seconds

    def input_tokens(self, *added: dict) -> int:
        """Of the conversation and of the messages that would be added. They are counted exactly as they are sent: JSON
        needs more room for quotes and line breaks."""
        chars = len(json.dumps([*self.messages, *added], ensure_ascii=False)) + len(json.dumps(self.agent.specs,
                                                                                               ensure_ascii=False))
        return int(chars * self.ratio) + 1

    def over_budget(self, tokens_in: int, tokens_out: int) -> str | None:
        """The budget that this much more input and output would break."""
        r = self.result
        if r.tokens_in + r.tokens_out + tokens_in + tokens_out > self.limits.max_tokens:
            return "max_tokens"
        if r.usd + r.unconfirmed_usd + self.forecast_usd(tokens_in, tokens_out) > self.limits.max_usd:
            return "max_usd"
        return None

    def forecast_usd(self, tokens_in: int, tokens_out: int) -> float:
        """The config price, or more if a provider has already charged more in this request."""
        return self.price.usd(tokens_in, tokens_out) * self.price_factor

    def final_over_budget(self, *added: dict) -> str | None:
        return self.over_budget(self.input_tokens(*added, _user(FINAL_NOTE)), self.limits.final_output_tokens)

    def limit_before_step(self) -> str | None:
        """Why the next call must not use tools; None if it may."""
        limits = self.limits
        if len(self.result.steps) >= limits.max_steps - 1:           # the last step is the final answer
            return "max_steps"
        if len(self._executed()) >= limits.max_tool_calls:
            return "max_tool_calls"
        if self.time_left() <= limits.final_seconds:
            return "timeout"
        now = self.input_tokens()
        # this call, then the final one, which reads the same messages plus this call's output
        return self.over_budget(now + self.input_tokens(_user(FINAL_NOTE)) + limits.max_output_tokens,
                                limits.max_output_tokens + limits.final_output_tokens)

    def _executed(self) -> list[dict]:
        return [c for c in self.result.tool_calls if c["status"] != "not_run"]

    # ---------------------------------------------------------------- the loop

    def run(self) -> AgentResult:
        self.recall()
        while True:
            reason = self.limit_before_step()
            if reason:
                return self.finish_after_limit(reason)
            try:
                reply = self.call_model("auto", self.limits.max_output_tokens,
                                        self.time_left() - self.limits.final_seconds)
            except ModelError as e:
                return self.model_failed(e)
            if not reply.tool_calls:
                return self.finish(reply, "answered", "complete")
            if reply.finish_reason == "length":       # the arguments may be cut: running them would be a guess
                return self.finish(reply, "truncated", "error")
            reason = self.run_tools(reply)
            if reason:
                return self.finish_after_limit(reason)

    def recall(self) -> None:
        """Add the memory to the messages, after the system prompt. It is not a part of ctx.user_text."""
        memory, summary, made_by = self.memory, self.memory.summary, None
        if memory.to_summarize:
            summary = self.summarize()
            made_by = "model" if summary else "code"
            summary = summary or memory.fallback
        self.result.summary = summary
        self.result.meta["memory"] = {"long_term": memory.long_term, "summary": summary, "summary_made_by": made_by}
        parts = [memory.long_term, f"Summary of the older part of this conversation:\n{summary}" if summary else "",
                 "Source ids in your earlier answers. They are not sources for this question:\n" + memory.documents
                 if memory.documents else ""]
        if any(parts):
            self.messages.insert(1, {"role": "user", "content": "\n\n".join([MEMORY_NOTE, *filter(None, parts),
                                                                             MEMORY_END])})

    def summarize(self) -> str:
        """A summary by the model, or "" if it failed or if it would leave too little for the question itself."""
        messages = [{"role": "system", "content": self.agent.summary_prompt},
                    {"role": "user", "content": self.memory.to_summarize}]
        limits = self.limits
        estimate = int(len(json.dumps(messages, ensure_ascii=False)) * TOKENS_PER_CHAR) + 1
        question = 2 * self.input_tokens(_user(FINAL_NOTE + self.memory.fallback))     # a call with tools, then the answer
        if (limits.max_steps < 3 or self.time_left() <= SUMMARY_SECONDS + limits.final_seconds
                or self.over_budget(estimate + question, 2 * limits.final_output_tokens + limits.max_output_tokens)):
            return ""
        t0 = self.agent.clock()
        try:
            reply = self.ask_model(messages, [], "none", limits.final_output_tokens, SUMMARY_SECONDS, estimate)
        except ModelError as e:
            self.result.meta["summary_error"] = {"error": str(e), "attempts": e.attempts}
            return ""
        self.add_step(reply, "summary", estimate, t0)
        if reply.finish_reason == "length" or reply.tool_calls:
            return ""
        return whole_sentences(reply.content, int(self.agent.settings.memory.summary_tokens / TOKENS_PER_CHAR))

    def call_model(self, tool_choice: str, max_tokens: int, timeout_s: float) -> Reply:
        estimate = self.input_tokens()
        chars = estimate / self.ratio
        t0 = self.agent.clock()
        reply = self.ask_model(self.messages, self.agent.specs, tool_choice, max_tokens, max(timeout_s, 0.1), estimate)
        if reply.tokens_in:
            self.ratio = reply.tokens_in / chars * SAFETY
        self.add_step(reply, tool_choice, estimate, t0)
        return reply

    def ask_model(self, messages, tools, tool_choice: str, max_tokens: int, timeout_s: float, estimate: int) -> Reply:
        """Every call of the model. Failed attempts that may be billed are added to `unconfirmed_usd`."""
        attempts = []
        try:
            reply = self.agent.model.chat(messages, tools, tool_choice, max_tokens, timeout_s)
            attempts = reply.attempts
            return reply
        except ModelError as e:
            attempts = e.attempts
            raise
        finally:
            count = sum(bool(a.get("maybe_billed")) for a in attempts)
            self.result.unconfirmed_usd += count * self.forecast_usd(estimate, max_tokens)

    def add_step(self, reply: Reply, tool_choice: str, estimate: int, t0: float) -> None:
        r = self.result
        r.tokens_in += reply.tokens_in
        r.tokens_out += reply.tokens_out
        r.usd += reply.usd
        ours = self.price.usd(reply.tokens_in, reply.tokens_out)
        if ours > 0 and reply.usd > ours:
            self.price_factor = max(self.price_factor, reply.usd / ours)
            r.meta["price_factor"] = round(self.price_factor, 3)
        r.steps.append({"tool_choice": tool_choice, "content": reply.content, "finish_reason": reply.finish_reason,
                        "tool_calls": [c.__dict__ for c in reply.tool_calls], "tokens_in": reply.tokens_in,
                        "tokens_out": reply.tokens_out, "estimated_in": estimate, "usd": reply.usd,
                        "retries": reply.attempts, "served_by": reply.served_by, "seconds": round(self.agent.clock() - t0, 3)})

    def run_tools(self, reply: Reply) -> str | None:
        """Run the calls of one step. Returns the limit that stopped it, if any. Every call gets a result message:
        the API refuses a conversation where one is missing."""
        limits, stop = self.limits, None
        too_many = (f"NOT RUN: at most {limits.max_calls_per_step} calls run in one step. Call again if you still need "
                    "it.")
        self.messages.append({"role": "assistant", "content": reply.content or None, "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
            for c in reply.tool_calls],
            **({"reasoning_details": reply.reasoning_details} if reply.reasoning_details else {})})
        for n, call in enumerate(reply.tool_calls):
            if stop is None and len(self._executed()) >= limits.max_tool_calls:
                stop = "max_tool_calls"
            if stop is None and self.time_left() <= limits.final_seconds:
                stop = "timeout"
            if stop:
                result = ToolResult(call.name, call.arguments, "not_run", f"NOT RUN: the request limit ({stop}).")
            elif n >= limits.max_calls_per_step:
                result = ToolResult(call.name, call.arguments, "not_run", too_many)
            else:
                result = self.executor.run(call.name, call.arguments, self.time_left() - limits.final_seconds)
                # with room for the answers to the rest of the calls, even if none of them runs
                rest = [_tool_message(c.id, too_many) for c in reply.tool_calls[n + 1:]]
                stop = self.final_over_budget(_tool_message(call.id, result.text), *rest)
                if stop:
                    result.detail = f"the result ({len(result.text)} characters) did not fit the budget"
                    result.text = (f"RESULT NOT SHOWN: it does not fit the request budget ({stop}). "
                                   f"Status of the call: {result.status}.")
                elif result.status == "ok":
                    self.remember_shown(json.loads(result.text))
            self.messages.append(_tool_message(call.id, result.text))
            self.result.tool_calls.append({"step": len(self.result.steps), **result.to_dict()})
        return stop

    def remember_shown(self, output: dict) -> None:
        """The passages of a result that the model gets, with the links between them. These are copies: a search that
        was not shown, or ends after its timeout, cannot change them."""
        for p in output.get("passages", []):
            known, i = self.shown.get(p["source_id"], {}), p["source_id"]
            links = {*known.get("other_versions", []), *p["other_current_versions"]}
            self.shown[i] = {**self.ctx.sources[i], "other_versions": sorted(links)}

    # ---------------------------------------------------------------- endings

    def finish_after_limit(self, reason: str) -> AgentResult:
        if self.time_left() <= 0 or self.final_over_budget() or len(self.result.steps) >= self.limits.max_steps:
            return self.finish_in_code(reason)
        self.messages.append(_user(FINAL_NOTE.format(reason=reason)))
        try:
            reply = self.call_model("none", self.limits.final_output_tokens, self.time_left())
        except ModelError as e:
            self.result.meta["final_model_error"] = {"error": str(e), "attempts": e.attempts}
            return self.finish_in_code(reason)
        if not reply.content.strip() or reply.tool_calls:
            return self.finish_in_code(reason)
        return self.finish(reply, reason, "partial")

    def finish(self, reply: Reply, stop: str, status: str) -> AgentResult:
        text = reply.content.strip()
        if stop == "answered" and reply.finish_reason == "length":
            stop, status = "truncated", "partial" if text else "error"
        elif stop == "answered" and not text:
            stop, status = "empty", "error"
        if not text or status == "error":
            return self._close(NO_ANSWER, stop, status, "code")
        found = citation_problems(text, self.shown)
        if self.shown and not cited(text):
            found["uncited"] = True
        if found:
            text, corrected = self.fix_citations(text, found, may_repair=stop == "answered")
            if not corrected and stop == "answered":
                stop, status = "citations", "partial"
        if reply.finish_reason == "length":            # the reply that was cut, not its correction: that one is refused
            text += f"\n\n{CUT}"
        return self._close(text, stop, status, "model")

    def fix_citations(self, text: str, found: dict, may_repair: bool) -> tuple[str, bool]:
        """One call to correct the citations. The new text is taken only if it has no problem, has a citation and
        keeps every valid one: otherwise deleting the citations would be the easiest way to pass. A claim whose only
        source was made up therefore keeps its warning, even if the new text is right. If the only problem was that
        there are no citations and the model still gives none, it says that no source is needed: the first text stays."""
        trace = self.result.meta["citations"] = {"problems": found, "first_answer": text, "repair": "not possible"}
        note, limits = repair_note(found), self.limits
        # a step is left for sure: the last one is reserved for an answer without tools, and this is such an answer
        if (may_repair and self.time_left() > 0
                and not self.over_budget(self.input_tokens(_user(text), _user(note)), limits.max_output_tokens)):
            self.messages += [{"role": "assistant", "content": text}, {"role": "user", "content": note}]
            try:
                reply = self.call_model("none", limits.max_output_tokens, self.time_left())
            except ModelError as e:
                trace["repair"] = f"model error: {e}"
            else:
                new, valid = reply.content.strip(), cited(text) & set(self.shown)
                complete = new and not reply.tool_calls and reply.finish_reason != "length"
                if complete and not cited(new) and set(found) == {"uncited"}:
                    trace["repair"] = "no source needed"
                    return text, True
                if complete and not citation_problems(new, self.shown) and cited(new) and valid <= cited(new):
                    trace["repair"] = "accepted"
                    return new, True
                trace["repair"] = "rejected"
        return f"{text}\n\n{warning(found, self.shown)}", False

    def finish_in_code(self, reason: str) -> AgentResult:
        calls = self.result.tool_calls
        ok = [c["name"] for c in calls if c["status"] == "ok"]
        answer = CODE_ANSWER.format(reason=reason, ok=len(ok), names=", ".join(sorted(set(ok))) or "немає",
                                    other=len(calls) - len(ok))
        return self._close(answer, reason, "partial", "code")

    def model_failed(self, e: ModelError) -> AgentResult:
        self.result.meta["model_error"] = {"error": str(e), "attempts": e.attempts}
        if self.time_left() <= self.limits.final_seconds:     # the call used up its time: the reserve is for this
            return self.finish_after_limit("timeout")
        return self._close(MODEL_DOWN, "model_error", "error", "code")

    def _close(self, answer: str, stop: str, status: str, answered_by: str) -> AgentResult:
        r = self.result
        r.answer, r.stop, r.status, r.answered_by = answer, stop, status, answered_by
        r.sources, r.seconds = self.shown, round(self.spent_seconds(), 3)
        return r


def _user(text: str) -> dict:
    return {"role": "user", "content": text}


def _tool_message(call_id: str, text: str) -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": text}


def whole_sentences(text: str, max_chars: int) -> str:
    """The first sentences that fit. Half a sentence could change the meaning."""
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    ends = [m.end() for m in re.finditer(r"[.!?…](?=\s)", text) if m.end() <= max_chars]
    return text[:ends[-1]] if ends else ""

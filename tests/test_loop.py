"""The loop and its limits with a scripted model and a fake clock: no network, no key, no search models."""
import json
from dataclasses import replace

import pytest
from pydantic import BaseModel, ConfigDict, Field

from hr_agent.config import load_settings, load_system_prompt
from hr_agent.llm import ModelError, Reply, ToolCall
from hr_agent.loop import CUT, Agent, Memory
from hr_agent.tools import Prepared, ToolError, local_tool

REAL = load_settings()
# the tests do their own arithmetic, so they do not depend on the numbers in config/agent.yaml
BASE = REAL.model_copy(update={"limits": REAL.limits.model_copy(update={
    "max_tokens": 40_000, "max_output_tokens": 1500, "final_output_tokens": 800})})


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    q: str = Field(min_length=2)


class Out(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class Model:
    """Plays replies in order. The last one repeats, like a model that never stops searching. When tools are off it
    answers with `final`. Input tokens are counted from the real messages."""

    def __init__(self, *replies, final="partial answer", tokens_per_char=0.4, clock=None, seconds=0.0, usd_per_call=0.0,
                 price_factor=1.0):
        self.replies, self.final, self.tokens_per_char = list(replies), final, tokens_per_char
        self.clock, self.seconds, self.usd_per_call, self.price_factor = clock, seconds, usd_per_call, price_factor
        self.calls = []

    def chat(self, messages, tools, tool_choice, max_tokens, timeout_s):
        self.calls.append({"messages": json.loads(json.dumps(messages)), "tools": tools, "tool_choice": tool_choice,
                           "max_tokens": max_tokens, "timeout_s": timeout_s})
        if self.clock:                             # like the real client: it gives up when its time is over
            self.clock.now += min(self.seconds, timeout_s)
            if self.seconds > timeout_s:
                raise ModelError("APITimeoutError", [{"attempt": 1, "error": "APITimeoutError", "pause_s": 0}])
        if tool_choice == "none":
            reply = Reply(self.final)
        else:
            reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        chars = len(json.dumps(messages, ensure_ascii=False)) + len(json.dumps(tools, ensure_ascii=False))
        tokens_in, tokens_out = int(chars * self.tokens_per_char), 50
        return Reply(reply.content, reply.tool_calls, tokens_in, tokens_out,
                     self.usd_per_call or BASE.price.usd(tokens_in, tokens_out) * self.price_factor, reply.finish_reason,
                     reasoning_details=reply.reasoning_details)


def calls(*args, name="lookup"):
    return Reply(tool_calls=[ToolCall(f"c{i}", name, a if isinstance(a, str) else json.dumps(a))
                             for i, a in enumerate(args)], finish_reason="tool_calls")


def endless():
    """A model that always wants one more, different, search."""
    class Endless(Model):
        n = 0

        def chat(self, *a):
            Endless.n += 1
            self.replies = [calls({"q": f"query {Endless.n}"})]
            return super().chat(*a)
    return Endless(calls({"q": "start"}))


def make(model, run=lambda a, c: {"text": "found " + a["q"]}, clock=None, timeout_s=5, read_only=True, confirm=None,
         **limits):
    settings = BASE.model_copy(update={"limits": BASE.limits.model_copy(update=limits)})
    tool = local_tool("lookup", "d", "v1", Args, Out, run, timeout_s, {"q": "free"}, read_only,
                      prepare=None if read_only else lambda a, c: Prepared({"q": a["q"]}),
                      find=None if read_only else lambda a, c: None)
    return Agent(model, {"lookup": tool}, "system", settings, clock or Clock(), lambda s: None, confirm)


def statuses(result):
    return [c["status"] for c in result.tool_calls]


def assert_every_call_has_a_result(model):
    for sent in model.calls:
        asked = [c["id"] for m in sent["messages"] for c in m.get("tool_calls") or []]
        assert asked == [m["tool_call_id"] for m in sent["messages"] if m["role"] == "tool"]


# ---------------------------------------------------------------- normal answers

def test_answer_without_tools():
    r = make(Model(Reply("Привіт!"))).run("Привіт")
    assert (r.answer, r.stop, r.status, r.answered_by, r.tool_calls) == ("Привіт!", "answered", "complete", "model", [])


def test_tool_result_reaches_the_model():
    model = Model(calls({"q": "leave"}), Reply("answer"))
    r = make(model).run("question")
    assert r.stop == "answered" and statuses(r) == ["ok"]
    assert json.loads(model.calls[1]["messages"][-1]["content"]) == {"text": "found leave"}
    assert_every_call_has_a_result(model)


def test_trace_says_what_ran():
    r = make(Model(Reply("ok"))).run("question")
    assert r.meta["model"] == BASE.model and r.meta["system_prompt"] == BASE.system_prompt
    assert r.meta["tools"] == {"lookup": {"version": "v1", "transport": "local"}}
    assert r.meta["limits"] == BASE.limits.model_dump()
    json.dumps(r.to_dict())


def test_reasoning_goes_back_with_the_tool_calls():
    first = calls({"q": "leave"})
    first.reasoning_details = [{"type": "reasoning.encrypted", "data": "abc"}]
    model = Model(first, calls({"q": "other"}), Reply("ok"))
    make(model).run("question")
    sent = [m for m in model.calls[-1]["messages"] if m["role"] == "assistant"]
    assert sent[0]["reasoning_details"] == first.reasoning_details and "reasoning_details" not in sent[1]


def test_user_text_has_only_the_users_words():
    seen = []
    model = Model(calls({"q": "leave"}), Reply("ok"))
    make(model, run=lambda a, c: seen.append(c.user_text) or {"text": "from a document"}).run(
        "second", [{"role": "user", "content": "first"}, {"role": "assistant", "content": "model text"}])
    assert seen == ["first\nsecond"]


# ---------------------------------------------------------------- limits

def test_step_limit_includes_the_final_call():
    model = endless()
    r = make(model, max_steps=3).run("question")
    assert (r.stop, r.status, r.answer, len(r.steps)) == ("max_steps", "partial", "partial answer", 3)
    assert [c["tool_choice"] for c in model.calls] == ["auto", "auto", "none"]
    assert model.calls[-1]["tools"], "the tool list is sent on the final call too"
    assert "max_steps" in model.calls[-1]["messages"][-1]["content"]


def test_tool_call_limit_inside_one_step():
    model = Model(calls(*[{"q": f"q{i}"} for i in range(4)]))
    r = make(model, max_tool_calls=2).run("question")
    assert r.stop == "max_tool_calls" and statuses(r) == ["ok", "ok", "not_run", "not_run"]
    assert_every_call_has_a_result(model)


def test_31_calls_in_one_step_run_only_the_allowed_number():
    model = Model(calls(*[{"q": f"doc {i}"} for i in range(31)]), Reply("answer"))
    r = make(model, max_calls_per_step=4).run("check all documents")
    assert statuses(r) == ["ok"] * 4 + ["not_run"] * 27 and r.stop == "answered"
    assert_every_call_has_a_result(model)


@pytest.mark.parametrize("max_tokens", [6_000, 8_000, 12_000, 20_000])
def test_token_budget_is_never_exceeded(max_tokens):
    model = endless()
    r = make(model, run=lambda a, c: {"text": "x" * 5000}, max_tokens=max_tokens, max_steps=50, max_tool_calls=50,
             max_usd=10).run("check all documents")
    assert (r.stop, r.status) == ("max_tokens", "partial")
    assert r.tokens_in + r.tokens_out <= max_tokens
    assert r.answered_by == "model", "the reserve for the final answer was kept"


@pytest.mark.parametrize("max_usd", [0.002, 0.004])
def test_dollar_budget_is_never_exceeded(max_usd):
    r = make(endless(), run=lambda a, c: {"text": "x" * 5000}, max_usd=max_usd, max_tokens=10**9, max_steps=50,
             max_tool_calls=50).run("check all documents")
    assert (r.stop, r.status, r.answered_by) == ("max_usd", "partial", "model") and r.usd <= max_usd


def test_result_that_does_not_fit_is_not_shown_and_stops_the_step():
    model = Model(calls({"q": "first"}, {"q": "second"}, {"q": "third"}))
    r = make(model, run=lambda a, c: {"text": "x" * 7000}, max_tokens=6_000).run("question")
    assert r.stop == "max_tokens" and statuses(r) == ["ok", "ok", "not_run"]
    assert "RESULT NOT SHOWN" in r.tool_calls[1]["text"]
    assert json.dumps(model.calls[-1]["messages"]).count("x" * 7000) == 1, "only the first result was shown"
    assert r.tokens_in + r.tokens_out <= 6_000
    assert_every_call_has_a_result(model)


def test_budget_too_small_for_any_call_is_answered_by_code():
    model = Model(Reply("never asked"))
    r = make(model, max_tokens=100).run("question")
    assert (r.stop, r.status, r.answered_by, model.calls) == ("max_tokens", "partial", "code", [])
    assert "часткова" in r.answer


@pytest.mark.parametrize("max_usd", [0.004, 0.006, 0.008, 0.012])
def test_a_dearer_provider_does_not_break_the_dollar_budget(max_usd):
    """OpenRouter may send the model to a provider that charges more than the config price (DeepSeek on Together:
    3.3 times, d10 of 2026-12-02). After the first such call the forecast uses that price."""
    model = endless()
    model.price_factor = 3.3
    r = make(model, run=lambda a, c: {"text": "x" * 5000}, max_usd=max_usd, max_tokens=10**9, max_steps=50,
             max_tool_calls=50).run("check all documents")
    assert r.stop == "max_usd" and r.usd <= max_usd and r.meta["price_factor"] == pytest.approx(3.3, rel=0.01)


def test_unexpected_price_is_noticed_before_the_next_call():
    """The provider charges more than the price list says: the spent money counts, not our estimate."""
    model = Model(calls({"q": "leave"}), usd_per_call=0.019999)
    r = make(model, max_usd=0.02).run("question")
    assert (r.stop, r.answered_by, len(model.calls)) == ("max_usd", "code", 1)


def slow_tool(clock, seconds):
    def run(args, ctx):
        clock.now += seconds
        return {"text": "found"}
    return run


def test_slow_tool_leaves_time_for_the_final_answer():
    clock = Clock()
    model = Model(calls({"q": "a1"}, {"q": "a2"}), clock=clock, seconds=1)
    r = make(model, slow_tool(clock, 50), clock, max_seconds=60, final_seconds=15).run("question")
    assert (r.stop, r.status, r.answered_by) == ("timeout", "partial", "model") and statuses(r) == ["ok", "not_run"]
    assert model.calls[0]["timeout_s"] == 45 and model.calls[-1]["tool_choice"] == "none"
    assert r.seconds <= 60


def test_model_timeout_still_gives_a_final_answer():
    """The second call hangs. The time kept in reserve must go to the final answer, not be lost."""
    clock = Clock()

    class SlowSecondCall(Model):
        def chat(self, *a):
            self.seconds = 1000 if len(self.calls) == 1 else 5
            return super().chat(*a)
    model = SlowSecondCall(calls({"q": "a1"}), clock=clock)
    r = make(model, clock=clock, max_seconds=60, final_seconds=15).run("question")
    assert (r.stop, r.status, r.answered_by, r.answer) == ("timeout", "partial", "model", "partial answer")
    assert r.meta["model_error"]["error"] == "APITimeoutError" and r.seconds == 50


def test_every_model_call_hangs_is_answered_by_code_in_time():
    clock = Clock()
    r = make(Model(Reply("late"), clock=clock, seconds=1000), clock=clock, max_seconds=60).run("question")
    assert (r.stop, r.status, r.answered_by, r.seconds) == ("timeout", "partial", "code", 60)
    assert "final_model_error" in r.meta


def test_no_time_at_all_is_answered_by_code():
    clock = Clock()
    model = Model(calls({"q": "a1"}), clock=clock, seconds=1)
    r = make(model, slow_tool(clock, 100), clock, max_seconds=60).run("question")
    assert (r.stop, r.answered_by, len(model.calls)) == ("timeout", "code", 1) and statuses(r) == ["ok"]


def test_same_call_runs_only_the_allowed_number_of_times():
    ran = []
    model = Model(calls({"q": "same"}))
    r = make(model, run=lambda a, c: ran.append(1) or {"text": "t"}, max_repeats=2, max_steps=6).run("question")
    assert len(ran) == 2 and statuses(r) == ["ok", "ok", "repeated", "repeated", "repeated"]


def test_repeats_are_counted_per_request():
    agent = make(Model(calls({"q": "same"}), Reply("ok"), calls({"q": "same"}), Reply("ok")), max_repeats=1)
    assert statuses(agent.run("one")) == statuses(agent.run("two")) == ["ok"]


# ---------------------------------------------------------------- tool errors go back to the model

@pytest.mark.parametrize("raw", ["{broken", "[]", "{}", '{"q": 5}', '{"q": "a"}', '{"q": "leave", "caller_id": "E-1"}'])
def test_invalid_arguments_do_not_run_the_tool(raw):
    ran = []
    r = make(Model(calls(raw), Reply("which one?")), run=lambda a, c: ran.append(1)).run("question")
    assert statuses(r) == ["invalid_arguments"] and not ran and r.stop == "answered"
    assert r.tool_calls[0]["text"].startswith("ERROR invalid_arguments")


def test_unknown_tool():
    r = make(Model(calls({"q": "leave"}, name="delete_everything"), Reply("ok"))).run("question")
    assert statuses(r) == ["unknown_tool"] and "lookup" in r.tool_calls[0]["text"]


def test_exception_text_stays_in_the_trace():
    def boom(args, ctx):
        raise RuntimeError("secret path C:/data")
    model = Model(calls({"q": "leave"}), Reply("ok"))
    r = make(model, run=boom).run("question")
    assert statuses(r) == ["error"] and "secret" in r.tool_calls[0]["detail"]
    assert "secret" not in json.dumps(model.calls[-1]["messages"])


def test_expected_failure_keeps_its_status():
    def denied(args, ctx):
        raise ToolError("access_denied", "ACCESS_DENIED (403)")
    r = make(Model(calls({"q": "leave"}), Reply("ok")), run=denied).run("question")
    assert statuses(r) == ["access_denied"] and "403" in r.tool_calls[0]["text"]


def test_tool_timeout():
    import time
    r = make(Model(calls({"q": "leave"}), Reply("ok")), run=lambda a, c: time.sleep(1), timeout_s=0.05).run("question")
    assert statuses(r) == ["timeout"] and r.tool_calls[0]["seconds"] < 0.8


def test_a_tool_that_writes_is_not_abandoned_halfway():
    import time
    r = make(Model(calls({"q": "leave"}), Reply("ok")), run=lambda a, c: time.sleep(0.2) or {"text": "written"},
             timeout_s=0.05, read_only=False, confirm=lambda name, preview: True).run("question")
    assert statuses(r) == ["ok"]


@pytest.mark.parametrize("output", [{"txt": "renamed"}, {}, {"text": None}, None, {"text": "a", "extra": 1}])
def test_changed_response_format_never_reaches_the_model(output):
    model = Model(calls({"q": "leave"}), Reply("ok"))
    r = make(model, run=lambda a, c: output).run("question")
    assert statuses(r) == ["bad_response"] and r.tool_calls[0]["detail"]
    assert "renamed" not in json.dumps(model.calls[-1]["messages"])


def test_too_large_result_is_refused_not_cut():
    r = make(Model(calls({"q": "leave"}), Reply("ok")), run=lambda a, c: {"text": "x" * 9000}).run("question")
    assert statuses(r) == ["too_large"] and "xxx" not in r.tool_calls[0]["text"]


# ---------------------------------------------------------------- model failures

def test_model_error_is_reported_with_its_attempts():
    attempts = [{"attempt": 1, "error": "RateLimitError", "pause_s": 1.0}]
    r = make(Model(ModelError("RateLimitError", attempts))).run("question")
    assert (r.stop, r.status, r.answered_by) == ("model_error", "error", "code")
    assert r.meta["model_error"]["attempts"] == attempts


def test_cut_tool_call_is_not_run():
    cut = calls({"q": "leave"})
    cut.finish_reason = "length"
    r = make(Model(cut)).run("question")
    assert (r.stop, r.status, r.answered_by, r.tool_calls) == ("truncated", "error", "code", [])


def test_cut_answer_is_partial():
    r = make(Model(Reply("half of an ans", finish_reason="length"))).run("question")
    assert (r.stop, r.status) == ("truncated", "partial")
    assert r.answer == f"half of an ans\n\n{CUT}", "the user is told that it is not the whole answer"


def test_empty_answer_is_an_error():
    r = make(Model(Reply("  "))).run("question")
    assert (r.stop, r.status, r.answered_by) == ("empty", "error", "code")


def test_empty_final_answer_is_replaced_by_code():
    model = endless()
    model.final = ""
    r = make(model, max_steps=2).run("question")
    assert (r.stop, r.answered_by) == ("max_steps", "code") and "lookup" in r.answer


def test_system_prompt_file_exists():
    assert "source_id" in load_system_prompt(BASE.system_prompt)


# ---------------------------------------------------------------- calls that may be billed although they failed

FAILED = {"attempt": 1, "error": "APITimeoutError", "pause_s": 0, "maybe_billed": True}


def test_a_failed_attempt_that_may_be_billed_counts_in_the_dollar_budget():
    """It is not added to the known cost, but the next calls must still fit into what is left."""
    class Retried(Model):
        def chat(self, *args):
            return replace(super().chat(*args), attempts=[FAILED, FAILED])

    r = make(Retried(calls({"q": "one"}), Reply("done")), max_usd=0.02).run("question")
    first = r.steps[0]
    expected = 2 * BASE.price.usd(first["estimated_in"], BASE.limits.max_output_tokens)
    assert r.stop == "answered" and r.unconfirmed_usd == pytest.approx(
        expected + 2 * BASE.price.usd(r.steps[1]["estimated_in"], BASE.limits.max_output_tokens))
    assert r.usd == pytest.approx(sum(s["usd"] for s in r.steps)), "the known cost has no guesses"
    small = make(Retried(calls({"q": "one"}), Reply("done")), max_usd=expected + 0.0008).run("question")
    assert small.stop == "max_usd" and make(Model(calls({"q": "one"}), Reply("done")),
                                            max_usd=expected + 0.0008).run("question").stop == "answered"


def test_a_failed_call_and_a_failed_summary_count_too():
    error = ModelError("APITimeoutError", [FAILED])
    r = make(Model(error)).run("question")
    assert r.status == "error" and r.unconfirmed_usd > 0 and r.usd == 0

    class NoSummary(Model):
        def chat(self, messages, tools, *rest):
            if not tools:
                raise error
            return super().chat(messages, tools, *rest)

    r = make(NoSummary(Reply("done"))).run("question", memory=Memory(to_summarize="old text", fallback="f"))
    assert r.answer == "done" and r.unconfirmed_usd > 0


def test_a_failed_attempt_that_is_not_billed_does_not_count():
    r = make(Model(ModelError("RateLimitError", [{"attempt": 1, "error": "RateLimitError", "pause_s": 0}]))).run("q")
    assert r.unconfirmed_usd == 0


# ---------------------------------------------------------------- the review of stage 5 (F9, F10)

def test_the_next_estimate_has_a_margin_over_the_measured_ratio():
    r = make(Model(calls({"q": "one"}), Reply("done"))).run("question")
    assert r.steps[1]["estimated_in"] >= 1.19 * r.steps[1]["tokens_in"]


def test_a_summary_cannot_take_the_time_of_the_question():
    asked = []

    class Timed(Model):
        def chat(self, messages, tools, tool_choice, max_tokens, timeout_s):
            asked.append((bool(tools), timeout_s))
            return super().chat(messages, tools, tool_choice, max_tokens, timeout_s)

    make(Timed(Reply("done")), max_seconds=120).run("question", memory=Memory(to_summarize="old", fallback="f"))
    assert asked[0] == (False, 20) and asked[1][0]
    asked.clear()
    make(Timed(Reply("done")), max_seconds=30).run("question", memory=Memory(to_summarize="old", fallback="f"))
    assert [tools for tools, _ in asked] == [True], "no time for a summary"


def test_the_trace_shows_who_answered_and_what_the_run_used():
    class Served(Model):
        def chat(self, *args):
            return replace(super().chat(*args), served_by={"model": "m-1", "provider": "p", "id": "gen-1"})

    agent = make(Served(Reply("done")))
    agent.run_info = {"commit": "abc"}
    r = agent.run("question")
    assert r.steps[0]["served_by"] == {"model": "m-1", "provider": "p", "id": "gen-1"}
    assert r.to_dict()["meta"]["run"] == {"commit": "abc"}


# ---------------------------------------------------------------- the first run of the dev tasks (d09)

@pytest.mark.parametrize("limit, values", [("max_tokens", range(6000, 16000, 100)),
                                           ("max_usd", [n / 100000 for n in range(150, 350, 1)])])
def test_results_that_were_shown_always_leave_room_for_the_final_answer(limit, values):
    """d09: four searches were shown, and then the final answer did not fit. The room was counted without the JSON
    escapes of the results and without the messages about the calls that did not run: about 750 characters, so the steps here are small."""
    quotes = '"Стаття 1."\n' * 260          # about 4,200 characters in JSON, like the results of d09
    shown_and_stopped = 0
    for value in values:
        model = Model(calls(*[{"q": f"query {n}"} for n in range(7)]), calls({"q": "more"}), tokens_per_char=0.3)
        agent = make(model, run=lambda a, c: {"text": quotes}, **{"max_usd": 1.0, limit: value})
        r = agent.run("question")
        assert r.tokens_in + r.tokens_out <= agent.settings.limits.max_tokens and r.usd <= agent.settings.limits.max_usd
        if r.stop == limit and any(c["status"] == "ok" and not c["detail"] for c in r.tool_calls):
            shown_and_stopped += 1
            assert r.answered_by == "model", (value, [c["status"] for c in r.tool_calls])
    assert shown_and_stopped > 5, "precondition"

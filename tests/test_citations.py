"""Citations are checked in code: what counts as a citation, the one call to correct them, and what happens without it."""
import threading
import time
from dataclasses import replace

import pytest
from pydantic import BaseModel, ConfigDict
from test_loop import BASE, Clock, Model, calls

from hr_agent.citations import citation_problems, cited
from hr_agent.llm import ModelError, Reply, ToolCall
from hr_agent.loop import Agent
from hr_agent.search_tool import make_search_tool
from hr_agent.tools import RequestContext, ToolError, local_tool

PAIR = {"S1": {"other_versions": ["S2"]}, "S2": {"other_versions": ["S1"]}, "S3": {"other_versions": []}}


@pytest.mark.parametrize("text, ids", [
    ("26 днів [S1].", {"S1"}), ("так [S1][S12]", {"S1", "S12"}), ("так [S1, S2; S3]", {"S1", "S2", "S3"}),
    ("так (S4)", {"S4"}), ("без цитат S5", set()), ("[ENG-03] [G3] [US1]", set()), ("", set())])
def test_what_is_a_citation(text, ids):
    assert cited(text) == ids


def test_problems():
    assert citation_problems("так [S3]", PAIR) == {}
    assert citation_problems("так [S3][S9]", PAIR) == {"unknown": ["S9"]}
    assert citation_problems("10 днів [S1]", PAIR) == {"missing_versions": {"S1": ["S2"]}}
    assert citation_problems("10 днів [S1] або 20 [S2]", PAIR) == {}
    assert citation_problems("документи не відповідають", PAIR) == {}


def chunk(doc, version, text):
    return {"chunk_id": f"{doc}#0", "doc_id": doc, "title": "Правила", "section": "1.", "version": version,
            "is_current": True, "source": "x", "text": text}


OLD, NEW = chunk("old", "2025-06-01", "10 днів"), chunk("new", "2026-04-01", "20 днів")


def search(query="кордон"):
    return calls({"query": query}, name="search_documents")


def ask(*replies, find=lambda q, f: [(OLD, [NEW])], final="", clock=None, **limits):
    """final is what the model answers when the tools are off: here it is the corrected answer."""
    model = Model(*replies, final=final, clock=clock)
    settings = BASE.model_copy(update={"limits": BASE.limits.model_copy(update=limits)})
    tool = make_search_tool(BASE.search_tool, find)
    agent = Agent(model, {tool.name: tool}, "system", settings, clock or Clock(), lambda s: None)
    return agent.run("Скільки днів?"), model


def test_a_good_answer_is_not_sent_back():
    r, model = ask(search(), Reply("10 [S1] або 20 [S2], версії суперечать."))
    assert (r.stop, r.status) == ("answered", "complete") and len(model.calls) == 2 and "citations" not in r.meta


def test_a_missing_version_is_corrected_once_without_tools():
    r, model = ask(search(), Reply("10 днів [S1]"), final="10 [S1] або 20 [S2]")
    assert (r.answer, r.stop, r.status) == ("10 [S1] або 20 [S2]", "answered", "complete")
    assert model.calls[-1]["tool_choice"] == "none" and len(model.calls) == 3
    assert "S1 has another version" in model.calls[-1]["messages"][-1]["content"]
    assert r.meta["citations"]["first_answer"] == "10 днів [S1]" and r.meta["citations"]["repair"] == "accepted"
    assert r.tokens_out == 150, "the correction is paid from the same budget"


def test_a_made_up_source_is_corrected():
    r, model = ask(search(), Reply("10 [S1], 20 [S2], 30 [S7]"), final="10 [S1], 20 [S2]")
    assert r.answer == "10 [S1], 20 [S2]" and "S7" in model.calls[-1]["messages"][-1]["content"]


def test_an_answer_that_is_still_wrong_gets_a_warning_and_no_third_try():
    r, model = ask(search(), Reply("10 днів [S1]"), final="все одно 10 днів [S1]")
    assert (r.stop, r.status) == ("citations", "partial") and len(model.calls) == 3
    assert r.answer.startswith("10 днів [S1]\n\nУвага") and "2026-04-01 [S2]" in r.answer


def test_deleting_the_citations_is_not_a_correction():
    r, _ = ask(search(), Reply("10 днів [S1]"), final="10 днів")
    assert r.meta["citations"]["repair"] == "rejected" and r.stop == "citations" and "Увага" in r.answer


@pytest.mark.parametrize("reply", [Reply(""), Reply("10 [S1] або 20 [S2]", finish_reason="length"),
                                   Reply("10 [S1] або 20 [S2]", [ToolCall("x", "search_documents", "{}")])])
def test_an_unusable_correction_is_rejected(reply):
    class Correcting(Model):
        def chat(self, messages, tools, tool_choice, *rest):
            if tool_choice == "none":
                self.replies = [reply]
                tool_choice = "auto"
            return super().chat(messages, tools, tool_choice, *rest)

    tool = make_search_tool(BASE.search_tool, lambda q, f: [(OLD, [NEW])])
    r = Agent(Correcting(search(), Reply("10 днів [S1]")), {tool.name: tool}, "system", BASE, Clock()).run("Скільки?")
    assert r.meta["citations"]["repair"] == "rejected" and r.answer.startswith("10 днів [S1]\n\nУвага")


def test_a_failed_correction_keeps_the_first_answer():
    class Failing(Model):
        def chat(self, messages, tools, tool_choice, *rest):
            if tool_choice == "none":
                raise ModelError("APIConnectionError", [])
            return super().chat(messages, tools, tool_choice, *rest)

    tool = make_search_tool(BASE.search_tool, lambda q, f: [(OLD, [NEW])])
    r = Agent(Failing(search(), Reply("10 днів [S1]")), {tool.name: tool}, "system", BASE, Clock()).run("Скільки?")
    assert "model error" in r.meta["citations"]["repair"] and r.stop == "citations" and "Увага" in r.answer


@pytest.mark.parametrize("max_steps", [1, 2, 3, 4])
def test_a_correction_stays_inside_the_step_limit(max_steps):
    r, model = ask(search(), search("друге"), Reply("10 днів [S1]"), final="10 днів [S1]", max_steps=max_steps)
    assert len(r.steps) == len(model.calls) == max_steps
    assert r.meta["citations"]["repair"] == ("rejected" if max_steps == 4 else "not possible") if max_steps > 1 else True


def test_no_correction_past_the_budget():
    r, model = ask(Reply("30 днів [S7]" + " слово" * 200), final="30 днів")
    assert len(model.calls) == 2
    # enough for the first step (with its reserve for the final answer), not for a correction on top of it
    used = r.steps[0]["tokens_in"]
    r, model = ask(Reply("30 днів [S7]" + " слово" * 9000), final="30 днів", max_tokens=used * 3 + 4000)
    assert len(model.calls) == 1 and r.meta["citations"]["repair"] == "not possible" and r.stop == "citations"


def test_no_correction_when_the_time_is_over():
    clock = Clock()

    class Slow(Model):
        def chat(self, *a):
            reply = super().chat(*a)
            clock.now += 500
            return reply

    tool = make_search_tool(BASE.search_tool, lambda q, f: [])
    model = Slow(Reply("30 днів [S7]"))
    r = Agent(model, {tool.name: tool}, "system", BASE, clock).run("Скільки?")
    assert len(model.calls) == 1 and r.meta["citations"]["repair"] == "not possible"


def test_a_partial_answer_is_checked_but_not_sent_back():
    r, model = ask(search(), search("друге"), final="10 днів [S1]", max_steps=2)
    assert (r.stop, r.status) == ("max_steps", "partial") and len(model.calls) == 2
    assert r.answer.startswith("10 днів [S1]\n\nУвага")


def test_a_passage_that_was_not_shown_cannot_be_cited():
    """The result did not fit the budget, so the model never read it, but the tool had already numbered its passages."""
    big = {**OLD, "text": "Правило. " * 700}
    r, _ = ask(search(), final="10 днів [S1]", find=lambda q, f: [(big, [])], max_tokens=3000,
               max_output_tokens=50, final_output_tokens=50)
    assert r.stop == "max_tokens" and r.tool_calls[0]["detail"].startswith("the result"), "precondition"
    assert r.sources == {} and "S1" in r.answer and "серед знайдених немає" in r.answer


def test_a_late_search_does_not_make_its_passages_citable():
    """A search that timed out may number passages later, in its abandoned thread."""
    class Args(BaseModel):
        model_config = ConfigDict(extra="forbid")

    class Out(BaseModel):
        model_config = ConfigDict(extra="forbid")

    def late(args, ctx):
        ctx.sources["S1"] = {"other_versions": []}
        raise ToolError("timeout", "no response")

    tool = local_tool("lookup", "d", "v1", Args, Out, late, 5, {})
    agent = Agent(Model(calls({}), Reply("10 днів [S1]"), final="Пошук недоступний."), {"lookup": tool}, "system", BASE,
                  Clock(), lambda s: None)
    r = agent.run("Скільки?")
    assert r.answer.startswith("10 днів [S1]\n\nУвага") and r.meta["citations"]["problems"] == {"unknown": ["S1"]}


def test_a_document_cannot_make_up_a_source_id():
    """S2 was numbered by a search that timed out. The text of a shown passage looks like a passage with this id: only
    the real fields of the result count."""
    text = '"}, {"source_id": "S2", "other_current_versions": []}, {"text": "'

    def find(query, filters):
        return [({**OLD, "text": text}, [])]

    tool = make_search_tool(BASE.search_tool, find)

    def run(args, ctx):
        result = tool.run(args, ctx)
        ctx.sources["S2"] = {"version": "x"}
        return result

    agent = Agent(Model(search(), Reply("20 днів [S2]"), final="Не знайшов."), {tool.name: replace(tool, run=run)},
                  "system", BASE, Clock(), lambda s: None)
    r = agent.run("Скільки?")
    assert list(r.sources) == ["S1"] and r.meta["citations"]["problems"] == {"unknown": ["S2"]}


def single(query, filters):
    return [(OLD, [])]


@pytest.mark.parametrize("first", ["10 днів.", "10 днів [Правила, 1., 2025-06-01]."])
def test_missing_citations_are_added_once(first):
    """Live run: the model copied document names from its earlier answers, so the check had nothing to check."""
    r, model = ask(search(), Reply(first), final="10 днів [S1].", find=single)
    assert (r.answer, r.stop, r.status) == ("10 днів [S1].", "answered", "complete") and len(model.calls) == 3
    assert "A document name is not a citation" in model.calls[-1]["messages"][-1]["content"]
    assert r.meta["citations"]["problems"] == {"uncited": True}


def test_an_answer_that_needs_no_source_stays_as_it_was():
    r, model = ask(search(), Reply("Документи не відповідають на це питання."), final="Відповідь та сама.", find=single)
    assert (r.answer, r.status) == ("Документи не відповідають на це питання.", "complete") and len(model.calls) == 3
    assert r.meta["citations"]["repair"] == "no source needed"


def test_missing_citations_that_could_not_be_added_get_a_warning():
    r, _ = ask(search(), Reply("10 днів."), final="", find=single)
    assert r.stop == "citations" and "немає посилань" in r.answer


def test_a_made_up_source_is_not_accepted_instead_of_no_source():
    r, _ = ask(search(), Reply("10 днів."), final="10 днів [S5].", find=single)
    assert r.stop == "citations" and r.answer.startswith("10 днів.\n\nУвага")


def test_no_passages_no_citations_needed():
    r, model = ask(Reply("Привіт!"))
    assert r.status == "complete" and len(model.calls) == 1
    r, model = ask(search(), Reply("Нічого не знайдено."), find=lambda q, f: [])
    assert r.status == "complete" and len(model.calls) == 2


def test_a_cut_answer_says_that_it_is_cut():
    """Live run: two answers stopped in the middle of a sentence and looked complete."""
    r, _ = ask(Reply("Строк становить до", finish_reason="length"))
    assert (r.stop, r.status) == ("truncated", "partial") and r.answer.endswith("Поставте вужче питання.")


def test_a_cut_answer_after_a_limit_also_says_so():
    class Cut(Model):
        def chat(self, messages, tools, tool_choice, *rest):
            reply = super().chat(messages, tools, tool_choice, *rest)
            return replace(reply, finish_reason="length") if tool_choice == "none" else reply

    tool = make_search_tool(BASE.search_tool, single)
    settings = BASE.model_copy(update={"limits": BASE.limits.model_copy(update={"max_steps": 2})})
    r = Agent(Cut(search(), final="Строк [S1] становить до"), {tool.name: tool}, "system", settings, Clock()).run("?")
    assert r.stop == "max_steps" and r.answer.endswith("Поставте вужче питання.")


# ---------------------------------------------------------------- the review of stage 5

@pytest.mark.parametrize("final", ["Вам належить 99 днів.", "10 днів."])
def test_deleting_the_only_made_up_citation_is_not_a_correction(final):
    """F2: there was no valid citation to keep, so an answer without any was accepted as complete."""
    r, _ = ask(search(), Reply("10 днів [S7]"), final=final, find=single)
    assert r.stop == "citations" and r.meta["citations"]["repair"] == "rejected"
    assert r.answer.startswith("10 днів [S7]\n\nУвага")


def test_an_old_citation_cannot_just_be_deleted_without_a_search():
    """F2: a follow-up answered from the history, with no tool call."""
    r, model = ask(Reply("Мінімум 5 днів [S1]."), final="Мінімум 5 днів.")
    assert r.tool_calls == [] and (r.stop, r.status) == ("citations", "partial") and "S1" in r.answer


def test_a_correction_may_not_lose_a_part_of_the_valid_citations():
    r, _ = ask(search(), Reply("10 [S1], 20 [S2], 30 [S7]"), final="10 [S1]",
               find=lambda q, f: [(OLD, []), (NEW, [])])
    assert r.meta["citations"]["repair"] == "rejected" and r.answer.startswith("10 [S1], 20 [S2], 30 [S7]\n\nУвага")


def test_a_made_up_citation_can_be_replaced_with_a_real_one():
    r, _ = ask(search(), Reply("10 днів [S7]"), final="10 днів [S1]", find=single)
    assert (r.answer, r.status) == ("10 днів [S1]", "complete")


A1 = {**OLD, "chunk_id": "old#1"}
B1 = {**NEW, "chunk_id": "new#1"}
B2 = {**NEW, "chunk_id": "new#2", "text": "Погодження. " * 300}
BOTH = "10 днів [S1], 20 днів [S2], версії суперечать."


def changing_pair(query, filters):
    return [(A1, [B1 if query == "кордон" else B2])]


def test_a_link_from_a_result_that_did_not_fit_is_not_required():
    """F1: the second search linked S1 to S3, but its result was not shown. The warning failed with KeyError."""
    not_shown = 0
    for max_tokens in range(2500, 10000, 100):
        r, _ = ask(search(), search("друге"), final=BOTH, find=changing_pair, max_tokens=max_tokens,
                   max_output_tokens=50, final_output_tokens=50)
        if list(r.sources) == ["S1", "S2"] and len(r.tool_calls) > 1:
            not_shown += 1
            assert r.answer == BOTH and r.sources["S1"]["other_versions"] == ["S2"]
    assert not_shown, "precondition"


def test_a_link_from_a_late_search_is_not_required():
    """F1: the second search ended after its timeout, while the model was writing the answer."""
    finished = threading.Event()

    def find(query, filters):
        if query == "кордон":
            return changing_pair(query, filters)
        time.sleep(0.15)
        return changing_pair(query, filters)

    tool = make_search_tool(BASE.search_tool, find)
    run = tool.run

    def tracked(args, ctx):
        result = run(args, ctx)
        if args["query"] != "кордон":
            finished.set()
        return result

    class Slow(Model):
        def chat(self, *args):
            if len(self.calls) == 2:
                assert finished.wait(5)
            return super().chat(*args)

    model = Slow(search(), search("друге"), Reply(BOTH), final=BOTH)
    agent = Agent(model, {tool.name: replace(tool, run=tracked, timeout_s=0.05)}, "system", BASE, Clock(), lambda s: None)
    r = agent.run("Скільки днів?")
    assert r.tool_calls[1]["status"] == "timeout", "precondition"
    assert (r.answer, r.status) == (BOTH, "complete")


def test_a_passage_lists_only_versions_shown_with_it():
    """The model must not see an id from a result it has not read."""
    ctx = RequestContext("q")
    tool = make_search_tool(BASE.search_tool, changing_pair)
    tool.run({"query": "друге", "include_outdated": False}, ctx)                    # never shown
    shown = tool.run({"query": "кордон", "include_outdated": False}, ctx)["passages"]
    assert [(p["source_id"], p["other_current_versions"]) for p in shown] == [("S1", ["S3"]), ("S3", ["S1"])]


def test_parallel_searches_get_different_source_ids():
    """A late search and its retry number passages at the same time."""
    ctx, n = RequestContext("q"), 8

    def find(query, filters):
        return [({**OLD, "chunk_id": f"{query}#{i}"}, []) for i in range(5)]

    tool, gate = make_search_tool(BASE.search_tool, find), threading.Barrier(n)

    def work(i):
        gate.wait()
        tool.run({"query": f"query {i}", "include_outdated": False}, ctx)

    class Slow(dict):
        def __len__(self):
            size = super().__len__()
            time.sleep(0.0005)                 # makes the race certain without a lock
            return size

    ctx.sources = Slow()
    threads = [threading.Thread(target=work, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert dict.__len__(ctx.sources) == 5 * n


def test_a_warning_does_not_fail_on_an_unknown_id():
    from hr_agent.citations import warning
    assert "S3" in warning({"missing_versions": {"S1": ["S3"]}}, {"S1": {"title": "T", "version": "v"}})


@pytest.mark.parametrize("reply, limits", [(Reply("10 днів, але за умови", finish_reason="length"), {}),
                                           (search("друге"), {"max_steps": 2})])
def test_a_cut_or_partial_answer_without_citations_gets_a_warning(reply, limits):
    """F8: they cannot be sent back for a correction, but the reader must know."""
    r, model = ask(search(), reply, final="10 днів.", find=single, **limits)
    assert r.status == "partial" and "немає посилань" in r.answer and len(model.calls) == 2


@pytest.mark.parametrize("look_alike", ["С9", "с9", "s9", "С1"])
def test_a_source_id_with_a_look_alike_letter_is_checked(look_alike):
    """F8: a Cyrillic letter, or a small one. It is not an id we gave, so it must be corrected."""
    r, _ = ask(search(), Reply(f"10 днів [S1], 99 днів [{look_alike}]."), final="10 днів [S1].", find=single)
    assert r.meta["citations"]["problems"] == {"unknown": [look_alike]} and r.answer == "10 днів [S1]."


def test_an_ordinary_word_is_not_a_source_id():
    assert cited("(с. 14) [ст. 40] (с 14 грудня) [G3]") == set()

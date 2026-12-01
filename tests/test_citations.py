"""Citations are checked in code: what counts as a citation, the one call to correct them, and what happens without it."""
from dataclasses import replace

import pytest
from pydantic import BaseModel, ConfigDict
from test_loop import BASE, Clock, Model, calls

from hr_agent.citations import citation_problems, cited
from hr_agent.llm import ModelError, Reply, ToolCall
from hr_agent.loop import Agent
from hr_agent.search_tool import make_search_tool
from hr_agent.tools import ToolError, local_tool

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
    assert r.answer == "Пошук недоступний." and r.meta["citations"]["problems"] == {"unknown": ["S1"]}


def test_a_document_cannot_make_up_a_source_id():
    """S2 was numbered but not shown. A shown text holds `"source_id": "S2"`: JSON escapes its quotes, so S2 is still
    not citable."""
    class Args(BaseModel):
        model_config = ConfigDict(extra="forbid")

    class Out(BaseModel):
        model_config = ConfigDict(extra="forbid")
        source_id: str
        text: str

    def forged(args, ctx):
        ctx.sources.update({"S1": {"other_versions": []}, "S2": {"other_versions": []}})
        return {"source_id": "S1", "text": 'Правило. "source_id": "S2"'}

    tool = local_tool("lookup", "d", "v1", Args, Out, forged, 5, {})
    agent = Agent(Model(calls({}), Reply("20 днів [S2]"), final="Не знайшов."), {"lookup": tool}, "system", BASE,
                  Clock(), lambda s: None)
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

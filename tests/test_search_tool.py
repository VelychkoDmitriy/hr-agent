"""search_documents with a fake search, its description, and what must not be in the corpus."""
import json

import pytest

from hr_agent.config import ROOT, load_settings
from hr_agent.search_tool import TOP_K, make_search_tool
from hr_agent.executor import Executor
from hr_agent.tools import RequestContext, lint

VERSION = load_settings().search_tool


def chunk(n: int, text: str = "Відпустка 26 днів.", **extra) -> dict:
    return {"chunk_id": f"doc#{n}", "doc_id": "doc", "title": "Політика", "section": f"{n}.", "version": "2025-03-01",
            "is_current": True, "source": "x.docx", "text": text, **extra}


def run(args: dict, search, ctx=None):
    ctx = ctx or RequestContext("question")
    limits = load_settings().limits
    executor = Executor({"search_documents": make_search_tool(VERSION, search)}, ctx, 5, limits.max_result_chars)
    return executor.run("search_documents", json.dumps(args, ensure_ascii=False), 10), ctx


def test_descriptions_pass_lint():
    assert lint({"search_documents": make_search_tool(VERSION, lambda q, f: [])}) == []


def test_lint_finds_a_weak_description():
    from dataclasses import replace
    tool = make_search_tool(VERSION, lambda q, f: [])
    weak = replace(tool, description="Search.", version="", input_schema={"properties": {"query": {}}})
    assert len(lint({"x": weak})) == 4


def test_current_documents_by_default():
    seen = []
    run({"query": "відпустка"}, lambda q, f: seen.append(f) or [])
    run({"query": "відпустка", "include_outdated": True}, lambda q, f: seen.append(f) or [])
    assert seen == [{"is_current": True}, None]


def test_source_ids_are_stable_within_a_request():
    result, ctx = run({"query": "перший"}, lambda q, f: [chunk(1), chunk(2)])
    again, _ = run({"query": "другий"}, lambda q, f: [chunk(2), chunk(3)], ctx)
    assert [p["source_id"] for p in json.loads(result.text)["passages"]] == ["S1", "S2"]
    assert [p["source_id"] for p in json.loads(again.text)["passages"]] == ["S2", "S3"]
    assert ctx.sources["S3"]["chunk_id"] == "doc#3"


def test_nothing_found_is_not_an_error():
    result, _ = run({"query": "відпустка"}, lambda q, f: [])
    assert result.status == "ok" and json.loads(result.text) == {"passages": [], "left_out": 0}


def test_passages_that_do_not_fit_are_left_out_whole():
    long = 'Стаття "1"\n' * 200          # quotes and line breaks take more room in JSON than in the text
    result, ctx = run({"query": "відпустка"}, lambda q, f: [chunk(i, long) for i in range(TOP_K + 3)])
    data = json.loads(result.text)
    assert result.status == "ok" and 1 <= len(data["passages"]) < TOP_K
    assert len(data["passages"]) + data["left_out"] == TOP_K
    assert all(p["text"] == long.strip() for p in data["passages"])
    assert list(ctx.sources) == [p["source_id"] for p in data["passages"]], "an unseen passage cannot be cited"


def test_chunk_without_an_edition_is_a_bad_response():
    result, _ = run({"query": "відпустка"}, lambda q, f: [chunk(1, version=None)])
    assert result.status == "bad_response" and "version" not in result.text


@pytest.mark.parametrize("args", [{}, {"query": "  "}, {"query": "x" * 301}, {"query": "відпустка", "doc_id": "kzpp"},
                                  {"query": "відпустка", "include_outdated": "yes"}])
def test_invalid_arguments(args):
    result, _ = run(args, lambda q, f: pytest.fail("the search must not run"))
    assert result.status == "invalid_arguments"


def test_corpus_has_no_employee_data_and_every_chunk_fits_the_schema():
    rows = [json.loads(x) for x in (ROOT / "data/corpus/chunks.jsonl").open(encoding="utf-8")]
    employees = json.loads((ROOT / "data/hr/hr_data.json").read_text(encoding="utf-8"))["employees"]
    codes = [e["employee_id"] for e in employees]
    assert not [r["chunk_id"] for r in rows if any(code in r["text"] for code in codes)]
    assert not [r["doc_id"] for r in rows if r["doc_id"].startswith("natlex") or "hrafik" in r["doc_id"]]
    rows.sort(key=lambda r: len(r["text"]), reverse=True)          # the first group is the worst case for the size
    for start in range(0, len(rows), TOP_K):
        group = rows[start:start + TOP_K]
        result, _ = run({"query": "відпустка"}, lambda q, f: group)
        assert result.status == "ok", (group[0]["chunk_id"], result.status, result.detail)
        shown = json.loads(result.text)["passages"]
        assert shown and [p["text"] for p in shown] == [r["text"].strip() for r in group[:len(shown)]]

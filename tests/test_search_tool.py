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


def run(args: dict, search, ctx=None, pairs=False):
    """`search` returns chunks, or (chunk, other versions) pairs with pairs=True."""
    ctx, plain = ctx or RequestContext("question"), search
    if not pairs:
        search = lambda q, f: [(c, []) for c in plain(q, f)]        # noqa: E731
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


def versions():
    return (chunk(1, "10 днів", chunk_id="old#0", doc_id="old", version="2025-06-01"),
            chunk(1, "20 днів", chunk_id="new#0", doc_id="new", version="2026-04-01"))


def test_the_other_current_version_is_shown_and_linked():
    old, new = versions()
    result, ctx = run({"query": "з-за кордону"}, lambda q, f: [(chunk(5), []), (new, [old])], pairs=True)
    shown = json.loads(result.text)["passages"]
    assert [(p["source_id"], p["other_current_versions"]) for p in shown] == [("S1", []), ("S2", ["S3"]), ("S3", ["S2"])]


def test_both_versions_found_are_not_shown_twice_and_stay_linked_in_the_next_search():
    old, new = versions()
    both = lambda q, f: [(old, [new]), (new, [old])]                # noqa: E731
    result, ctx = run({"query": "з-за кордону"}, both, pairs=True)
    data = json.loads(result.text)
    assert [p["source_id"] for p in data["passages"]] == ["S1", "S2"] and data["left_out"] == 0
    again, _ = run({"query": "ще раз"}, lambda q, f: [(new, [old])], ctx, pairs=True)
    assert [(p["source_id"], p["other_current_versions"]) for p in json.loads(again.text)["passages"]] == [
        ("S2", ["S1"]), ("S1", ["S2"])]


def test_a_version_is_never_shown_without_the_other_one():
    """The pair does not fit after the first passage: neither version is shown, so neither can be cited alone."""
    old, new = versions()
    old["text"] = new["text"] = "Правило. " * 420
    result, ctx = run({"query": "відпустка"}, lambda q, f: [(chunk(5, "А. " * 500), []), (new, [old])], pairs=True)
    data = json.loads(result.text)
    assert len(data["passages"]) == 1 and data["left_out"] == 1 and list(ctx.sources) == ["S1"]


class FakeIndex:
    """Index.other_versions without the search models."""
    def __init__(self, chunks):
        from hr_agent.search import Hit, Index
        self.current = {"g": {c["doc_id"] for c in chunks if c["is_current"]}}
        self.hybrid = lambda q, k, filters: [Hit(c, 1.0, 1) for c in chunks if c["doc_id"] == filters["doc_id"]]
        self.other_versions = lambda chunk: [c["chunk_id"] for c in Index.other_versions(self, "q", chunk)]


def test_the_other_version_is_the_same_section_of_another_current_document():
    def make(doc, n, section, current=True):
        return {"chunk_id": f"{doc}#{n}", "doc_id": doc, "section": section, "is_current": current, "version_group": "g"}
    a1, a2, b1, b2 = make("a", 1, "Дні"), make("a", 2, "Погодження"), make("b", 1, "Дні"), make("b", 2, "Погодження")
    renamed, outdated = make("c", 1, "Інша назва"), make("d", 1, "Дні", current=False)
    index = FakeIndex([a1, a2, b1, b2])
    assert index.other_versions(a2) == ["b#2"] and index.other_versions(b1) == ["a#1"]
    assert FakeIndex([a1, renamed]).other_versions(a1) == ["c#1"], "a renamed section does not hide a conflict"
    assert FakeIndex([a1, outdated]).other_versions(a1) == [], "an outdated edition is not a conflict"
    assert FakeIndex([a1, outdated]).other_versions(outdated) == []


def test_chunk_without_an_edition_is_a_bad_response():
    result, _ = run({"query": "відпустка"}, lambda q, f: [chunk(1, version=None)])
    assert result.status == "bad_response" and "version" not in result.text


@pytest.mark.parametrize("args", [{}, {"query": "  "}, {"query": "x" * 301}, {"query": "відпустка", "doc_id": "kzpp"},
                                  {"query": "відпустка", "include_outdated": "yes"}])
def test_invalid_arguments(args):
    result, _ = run(args, lambda q, f: pytest.fail("the search must not run"))
    assert result.status == "invalid_arguments"


def test_corpus_has_no_employee_data_and_every_chunk_fits_the_schema():
    rows = [json.loads(x) for name in ("chunks", "added", "holdout")
            for x in (ROOT / f"data/corpus/{name}.jsonl").open(encoding="utf-8")]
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


def test_only_the_documents_written_for_it_have_two_current_versions():
    groups = {}
    for name in ("chunks", "added", "holdout"):
        for line in (ROOT / f"data/corpus/{name}.jsonl").open(encoding="utf-8"):
            row = json.loads(line)
            if row["is_current"]:
                groups.setdefault(row["version_group"], set()).add(row["doc_id"])
    assert {k: len(v) for k, v in groups.items() if len(v) > 1} == {"work_abroad": 2, "mobile": 2}


def test_added_corpus_matches_its_source_files():
    """Someone edits data/added/*.md and forgets scripts/add_documents.py: the search would read the old text."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from add_documents import FOLDERS, build
    for name, folder in FOLDERS.items():
        assert build(folder) == [json.loads(x) for x in (ROOT / "data/corpus" / name).open(encoding="utf-8")] != []


def test_holdout_documents_are_searched_only_in_the_final_run(monkeypatch):
    """Live run: the parking page was shown for a question about sick leave. A holdout page could be shown too."""
    from hr_agent.search import corpus_files
    monkeypatch.delenv("HR_HOLDOUT_DOCS", raising=False)
    assert corpus_files() == ("chunks.jsonl", "added.jsonl")
    monkeypatch.setenv("HR_HOLDOUT_DOCS", "1")
    assert "holdout.jsonl" in corpus_files()


def is_final_run(path, results):
    return path.relative_to(results).parts[0].startswith("final_")


def test_no_saved_run_has_seen_a_holdout_document():
    results = ROOT / "evals/results"
    names = [p.stem for p in (ROOT / "data/added/holdout").glob("*.md")]
    runs = [p for p in results.rglob("*.json") if not p.name.startswith("search_") and not is_final_run(p, results)]
    assert names and not [str(p) for p in runs if any(n in p.read_text(encoding="utf-8") for n in names)]


@pytest.mark.parametrize("weak, strong", [("company_policy", "law"), ("law", "company_policy")])
def test_each_group_has_a_guaranteed_place_at_the_top(weak, strong):
    """Review, F9: the main decision about the search had no test. One group is always less relevant here."""
    from hr_agent.search import Hit, Index
    asked = {}

    def hybrid(q, n, filters):
        kind = weak if weak in filters["doc_type"] else strong
        asked[kind] = n
        assert filters["is_current"] is True
        return [Hit({"chunk_id": f"{kind}#{i}", "doc_type": kind}, 0.0, i) for i in range(n)]

    def rerank(q, pool, k):
        scored = [Hit(h.chunk, (10 if h.chunk["doc_type"] == strong else -10) - h.rank / 100, 0) for h in pool]
        return sorted(scored, key=lambda h: -h.score)[:k]

    index = Index.__new__(Index)
    index.hybrid, index.rerank = hybrid, rerank
    hits = index.agent_search("q", 5, {"is_current": True})
    assert [h.chunk["doc_type"] for h in hits] == [strong, weak, strong, strong, strong]
    assert [h.rank for h in hits] == [1, 2, 3, 4, 5] and len({h.chunk["chunk_id"] for h in hits}) == 5
    assert asked == {"company_policy": 10, "law": 20}


def test_only_folders_of_final_runs_may_have_holdout_documents(tmp_path):
    """The word "final" in a parent folder of the project must not switch the check off."""
    root = tmp_path / "final" / "evals" / "results"
    assert not is_final_run(root / "smoke" / "a.json", root) and not is_final_run(root / "smoke" / "final.json", root)
    assert is_final_run(root / "final_2026-12-05" / "run1" / "a.json", root)

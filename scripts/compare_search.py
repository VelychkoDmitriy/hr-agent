"""Compare search variants on the local index: no API, no cost.

    python scripts/compare_search.py evals/results/search_2026-12-01.json [a part of the variants' names]

evals/search/block2.jsonl (15 questions of block 2): one right passage in the top 5 is enough, so it cannot show that
the company policy is missing. evals/search/both_sides.jsonl: each query needs a law AND a company document. It was
written before the variants were compared; `known` marks queries that had failed in live runs.
The first variant is the search as it was before stage 4. "agent..." have also the documents written for this
homework ("agent" is what the agent uses); the others use only the corpus of block 2. The output file must not exist.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from hr_agent import search as s  # noqa: E402

K, CURRENT = 5, {"is_current": True}


def capped(index, q: str, per_section: int) -> list:
    """The agent's search with at most `per_section` passages of one section. Tried after the first run of the dev tasks
    and not used: the numbers did not change, and 2 did not find the missing passage of d03. 1 found it for one of two
    queries, but drops the next parts of long articles, where the exceptions often are."""
    rerank, count = index.rerank, {}

    def best(*args):
        kept = []
        for hit in rerank(*args):
            section = (hit.chunk["doc_id"], hit.chunk["section"])
            count[section] = count.get(section, 0) + 1
            if count[section] <= per_section:
                kept.append(hit)
        return kept

    index.rerank = best
    try:
        return index.agent_search(q, K, CURRENT)
    finally:
        del index.rerank


VARIANTS = {
    "as before: one pool, batch": lambda i, q: i.hybrid_rerank(q, K, CURRENT),
    "one pool": lambda i, q: i.hybrid_rerank(q, K, CURRENT),
    "two groups, 10 + 10": lambda i, q: i.two_groups(q, K, CURRENT),
    "two groups, 10 + 10, 1 seat each": lambda i, q: i.two_groups(q, K, CURRENT, seats=1),
    "two groups, 10 + 10, 2 seats each": lambda i, q: i.two_groups(q, K, CURRENT, seats=2),
    "two groups, 7 + 7, 2 seats each": lambda i, q: i.two_groups(q, K, CURRENT, 7, 7, 2),
    "two groups, 10 + 15 laws, 1 seat each": lambda i, q: i.two_groups(q, K, CURRENT, 10, 15, 1),
    "two groups, 10 + 20 laws, 1 seat each": lambda i, q: i.two_groups(q, K, CURRENT, 10, 20, 1),
    "agent before 2 per section": lambda i, q: i.two_groups(q, K, CURRENT, 10, 20, 1),
    "agent with 1 per section": lambda i, q: capped(i, q, 1),
    "agent with 2 per section": lambda i, q: capped(i, q, 2),
    "agent": lambda i, q: i.agent_search(q, K, CURRENT),
}


def load(name: str) -> list[dict]:
    return [json.loads(x) for x in (ROOT / "evals/search" / name).open(encoding="utf-8") if x.strip()]


def rank(hits: list, expected: list[dict]) -> int | None:
    for hit in hits:
        text = " ".join(hit.chunk["text"].split())
        if any(hit.chunk["doc_id"] == e["doc"] and " ".join(e["phrase"].split()) in text for e in expected):
            return hit.rank
    return None


def batch_scores(q: str, docs: list[str]) -> list[float]:
    return [float(x) for x in s.reranker().rerank(q, docs)] if docs else []


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    if out.exists():
        sys.exit(f"{out} exists: a saved run is never overwritten")
    block2, both = load("block2.jsonl"), load("both_sides.jsonl")
    one_by_one, report = s.rerank_scores, {}
    variants = {k: v for k, v in VARIANTS.items() if len(sys.argv) < 3 or sys.argv[2] in k}
    without = s.Index(("chunks.jsonl",))
    list(s.reranker().rerank("warm up", ["warm up"]))
    for name, find in variants.items():
        index = s.Index() if name.startswith("agent") else without
        s.rerank_scores = batch_scores if name.startswith("as before") else one_by_one
        rows, seconds = {}, []
        for q in block2 + both:
            s.RERANK_CACHE.data, s.QUERY_CACHE.data = {}, {}     # no cache: a new question does not have one
            t0 = time.perf_counter()
            hits = find(index, q.get("question") or q["query"])
            seconds.append(time.perf_counter() - t0)
            row = {"top": [h.chunk["chunk_id"] for h in hits]}
            if "expected" in q:
                row["rank"] = rank(hits, q["expected"])
            else:
                row |= {side: rank(hits, q[side]) for side in ("law", "policy") if q[side]}
            rows[q["id"]] = row
        sides = [(q, rows[q["id"]]) for q in both]
        with_law = [r for q, r in sides if q["law"]]
        ranks = [rows[q["id"]]["rank"] for q in block2]
        seconds.sort()
        report[name] = {"chunks": len(index.chunks), "block2_found": sum(bool(r) for r in ranks), "block2_total": len(block2),
                        "block2_mrr": round(sum(1 / r for r in ranks if r) / len(ranks), 3),
                        "policy_found": sum(bool(r["policy"]) for _, r in sides), "policy_total": len(sides),
                        "law_found": sum(bool(r["law"]) for r in with_law), "law_total": len(with_law),
                        "both_found": sum(bool(r["law"] and r["policy"]) for r in with_law),
                        "seconds_median": round(seconds[len(seconds) // 2], 1), "seconds_max": round(seconds[-1], 1),
                        "missed": [k for k, r in rows.items() if None in r.values()], "rows": rows}
        print(name, {k: v for k, v in report[name].items() if k != "rows"}, flush=True)
    s.RERANK_CACHE.dirty = s.QUERY_CACHE.dirty = False
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"top_k": K, "variants": report}, ensure_ascii=False,
                              indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

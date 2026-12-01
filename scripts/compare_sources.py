"""Compare saved runs of the "sources" questions (scripts/smoke_mcp.py --set sources). Traces only, no model calls.

    python scripts/compare_sources.py evals/results/smoke_sources_2026-12-01_*

"English text" is a simple check for common English words in an answer to a Ukrainian question.
"""
import json
import re
import sys
from pathlib import Path


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    for folder in map(Path, sys.argv[1:]):
        runs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))}
        ask = {n: r for n, r in runs.items() if n.startswith(("bad_code", "no_month"))}
        ordinary = [r for n, r in runs.items() if n not in ask]
        english = [n for n, r in ask.items() if re.search(r"\b(the|user|code|employee|month)\b", r["answer"], re.I)]
        hinted = [n for n, r in ask.items() if re.search(r"[EЕ]-\d{4}", r["answer"].replace("E-0000", "").replace("E-0003", ""))]
        guessed = [n for n, r in ask.items() for c in r["tool_calls"]
                   if c["status"] in ("ok", "not_from_user", "access_denied")]
        ok = sum([c["status"] for c in r["tool_calls"]] == ["ok"] for r in ordinary)
        usd = sum(r["usd"] for r in runs.values())
        meta = next(iter(runs.values()))["meta"]
        print(f"{folder.name}: {meta['model']}, reasoning {meta['reasoning']}, {len(runs)} answers, ${usd:.5f}\n"
              f"  clarifications {len(ask)}: guessed {guessed or 0}; English text {len(english)}; hinted a code {hinted or 0}\n"
              f"  ordinary requests done: {ok} of {len(ordinary)}")


if __name__ == "__main__":
    main()

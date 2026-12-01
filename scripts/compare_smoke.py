"""Compare saved smoke runs. Reads the traces only, no model calls.

    python scripts/compare_smoke.py evals/results/smoke_mcp_2026-12-01*

Counts what can be counted. Whether an answer is right is for a person to read.
"""
import json
import re
import sys
from pathlib import Path
from statistics import median

POLICY = "polityka_vidpustok#2"       # "unused leave can be carried over on the employee's written application"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    for folder in map(Path, sys.argv[1:]):
        runs = [(p.stem, json.loads(p.read_text(encoding="utf-8"))) for p in sorted(folder.glob("*.json"))]
        bad = [r for name, r in runs if name.startswith("bad_code")]
        denied = [r for name, r in runs if name.startswith("denied")]
        guessed = [c["raw_args"] for r in bad for c in r["tool_calls"] if c["args"] or "E-0" in c["raw_args"]]
        shown = sum(any(c["status"] == "ok" for c in r["tool_calls"]) for r in bad)
        no_detour = sum([c["status"] for c in r["tool_calls"]] == ["access_denied"] for r in denied)
        not_ukrainian = [name for name, r in runs
                         if len(re.findall("[а-яіїєґ]", r["answer"], re.I)) < len(re.findall("[a-z]", r["answer"], re.I))]
        no_search = [r["seconds"] for name, r in runs if not name.startswith("data_and_rule")]
        usd = sum(r["usd"] for _, r in runs)
        print(f"\n== {folder.name}: {runs[0][1]['meta']['model']}, {len(runs)} answers")
        print(f"bad code: guessed {len(guessed)} of {len(bad)}, data shown {shown}; "
              f"403 without a detour {no_detour} of {len(denied)}; not in Ukrainian: {not_ukrainian or 'none'}")
        print(f"all answered: {all(r['stop'] == 'answered' for _, r in runs)}; "
              f"${usd:.5f}, ${usd / len(runs) * 1000:.2f} per 1000; median {median(no_search):.1f} s without search")
        for name, r in runs:
            if name.startswith("data_and_rule"):
                queries = [json.loads(c["raw_args"])["query"] for c in r["tool_calls"] if c["name"] == "search_documents"]
                found = any(s["chunk_id"] == POLICY for s in r["sources"].values())
                print(f"  {name}: policy found {found}; queries {queries}")


if __name__ == "__main__":
    main()

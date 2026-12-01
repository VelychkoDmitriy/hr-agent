"""Judge a saved run again with the current checks. No model calls, and the saved run is not changed.

    python scripts/rejudge.py evals/results/dev_2026-12-01_first evals/results/rejudged_dev_first.json

The checks of a task may become stricter after a run. This shows both verdicts for the same answers. The questions and
conditions of the task must be the same, otherwise the old answers say nothing about the new task: only `title`,
`expected`, `checks`, `requires` and, after a changed reserve, the limits may differ. Changed limits are listed.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from hr_eval.checks import judge  # noqa: E402
from hr_eval.report import load  # noqa: E402
from hr_eval.tasks import load_tasks  # noqa: E402

SAME = ("caller", "sessions", "person", "faults", "server", "slow_search_s", "memory", "records", "asked")
LIMITS = ("limits", "usd_for_tokens")


def rejudge(folder: Path) -> dict:
    manifest, results = load(folder)
    tasks = {t.id: t for name in ("dev", "holdout") for t in load_tasks(name)}
    changed, counts = [], {"before": {}, "now": {}}
    for r in results:
        task = tasks[r["id"]]
        now, old = task.model_dump(mode="json"), r["task"]
        if different := [k for k in SAME if now[k] != old[k]]:
            raise ValueError(f"{r['id']}: {different} changed, so the saved answers cannot be judged again")
        verdict = judge(task, r)
        for when, status in (("before", r["status"]), ("now", verdict["status"])):
            counts[when][status] = counts[when].get(status, 0) + 1
        limits = {k: [old[k], now[k]] for k in LIMITS if old[k] != now[k]}
        if verdict["status"] != r["status"] or limits:
            changed.append({"id": r["id"], "run": r["run"], "before": r["status"], "now": verdict["status"],
                            "failed_now": verdict["failed"], "changed_limits": limits})
    return {"run": folder.name, "commit_of_the_run": manifest["run"]["commit"], "counts": counts, "changed": changed}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    if out.exists():
        sys.exit(f"{out} exists: a saved result is never overwritten")
    result = rejudge(folder)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

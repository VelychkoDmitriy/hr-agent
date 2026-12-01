"""Runs tasks with the real agent and saves every answer, trace and result.

Each run of a task has its own databases. Only the person's answers, the injected failures and, in one task, the slow
search are scripted. A saved run is never overwritten. `final` is the only way to the holdout tasks.
"""
import json
import tempfile
import time
import traceback
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from hr_agent.app import open_agent, run_info
from hr_agent.config import ROOT, Settings
from hr_agent.conversation import Conversation
from hr_agent.leave import LeaveStore
from hr_agent.mcp_client import server_params
from hr_agent.memory import MemoryStore
from hr_agent.search_tool import make_search_tool
from hr_agent.tools import Tool

from .checks import judge
from .report import write_report
from .tasks import Task

RESULTS = ROOT / "evals" / "results"


class RunRefused(ValueError):
    pass


def _server(task: Task, settings: Settings, tmp: Path):
    if task.server == "normal":
        return None
    params = server_params(task.caller, settings.today)          # the process really dies on its first call
    return params.model_copy(update={"args": [str(ROOT / "evals" / "crash_server.py")],
                                     "env": {**params.env, "CRASH_COUNTER": str(tmp / "crashes")}})


def _slow(tool: Tool, seconds: float) -> Tool:
    def run(args, ctx):
        time.sleep(seconds)                    # the real search is not started: it would slow down the next task
        return {"passages": [], "left_out": 0}
    return replace(tool, run=run)


def run_task(task: Task, model_for: Callable, base: Settings, search: Tool | None = None, server=None) -> dict:
    """One run of one task: what happened, without a verdict. `model_for(settings)` makes the model. `search` and
    `server` are replaced in tests."""
    settings, asked, turns, crash = task.settings(base), [], [], None
    model = model_for(settings)
    tool = search or make_search_tool(settings.search_tool)
    if task.slow_search_s:
        tool = _slow(tool, task.slow_search_s)
    # a timed-out call may still have a file open for a moment, so cleaning up must not fail the task
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        tmp = Path(folder)
        leaves, memory = LeaveStore(tmp / "leave.db"), MemoryStore(tmp / "memory.db", settings.memory)
        try:
            for session in task.sessions:
                with open_agent(model, settings, task.caller, tool, server or _server(task, settings, tmp),
                                confirm=lambda name, preview: asked.append(preview) or task.person == "yes",
                                faults=task.faults, leave_db=tmp / "leave.db") as agent:
                    chat = Conversation(agent, memory)
                    for message in session:
                        output = chat.handle(message)
                        if output.result is not None:
                            turns.append({"message": message, "reply": output.text, "trace": output.result.to_dict()})
                        else:
                            turns and turns[-1].setdefault("commands_after", []).append([message, output.text])
        except Exception as e:                 # a crash of the agent is a failed task, not the end of the run
            crash = f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=-4)}"
        records = leaves.all()
    return {"turns": turns, "records": records, "asked": len(asked), "crash": crash}


def check_allowed(tasks: list[Task], runs: int, out: Path, final: bool, info: dict, results: Path = RESULTS) -> None:
    """Raises RunRefused before anything is paid for."""
    if out.exists():
        raise RunRefused(f"{out} exists: a saved run is never overwritten")
    if not out.resolve().is_relative_to(results.resolve()) or out.resolve() == results.resolve():
        raise RunRefused(f"the results must be inside {results}")
    named_final = out.resolve().relative_to(results.resolve()).parts[0].startswith("final_")
    if not final:
        if any(t.id.startswith("h") for t in tasks):
            raise RunRefused("holdout tasks run only with --final")
        if info["holdout_documents"]:
            raise RunRefused("HR_HOLDOUT_DOCS=1 is only for --final")
        if named_final:
            raise RunRefused("a folder final_* is only for --final")
        return
    earlier = sorted(p.name for p in results.glob("final_*")) if results.exists() else []
    if earlier:
        raise RunRefused(f"there is a final run already: {earlier}. After it the holdout tasks are not independent")
    if not named_final:
        raise RunRefused("the folder of the final run must be evals/results/final_*")
    if not info["holdout_documents"]:
        raise RunRefused("the final run needs HR_HOLDOUT_DOCS=1")
    if info["uncommitted_changes"] is not False:
        raise RunRefused("the final run needs a commit without other changes")
    if runs < 3:
        raise RunRefused("the final run needs at least 3 runs of each task")


def run_all(tasks: list[Task], runs: int, out: Path, base: Settings, model_for: Callable, final: bool = False,
            max_total_usd: float = 1.0, search: Tool | None = None, server=None, results: Path = RESULTS,
            say: Callable[[str], None] = print) -> dict:
    """All tasks once, then all of them again. Each result is saved at once, so a stopped run keeps what it has."""
    info = run_info()
    check_allowed(tasks, runs, out, final, info, results)
    out.mkdir(parents=True)
    cache = ROOT / "runtime" / "cache" / "rerank_scores.json"
    manifest = {"started": datetime.now().astimezone().isoformat(timespec="seconds"), "final": final, "runs": runs,
                "tasks": [t.id for t in tasks], "expected_results": runs * len(tasks),
                "settings": base.model_dump(mode="json"), "run": info, "max_total_usd": max_total_usd,
                "search_cache_at_start_bytes": cache.stat().st_size if cache.exists() else 0}
    _save(out / "manifest.json", manifest)
    spent, done = 0.0, 0
    for n in range(1, runs + 1):
        for task in tasks:
            if spent >= max_total_usd:
                say(f"STOPPED: ${spent:.4f} of ${max_total_usd} is spent, {done} of {runs * len(tasks)} results")
                return write_report(out)
            run = run_task(task, model_for, base, search, server)
            result = judge(task, run)
            # a failed attempt may have been billed too
            spent, done = spent + result["metrics"]["usd"] + result["metrics"]["unconfirmed_usd"], done + 1
            _save(out / f"run{n}" / f"{task.id}.json",
                  {"id": task.id, "run": n, **result, "task": task.model_dump(mode="json"), **run})
            say(f"run {n}  {task.id}  {result['status']:<7} ${result['metrics']['usd']:.5f}  "
                f"{sum(result['metrics']['seconds']):.0f} s  {'; '.join([*result['failed'], *result['unmet']])[:300]}")
    return write_report(out)


def _save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")

"""Puts the agent together for one signed-in user: the model, the search, the HR data server and the system prompt."""
import hashlib
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from .config import CORPUS, ROOT, Settings, corpus_files, load_system_prompt
from .faults import parse_faults, with_faults
from .leave import LeaveStore, make_leave_tool
from .llm import ChatModel
from .loop import Agent
from .mcp_client import HrDataClient, server_params
from .search_tool import make_search_tool
from .tools import Tool, lint


def session_prompt(settings: Settings, caller_id: str, server_instructions: str) -> str:
    """The versioned prompt, then the facts of this session. They come from the application, not from the chat."""
    return (f"{load_system_prompt(settings.system_prompt)}\n\n"
            f"HR data server\n{server_instructions}\n\n"
            f"Session\nToday: {settings.today}. Signed-in user: {caller_id}.")


def git_state(root: Path = ROOT) -> dict:
    """The commit, and whether anything else changed. The results that a run writes do not count."""
    def git(*args: str) -> str | None:
        try:
            done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, encoding="utf-8",
                                  errors="replace", timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    commit = git("rev-parse", "HEAD")
    changes = git("status", "--porcelain", "--", ".", ":(exclude)evals/results") if commit else None
    return {"commit": commit, "uncommitted_changes": None if changes is None else bool(changes)}


def run_info() -> dict:
    """What a saved run used besides its settings."""
    files = corpus_files()
    return {**git_state(), "holdout_documents": "holdout.jsonl" in files,
            "corpus_sha256": {name: hashlib.sha256((CORPUS / name).read_bytes()).hexdigest() for name in files}}


@contextmanager
def open_agent(model: ChatModel, settings: Settings, caller_id: str, search_tool: Tool | None = None,
               server=None, confirm=None, faults: str | None = None,
               leave_db: Path = ROOT / "runtime" / "leave_requests.db", **agent_options) -> Iterator[Agent]:
    """`confirm(tool name, preview)` asks a person about an action; without it no action is possible. `search_tool`,
    `server` and `agent_options` (clock, sleep) are replaced in tests."""
    with HrDataClient(server or server_params(caller_id, settings.today), settings.hr_data_tools) as hr:
        search = search_tool or make_search_tool(settings.search_tool)
        leave = make_leave_tool(settings.leave_tool, LeaveStore(leave_db))
        tools = {search.name: search, **hr.tools, leave.name: leave}
        if found := lint(tools):
            raise ValueError("tool descriptions: " + "; ".join(found))
        tools = with_faults(tools, parse_faults(faults, tools))
        agent = Agent(model, tools, session_prompt(settings, caller_id, hr.instructions), settings,
                      confirm=confirm, **agent_options)
        agent.faults = faults or None
        agent.run_info = run_info()
        agent.session = {"caller_id": caller_id, "today": settings.today}
        yield agent

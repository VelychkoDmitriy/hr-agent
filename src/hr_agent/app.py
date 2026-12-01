"""Puts the agent together for one signed-in user: the model, the search, the HR data server and the system prompt."""
from collections.abc import Iterator
from contextlib import contextmanager

from .config import Settings, load_system_prompt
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


@contextmanager
def open_agent(model: ChatModel, settings: Settings, caller_id: str, search_tool: Tool | None = None,
               server=None) -> Iterator[Agent]:
    """`search_tool` and `server` are replaced in tests."""
    with HrDataClient(server or server_params(caller_id, settings.today), settings.hr_data_tools,
                      caller_id) as hr:
        search = search_tool or make_search_tool(settings.search_tool)
        tools = {search.name: search, **hr.tools}
        if found := lint(tools):
            raise ValueError("tool descriptions: " + "; ".join(found))
        agent = Agent(model, tools, session_prompt(settings, caller_id, hr.instructions), settings)
        agent.session = {"caller_id": caller_id, "today": settings.today}
        yield agent

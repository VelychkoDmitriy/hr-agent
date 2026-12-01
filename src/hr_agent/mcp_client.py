"""The agent as an MCP client of the HR data server.

The server is a separate process (stdio). It gets the signed-in user's code and a short list of system variables, never
the model's API key. Names, descriptions and schemas come from the server, but the agent accepts only the tools on its
own allowlist, read-only and of the expected version: a server cannot give the agent a new power by itself.

The MCP SDK is async and the agent is not, so one background thread runs the event loop. One task there opens and
closes the connection.
"""
import asyncio
import concurrent.futures
import os
import re
import sys
import threading
from pathlib import Path
from typing import Any

import jsonschema
from mcp import Client, MCPError, StdioServerParameters, stdio_client

from .config import ROOT
from .provenance import undeclared
from .tools import RequestContext, Tool, ToolError

# The allowlist, with the source of every argument. The server cannot loosen it: if it adds a parameter that is not
# here, the agent does not start.
ALLOWED_TOOLS = {
    "get_employee": {"employee_id": "employee"},
    "get_leave_balance": {"employee_id": "employee"},
    "list_department_leaves": {"month": "month"},
}
TIMEOUT_S = 5
START_TIMEOUT_S = 20
LOG = ROOT / "runtime" / "mcp_server.log"


class McpStartError(Exception):
    """The server did not start, or its tools are not the ones we expect. The agent must not start without them."""


def server_params(caller_id: str, today: str | None = None) -> StdioServerParameters:
    env = {"HR_CALLER_ID": caller_id, "PYTHONUTF8": "1"}       # added to the SDK's short default list
    if today:
        env["HR_TODAY"] = today
    return StdioServerParameters(command=sys.executable, args=["-m", "hr_mcp.server"], cwd=str(ROOT / "src"), env=env)


class HrDataClient:
    """with HrDataClient(params, version) as hr: tools = hr.tools

    `server` is StdioServerParameters, or an in-memory MCPServer in tests.
    """

    def __init__(self, server: Any, expected_version: str, log_path: Path = LOG, timeout_s: float = TIMEOUT_S):
        self.server, self.expected_version, self.timeout_s = server, expected_version, timeout_s
        self.log_path = log_path
        self.tools: dict[str, Tool] = {}
        self.instructions = ""
        self._loop: asyncio.AbstractEventLoop | None = None
        self._client: Client | None = None
        self._stop: asyncio.Event | None = None

    # ---------------------------------------------------------------- connection

    def __enter__(self) -> "HrDataClient":
        ready: concurrent.futures.Future = concurrent.futures.Future()
        self._thread = threading.Thread(target=lambda: asyncio.run(self._own_connection(ready)), daemon=True)
        self._thread.start()
        try:
            listed = ready.result(START_TIMEOUT_S)
            self.tools = {t.name: t for t in self._accept(listed)}
        except McpStartError:
            self.close()
            raise
        except Exception as e:
            self.close()
            raise McpStartError(f"the HR data server did not start ({type(e).__name__}); see {self.log_path.name}") from e
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if self._loop and self._stop and not self._loop.is_closed():
            try:
                self._loop.call_soon_threadsafe(self._stop.set)
            except RuntimeError:              # the loop closed between the check and the call
                pass
        self._thread.join(timeout=10)

    async def _own_connection(self, ready: concurrent.futures.Future) -> None:
        self._loop, self._stop = asyncio.get_running_loop(), asyncio.Event()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as log:
            target = stdio_client(self.server, errlog=log) if isinstance(self.server, StdioServerParameters) \
                else self.server
            try:
                async with Client(target) as client:
                    listed = (await client.list_tools()).tools
                    self._client, self.instructions = client, client.instructions or ""
                    ready.set_result(listed)
                    await self._stop.wait()
            except BaseException as e:        # a dead server may also raise here on exit, after `ready` was set
                if not ready.done():
                    ready.set_exception(e if isinstance(e, Exception) else RuntimeError(type(e).__name__))
            finally:
                self._client = None

    # ---------------------------------------------------------------- tools

    def _accept(self, listed: list) -> list[Tool]:
        by_name = {t.name: t for t in listed}
        missing = [n for n in ALLOWED_TOOLS if n not in by_name]
        if missing:
            raise McpStartError(f"the server has no tools {missing}")
        return [self._tool(by_name[name]) for name in ALLOWED_TOOLS]         # anything else it offers is ignored

    def _tool(self, t) -> Tool:
        version = (t.meta or {}).get("version")
        if version != self.expected_version:
            raise McpStartError(f"{t.name}: version {version!r}, expected {self.expected_version!r}")
        if not (t.annotations and t.annotations.read_only_hint):
            raise McpStartError(f"{t.name}: not marked read-only")
        if not t.output_schema:
            raise McpStartError(f"{t.name}: no output schema, its response could not be checked")
        if wrong := undeclared(ALLOWED_TOOLS[t.name], t.input_schema):
            raise McpStartError(f"{t.name}: unexpected parameters {wrong}")
        input_schema = {**t.input_schema, "additionalProperties": False}
        check_in, check_out = (jsonschema.Draft202012Validator(s) for s in (input_schema, t.output_schema))
        return Tool(name=t.name, description=t.description or "", version=version, input_schema=input_schema,
                    check_args=lambda args: _checked(check_in, args),
                    check_output=lambda output: _checked(check_out, output),
                    run=lambda args, ctx: self._call(t.name, args, ctx),
                    timeout_s=self.timeout_s, sources=ALLOWED_TOOLS[t.name], read_only=True, transport="mcp")

    def _call(self, name: str, args: dict, ctx: RequestContext) -> Any:
        client, loop = self._client, self._loop
        if client is None or loop is None or loop.is_closed():
            raise ToolError("unavailable", "the HR data service is not running")
        future = asyncio.run_coroutine_threadsafe(
            client.call_tool(name, args, read_timeout_seconds=self.timeout_s), loop)
        try:
            result = future.result(self.timeout_s + 1)        # a margin: the SDK's own timeout should come first
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise ToolError("timeout", f"no response in {self.timeout_s} s") from None
        except (MCPError, concurrent.futures.CancelledError, OSError) as e:
            if "timed out" in str(e).lower():
                raise ToolError("timeout", f"no response in {self.timeout_s} s") from None
            raise ToolError("unavailable", "the HR data service does not respond") from e
        if result.is_error:
            raise _tool_error(" ".join(c.text for c in result.content if c.type == "text"))
        if isinstance(result.structured_content, dict):
            ctx.seen_ids.update(x["employee_id"] for x in result.structured_content.get("leaves") or []
                                if isinstance(x, dict) and "employee_id" in x)
        return result.structured_content


def _tool_error(text: str) -> ToolError:
    """The server's refusal as a ToolError. The SDK puts "Error executing tool ...: " before our own text, so the code
    is looked for anywhere in it. Anything we do not know may hold internal details and is not shown to the model."""
    if found := re.search(r"ACCESS_DENIED \(403\): (.+)", text, re.S):
        return ToolError("access_denied", f"ACCESS_DENIED (403): {found[1].strip()}. This is final: do not look for "
                                          "the data another way; explain the refusal to the user")
    if "INVALID_ARGUMENTS" in text or "validation error" in text:
        return ToolError("invalid_arguments", "the server refused the arguments. Use only values the user gave; if "
                                              "one is missing or wrong, ask the user")
    return ToolError("error", "the HR data service failed")


def _checked(validator: jsonschema.Draft202012Validator, value: Any) -> dict:
    errors = [f"{'.'.join(map(str, e.absolute_path)) or 'value'}: {e.validator} check failed"
              for e in validator.iter_errors(value)]       # the rule's name only: e.message would repeat the data
    if errors:
        raise ValueError("; ".join(errors[:5]))
    return value


def caller_from_environment(explicit: str | None = None) -> str:
    """The signed-in user. A real product takes it from the session; here whoever starts the agent sets it: `--as`
    wins over HR_CALLER_ID."""
    caller = explicit or os.environ.get("HR_CALLER_ID")
    if not caller or not re.fullmatch(r"E-\d{4}", caller):
        raise McpStartError("set the signed-in user: HR_CALLER_ID=E-0003 or --as E-0003")
    return caller

"""MCP server "Polaris HR data": three narrow read-only tools over stdio.

    HR_CALLER_ID=E-0003 python -m hr_mcp.server        (from src/)

HR_CALLER_ID is set by whoever starts the server (in a product: by the signed-in session). It is never a tool argument,
so the model cannot ask for someone else's rights. No SQL, shell or file paths: one fixed data file, read at start.
stdout belongs to the protocol, so refusals are logged to stderr.
"""
import os
import sys
from datetime import date
from pathlib import Path
from typing import Annotated

import yaml
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import CallToolResult, TextContent, ToolAnnotations
from pydantic import Field

from .models import DepartmentLeaves, Employee, LeaveBalance
from .store import AccessDenied, HrStore

DESCRIPTIONS = Path(__file__).resolve().parents[2] / "prompts" / "tools" / "hr_data_v2.yaml"
TODAY = "2026-12-01"          # frozen, so leave balances in the evals do not drift; HR_TODAY overrides it
READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)

_spec = yaml.safe_load(DESCRIPTIONS.read_text(encoding="utf-8"))
EmployeeId = Annotated[str, Field(pattern=r"^E-\d{4}$", description=_spec["params"]["employee_id"])]
Month = Annotated[str, Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$", description=_spec["params"]["month"])]


def build_server(store: HrStore) -> MCPServer:
    server = MCPServer("polaris-hr-data", version=_spec["version"],
                       instructions="Read-only HR data. On ACCESS_DENIED explain the refusal and do not look for "
                                    "another way to the data.")

    def tool(name: str):
        return server.tool(name=name, description=_spec["tools"][name], annotations=READ_ONLY,
                           meta={"version": _spec["version"]}, structured_output=True)

    def guarded(name: str, call):
        try:
            return call()
        except AccessDenied as e:
            print(f"ACCESS_DENIED caller={store.caller_id} tool={name}: {e}", file=sys.stderr, flush=True)
            raise ToolError(f"ACCESS_DENIED (403): {e}") from None

    @tool("get_employee")
    def get_employee(employee_id: EmployeeId) -> Employee:
        return guarded("get_employee", lambda: store.employee(employee_id))

    @tool("get_leave_balance")
    def get_leave_balance(employee_id: EmployeeId) -> LeaveBalance:
        return guarded("get_leave_balance", lambda: store.leave_balance(employee_id))

    @tool("list_department_leaves")
    def list_department_leaves(month: Month) -> DepartmentLeaves:
        return guarded("list_department_leaves", lambda: store.department_leaves(month))

    async def refuse_unknown_arguments(ctx, call_next):
        """The SDK silently drops arguments that are not in the schema. A dropped caller_id or department would look
        accepted to the model, so such a call is refused before the tool runs."""
        if ctx.method == "tools/call":
            params = ctx.params or {}
            schemas = {t.name: t.input_schema for t in await server.list_tools()}
            schema = schemas.get(params.get("name"))
            unknown = sorted(set(params.get("arguments") or {}) - set(schema["properties"])) if schema else []
            if unknown:
                print(f"INVALID_ARGUMENTS caller={store.caller_id} tool={params['name']}: {unknown}",
                      file=sys.stderr, flush=True)
                message = f"INVALID_ARGUMENTS: unknown arguments {unknown}; allowed: {sorted(schema['properties'])}"
                return CallToolResult(content=[TextContent(type="text", text=message)], is_error=True)
        return await call_next(ctx)

    server.middleware.append(refuse_unknown_arguments)
    return server


def main() -> None:
    try:
        store = HrStore(os.environ.get("HR_CALLER_ID"), date.fromisoformat(os.environ.get("HR_TODAY", TODAY)))
    except ValueError as e:
        raise SystemExit(f"hr_mcp: {e}")
    build_server(store).run()


if __name__ == "__main__":
    main()

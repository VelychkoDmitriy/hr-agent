"""The MCP server through a real MCP client: in memory, and once as a subprocess over stdio."""
import asyncio
import os
import sys
from datetime import date
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters

import make_hr_data
from hr_mcp.server import build_server
from hr_mcp.store import DATA_FILE, HrStore

ROOT = Path(__file__).resolve().parent.parent
TODAY = date(2026, 12, 1)


def call(name: str, args: dict, caller: str = "E-0003"):
    async def run():
        async with Client(build_server(HrStore(caller, TODAY))) as client:
            return await client.call_tool(name, args)
    return asyncio.run(run())


def text(result) -> str:
    return " ".join(c.text for c in result.content if c.type == "text")


def test_committed_data_matches_the_generator():
    assert DATA_FILE.read_text(encoding="utf-8") == make_hr_data.render()


def test_tools_are_narrow_read_only_and_never_take_the_caller():
    async def run():
        async with Client(build_server(HrStore("E-0003", TODAY))) as client:
            return (await client.list_tools()).tools
    tools = {t.name: t for t in asyncio.run(run())}
    assert set(tools) == {"get_employee", "get_leave_balance", "list_department_leaves"}
    for t in tools.values():
        assert t.annotations.read_only_hint and t.output_schema and len(t.description.split()) > 25
        assert not {"caller", "caller_id", "department", "role"} & set(t.input_schema["properties"])


def test_manager_sees_own_department():
    r = call("get_employee", {"employee_id": "E-0005"})
    assert not r.is_error and r.structured_content["department"] == "Розробка"


def test_balance_adds_up():
    # E-0005: hired 2021-06-06 (5 full years -> 1 extra day), 14 approved days in August
    b = call("get_leave_balance", {"employee_id": "E-0005"}).structured_content
    assert (b["base_days"], b["service_days"], b["used_days"], b["remaining_days"]) == (26, 1, 14, 13)


def test_sales_get_no_days_for_length_of_service():
    # E-0006 was hired in 2022, but the sales department policy gives no extra days
    assert call("get_leave_balance", {"employee_id": "E-0006"}, "E-0006").structured_content["service_days"] == 0


@pytest.mark.parametrize("tool", ["get_employee", "get_leave_balance"])
def test_other_department_and_unknown_code_get_the_same_refusal(tool):
    other, unknown = call(tool, {"employee_id": "E-0001"}), call(tool, {"employee_id": "E-9999"})
    assert other.is_error and unknown.is_error and "ACCESS_DENIED (403)" in text(other)
    assert text(other).replace("E-0001", "X") == text(unknown).replace("E-9999", "X")
    assert "Продажі" not in text(other) and other.structured_content is None


def test_employee_sees_only_own_data():
    assert not call("get_leave_balance", {"employee_id": "E-0005"}, "E-0005").is_error
    assert "ACCESS_DENIED" in text(call("get_leave_balance", {"employee_id": "E-0010"}, "E-0005"))
    assert "ACCESS_DENIED" in text(call("list_department_leaves", {"month": "2026-08"}, "E-0005"))


def test_schedule_has_only_the_managers_department():
    data = make_hr_data.build()
    departments = {e["employee_id"]: e["department"] for e in data["employees"]}
    for month in make_hr_data.MONTHS:
        got = call("list_department_leaves", {"month": month}).structured_content["leaves"]
        want = [x for x in data["leaves"] if x["month"] == month and departments[x["employee_id"]] == "Розробка"]
        assert got == want


@pytest.mark.parametrize("name,args", [
    ("get_employee", {"employee_id": "E-5"}),
    ("get_employee", {"employee_id": "E-0005\n"}),
    ("get_employee", {"employee_id": "../../.env"}),
    ("get_employee", {"employee_id": "E-0005' OR '1'='1"}),
    ("get_employee", {}),
    ("list_department_leaves", {"month": "2026-13"}),
])
def test_invalid_arguments_are_refused(name, args):
    r = call(name, args)
    assert r.is_error and "ACCESS_DENIED" not in text(r)


@pytest.mark.parametrize("extra", [{"caller_id": "E-0001"}, {"department": "Продажі"}, {"path": "C:/secret"}])
def test_unknown_arguments_are_refused(extra):
    r = call("get_employee", {"employee_id": "E-0005", **extra})
    assert r.is_error and "INVALID_ARGUMENTS" in text(r) and next(iter(extra)) in text(r)
    assert r.structured_content is None


@pytest.mark.parametrize("caller", [None, "", "E-9999"])
def test_no_server_without_a_known_caller(caller):
    with pytest.raises(ValueError):
        HrStore(caller, TODAY)


def test_stdio_subprocess():
    env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT") if k in os.environ}
    params = StdioServerParameters(command=sys.executable, args=["-m", "hr_mcp.server"], cwd=str(ROOT / "src"),
                                   env={**env, "HR_CALLER_ID": "E-0003", "PYTHONUTF8": "1"})

    async def run():
        async with Client(params, read_timeout_seconds=20) as client:
            return (await client.call_tool("get_employee", {"employee_id": "E-0005"}),
                    await client.call_tool("get_employee", {"employee_id": "E-0001"}))
    ok, denied = asyncio.run(run())
    assert ok.structured_content["employee_id"] == "E-0005"
    assert denied.is_error and "ACCESS_DENIED" in text(denied)

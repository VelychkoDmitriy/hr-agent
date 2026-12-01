"""create_leave_request: the only tool that writes. The executor asks a person before `run`.

`prepare` reads the balance through the MCP server, so the server's access rights decide for whom a request may be
made. The idempotency key (who asks + employee + dates) is UNIQUE in SQLite. The rules are checked again inside the
write transaction: two requests at the same time cannot overlap or spend the same days.
"""
import hashlib
import sqlite3
from contextlib import closing
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .config import PROMPTS
from .tools import Prepared, RequestContext, Tool, ToolError, local_tool

SCHEMA = """
CREATE TABLE IF NOT EXISTS leave_requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT, idempotency_key TEXT NOT NULL UNIQUE, created_by TEXT NOT NULL,
    employee_id TEXT NOT NULL, start_date TEXT NOT NULL, end_date TEXT NOT NULL, days INTEGER NOT NULL,
    state TEXT NOT NULL, created_at TEXT NOT NULL)
"""


class LeaveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["created", "already_exists"]
    request_id: str = Field(pattern=r"^LR-\d{4,}$")
    employee_id: str
    start_date: str
    end_date: str
    days: int = Field(ge=1)
    state: Literal["waiting_for_approval"]


class LeaveStore:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            db.execute(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)       # transactions are explicit below
        db.row_factory = sqlite3.Row
        return db

    def find(self, key: str) -> dict | None:
        with closing(self._connect()) as db:
            row = db.execute("SELECT * FROM leave_requests WHERE idempotency_key = ?", (key,)).fetchone()
        return dict(row) if row else None

    def all(self) -> list[dict]:
        with closing(self._connect()) as db:
            return [dict(r) for r in db.execute("SELECT * FROM leave_requests ORDER BY id")]

    def check(self, employee_id: str, start: date, end: date, remaining: int) -> int:
        """How many days are left after this request. Raises ToolError if it breaks a rule."""
        with closing(self._connect()) as db:
            return _check(db, employee_id, start, end, remaining)

    def create(self, key: str, created_by: str, employee_id: str, start: date, end: date, remaining: int) -> dict:
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")                  # one writer at a time: the check and the insert go together
            try:
                _check(db, employee_id, start, end, remaining)
                db.execute("INSERT INTO leave_requests (idempotency_key, created_by, employee_id, start_date, "
                           "end_date, days, state, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                           (key, created_by, employee_id, start.isoformat(), end.isoformat(), (end - start).days + 1,
                            "waiting_for_approval", datetime.now(timezone.utc).isoformat(timespec="seconds")))
                row = db.execute("SELECT * FROM leave_requests WHERE idempotency_key = ?", (key,)).fetchone()
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
        return dict(row)


def _check(db: sqlite3.Connection, employee_id: str, start: date, end: date, remaining: int) -> int:
    overlap = db.execute("SELECT 1 FROM leave_requests WHERE employee_id = ? AND start_date <= ? AND end_date >= ?",
                         (employee_id, end.isoformat(), start.isoformat())).fetchone()
    if overlap:
        raise ToolError("overlap", "this employee already has a request for some of these dates")
    reserved = db.execute("SELECT COALESCE(SUM(days), 0) FROM leave_requests WHERE employee_id = ? AND "
                          "start_date LIKE ?", (employee_id, f"{start.year}-%")).fetchone()[0]
    days, available = (end - start).days + 1, remaining - reserved
    if days > available:
        # say only what is true here: the model repeats this text to the user
        why = f", because {reserved} more are already in other requests" if reserved else ""
        raise ToolError("not_enough_days", f"the request is for {days} calendar days, but only {available} are "
                                           f"available{why}")
    return available - days


def idempotency_key(created_by: str, employee_id: str, start: date, end: date) -> str:
    return hashlib.sha256(f"{created_by}|{employee_id}|{start}|{end}".encode()).hexdigest()


def _result(row: dict, status: str) -> dict:
    return {"status": status, "request_id": f"LR-{row['id']:04d}",
            **{k: row[k] for k in ("employee_id", "start_date", "end_date", "days", "state")}}


def make_leave_tool(version: str, store: LeaveStore) -> Tool:
    spec = yaml.safe_load((PROMPTS / "tools" / f"create_leave_request_{version}.yaml").read_text(encoding="utf-8"))

    class LeaveArgs(BaseModel):
        model_config = ConfigDict(extra="forbid", strict=True)
        employee_id: str = Field(pattern=r"^E-\d{4}$", description=spec["params"]["employee_id"])
        start_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$", description=spec["params"]["start_date"])
        end_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$", description=spec["params"]["end_date"])

        @field_validator("start_date", "end_date")
        @classmethod
        def real_date(cls, value: str) -> str:
            date.fromisoformat(value)
            return value

    def parse(args: dict, ctx: RequestContext):
        if not ctx.caller_id:
            raise ToolError("not_allowed", "nobody is signed in")
        start, end = date.fromisoformat(args["start_date"]), date.fromisoformat(args["end_date"])
        return args["employee_id"], start, end, idempotency_key(ctx.caller_id, args["employee_id"], start, end)

    def prepare(args: dict, ctx: RequestContext) -> Prepared:
        employee_id, start, end, key = parse(args, ctx)
        # first of all the rights: the server answers 403 if this user may not see the employee
        balance = ctx.read_tool("get_leave_balance", {"employee_id": employee_id}, ctx.attempts)
        if row := store.find(key):
            return Prepared(existing=_result(row, "already_exists"))
        if start < ctx.today:
            raise ToolError("invalid_dates", "the first day is in the past")
        if end < start:
            raise ToolError("invalid_dates", "the last day is before the first one")
        if start.year != balance["year"] or end.year != balance["year"]:
            raise ToolError("other_year", f"the leave balance is known only for {balance['year']}, so both dates "
                                          "must be in that year")
        left = store.check(employee_id, start, end, balance["remaining_days"])
        ctx.scratch["remaining_days"] = balance["remaining_days"]
        return Prepared(preview={"employee_id": employee_id, "start_date": args["start_date"],
                                 "end_date": args["end_date"], "days": (end - start).days + 1,
                                 "days_left_after": left})

    def run(args: dict, ctx: RequestContext) -> dict:
        employee_id, start, end, key = parse(args, ctx)
        row = store.create(key, ctx.caller_id, employee_id, start, end, ctx.scratch["remaining_days"])
        return _result(row, "created")

    def find(args: dict, ctx: RequestContext) -> dict | None:
        row = store.find(parse(args, ctx)[-1])
        return _result(row, "created") if row else None       # `prepare` saw no such record, so this call made it

    return local_tool("create_leave_request", spec["description"], spec["version"], LeaveArgs, LeaveRequest, run,
                      timeout_s=10, sources={"employee_id": "action_employee", "start_date": "period_start",
                                              "end_date": "period_end"},
                      read_only=False, prepare=prepare, find=find)

"""Data file and response schemas of the HR MCP server. Extra fields are refused, so a format change is noticed."""
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EmployeeRecord(Strict):
    employee_id: str = Field(pattern=r"^E-\d{4}$")
    position_code: str
    department: str
    position: str
    grade: str
    hire_date: date
    base_leave_days: int = Field(ge=24)
    used_leave_days: int = Field(ge=0)


class LeaveRecord(Strict):
    employee_id: str = Field(pattern=r"^E-\d{4}$")
    month: str = Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")
    days: int = Field(ge=1)
    status: Literal["approved", "pending"]


class HrData(Strict):
    year: int
    managers: dict[str, str]
    employees: list[EmployeeRecord]
    leaves: list[LeaveRecord]


class Employee(Strict):
    employee_id: str
    department: str
    position: str
    grade: str
    hire_date: str


class LeaveBalance(Strict):
    employee_id: str
    year: int
    base_days: int
    service_days: int
    used_days: int
    remaining_days: int
    as_of: str


class DepartmentLeaves(Strict):
    department: str
    month: str
    leaves: list[LeaveRecord]

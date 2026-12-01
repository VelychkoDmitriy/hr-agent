"""Read-only HR data with access rules. The caller is fixed when the store is created and never passed per call."""
import json
from datetime import date
from pathlib import Path

from .models import DepartmentLeaves, Employee, EmployeeRecord, HrData, LeaveBalance

DATA_FILE = Path(__file__).resolve().parents[2] / "data" / "hr" / "hr_data.json"


class AccessDenied(Exception):
    pass


class HrStore:
    def __init__(self, caller_id: str | None, today: date, data_file: Path = DATA_FILE):
        data = HrData.model_validate(json.loads(data_file.read_text(encoding="utf-8")))
        self._employees = {e.employee_id: e for e in data.employees}
        if caller_id not in self._employees:          # fail closed: no caller, no server
            raise ValueError("HR_CALLER_ID must be the code of an existing employee")
        self._data, self._today, self.caller_id = data, today, caller_id
        self._managed = data.managers.get(caller_id)

    def _visible(self, employee_id: str) -> EmployeeRecord:
        e = self._employees.get(employee_id)
        if e is None or not (e.employee_id == self.caller_id or (self._managed and e.department == self._managed)):
            # the same answer for an unknown code and for another department: codes cannot be probed
            raise AccessDenied(f"no access to {employee_id}: it is not among the employees this user may see")
        return e

    def employee(self, employee_id: str) -> Employee:
        e = self._visible(employee_id)
        return Employee(employee_id=e.employee_id, department=e.department, position=e.position, grade=e.grade,
                        hire_date=e.hire_date.isoformat())

    def leave_balance(self, employee_id: str) -> LeaveBalance:
        e = self._visible(employee_id)
        # company leave policy: 1 day per 3 full years, at most 3; the sales department policy gives none
        service = 0 if e.department == "Продажі" else min(full_years(e.hire_date, self._today) // 3, 3)
        return LeaveBalance(employee_id=e.employee_id, year=self._data.year, base_days=e.base_leave_days,
                            service_days=service, used_days=e.used_leave_days,
                            remaining_days=e.base_leave_days + service - e.used_leave_days,
                            as_of=self._today.isoformat())

    def department_leaves(self, month: str) -> DepartmentLeaves:
        if not self._managed:
            raise AccessDenied("only a manager may see the leave schedule of a department")
        rows = [x for x in self._data.leaves
                if x.month == month and self._employees[x.employee_id].department == self._managed]
        return DepartmentLeaves(department=self._managed, month=month, leaves=rows)


def full_years(start: date, today: date) -> int:
    return today.year - start.year - ((today.month, today.day) < (start.month, start.day))

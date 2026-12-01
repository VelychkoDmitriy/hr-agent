"""Generate data/hr/hr_data.json: synthetic employees of the fictional company, codes instead of names.

    python scripts/make_hr_data.py

Positions and the 2026 leave schedule follow the block 2 tables (staff list, leave schedule). Hire dates and used days
are made up with fixed formulas, so the file is always the same. A test checks that the committed file is up to date.
"""
import json
from datetime import date
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "hr" / "hr_data.json"

STAFF = [  # code, department, position, grade, annual leave days
    ("ENG-01", "Розробка", "Junior Developer", "G1", 26), ("ENG-02", "Розробка", "Middle Developer", "G2", 26),
    ("ENG-03", "Розробка", "Senior Developer", "G3", 28), ("ENG-04", "Розробка", "Tech Lead", "G4", 28),
    ("QA-01", "Тестування", "QA Engineer", "G2", 26), ("SAL-01", "Продажі", "Sales Manager", "G2", 26),
    ("SAL-02", "Продажі", "Head of Sales", "G4", 28), ("HR-01", "HR", "HR Generalist", "G2", 26),
    ("HR-02", "HR", "Recruiter", "G2", 26), ("FIN-01", "Фінанси", "Accountant", "G2", 26),
    ("ADM-01", "Адміністрація", "Office Manager", "G1", 26), ("WH-01", "Склад", "Warehouse Operator", "G1", 26),
]
MONTHS = ["2026-01", "2026-03", "2026-05", "2026-06", "2026-07", "2026-08", "2026-09", "2026-10", "2026-12"]
MANAGERS = {"E-0003": "Розробка", "E-0006": "Продажі"}   # employee -> the department they may see


def build() -> dict:
    employees, leaves = [], []
    for i in range(1, 25):
        code, department, position, grade, days = STAFF[(i * 5) % len(STAFF)]
        employee_id, month, length = f"E-{i:04d}", MONTHS[i % len(MONTHS)], 14 if i % 3 else 7
        status = "approved" if i % 4 else "pending"
        employees.append({
            "employee_id": employee_id, "position_code": code, "department": department, "position": position,
            "grade": grade, "hire_date": date(2016 + i % 10, 1 + i % 12, 1 + i % 28).isoformat(),
            "base_leave_days": days,
            "used_leave_days": length if status == "approved" and month < "2026-12" else 0,
        })
        leaves.append({"employee_id": employee_id, "month": month, "days": length, "status": status})
    return {"year": 2026, "managers": MANAGERS, "employees": employees, "leaves": leaves}


def render() -> str:
    return json.dumps(build(), ensure_ascii=False, indent=1) + "\n"


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(), encoding="utf-8", newline="\n")
    print(f"{OUT.name}: {len(build()['employees'])} employees")

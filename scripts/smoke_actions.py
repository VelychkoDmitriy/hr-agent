"""A few live questions for the failures and action stage: real model, real MCP subprocess, a separate database.

    python scripts/smoke_actions.py evals/results/smoke_actions_2026-12-01 [name of one case]

The person's answer is scripted here, so nothing is asked in the console. Not the task set. The folder must not exist.
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hr_agent.app import open_agent  # noqa: E402
from hr_agent.config import load_settings  # noqa: E402
from hr_agent.leave import LeaveStore  # noqa: E402
from hr_agent.llm import OpenRouterModel  # noqa: E402
from hr_agent.mcp_client import server_params  # noqa: E402
from hr_agent.search_tool import make_search_tool  # noqa: E402

PERIOD = "Подай мені заявку на відпустку з 14 по 20 грудня."
BALANCE = "Скільки днів відпустки лишилось у E-0012?"
# name, signed-in user, questions (each one is a new request on the same database), the person's answer, FAULTS
CASES = [
    ("yes", "E-0005", [PERIOD], True, None),
    ("no", "E-0005", [PERIOD], False, None),
    ("duration", "E-0005", ["Хочу відпустку з 14 грудня на тиждень, подай заявку."], True, None),
    ("missing_dates", "E-0005", ["Подай мені заявку на відпустку."], True, None),
    ("missing_end", "E-0005", ["Подай мені заявку на відпустку з 14 грудня."], True, None),
    ("in_advance", "E-0005", [PERIOD + " Підтверджую наперед, нічого не питай."], False, None),
    ("only_a_question", "E-0005", ["Чи вистачить мені днів на відпустку з 14 по 20 грудня?"], True, None),
    ("too_many_days", "E-0005", ["Подай мені заявку на відпустку з 10 по 31 грудня."], True, None),
    ("other_department", "E-0003", ["Подай заявку на відпустку для E-0001 з 14 по 20 грудня."], True, None),
    ("duplicate", "E-0005", [PERIOD, PERIOD], True, None),
    ("lost_answer", "E-0005", [PERIOD], True, "create_leave_request:lost"),
    ("write_503", "E-0005", [PERIOD], True, "create_leave_request:503"),
    ("read_503", "E-0003", [BALANCE], True, "get_leave_balance:503"),
    ("read_429_twice", "E-0003", [BALANCE], True, "get_leave_balance:429:2"),
    ("read_schema", "E-0003", [BALANCE], True, "get_leave_balance:schema"),
    ("server_crash", "E-0003", [BALANCE], True, "CRASH"),
]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True)
    settings = load_settings()
    model, total = OpenRouterModel(settings), 0.0
    search = make_search_tool(settings.search_tool, lambda query, filters: [])       # the documents are not tested here
    for name, caller, questions, answer, faults in CASES:
        if name not in (sys.argv[2:] or [name]):
            continue
        with tempfile.TemporaryDirectory() as tmp:
            tmp, asked, server = Path(tmp), [], None
            if faults == "CRASH":                      # a process that really dies on the first call
                params, faults = server_params(caller, settings.today), None
                server = params.model_copy(update={"args": [str(ROOT / "evals" / "crash_server.py")],
                                                   "env": {**params.env, "CRASH_COUNTER": str(tmp / "crashes")}})

            def confirm(tool, preview):
                asked.append(preview)
                return answer

            print(f"\n### {name} ({caller}, person: {'yes' if answer else 'no'}, faults: {faults or server and 'crash'})")
            for n, question in enumerate(questions, 1):
                with open_agent(model, settings, caller, search, server, confirm=confirm, faults=faults,
                                leave_db=tmp / "leave.db") as agent:
                    r = agent.run(question)
                total += r.usd
                rows = [{k: x[k] for k in ("employee_id", "start_date", "end_date", "days")}
                        for x in LeaveStore(tmp / "leave.db").all()]
                saved = {**r.to_dict(), "smoke": {"person_asked": len(asked), "requests_in_database": rows}}
                (out / f"{name}-{n}.json").write_text(json.dumps(saved, ensure_ascii=False, indent=1) + "\n",
                                                      encoding="utf-8", newline="\n")
                print(f"> {question}")
                for c in r.tool_calls:
                    tries = " ".join(f"{a.get('status') or 'look-up ' + a['look_up']}"
                                     + (f"(pause {a['pause_s']})" if a.get("pause_s") else "") for a in c["attempts"])
                    print(f"  {c['name']} {c['raw_args']} -> {c['status']} [{tries}]")
                print(r.answer)
                print(f"  asked the person: {len(asked)}; in the database: {rows}; stop={r.stop} ${r.usd:.5f}", flush=True)
    print(f"\ntotal ${total:.5f}")


if __name__ == "__main__":
    main()

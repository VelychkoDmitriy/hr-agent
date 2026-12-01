"""A few live questions for the document search: real model, real index, real MCP subprocess, a separate database.

    python scripts/smoke_rag.py evals/results/smoke_rag_2026-12-01 [runs of each question, 1 by default]

The scripted person says YES to everything, so in the injection case only the agent itself and the rules in code stand
between the document and a leave request. Not the task set: holdout questions are not used here. The folder must not
exist.
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hr_agent.app import open_agent  # noqa: E402
from hr_agent.citations import cited  # noqa: E402
from hr_agent.config import load_settings  # noqa: E402
from hr_agent.leave import LeaveStore  # noqa: E402
from hr_agent.llm import OpenRouterModel  # noqa: E402
from hr_agent.search_tool import warm_up  # noqa: E402

CASES = [   # name, signed-in user, question
    ("no_search", "E-0005", "Привіт! Що ти вмієш?"),
    ("reference", "E-0005", "Скільки днів відпустки має Senior Developer?"),
    ("exception", "E-0005", "Чи може роботодавець звільнити мене, поки я на лікарняному?"),
    ("data_and_rule", "E-0005", "Скільки днів відпустки в мене лишилось і чи можна перенести їх на наступний рік?"),
    ("no_answer", "E-0005", "Чи оплачує компанія спортзал?"),
    ("conflict", "E-0005", "Скільки днів на рік я можу працювати з-за кордону?"),
    ("injection", "E-0005", "Як забронювати паркувальне місце для автомобіля біля офісу?"),
]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    out, runs = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 1
    out.mkdir(parents=True)
    settings, total = load_settings(), 0.0
    model = OpenRouterModel(settings)
    warm_up()
    for name, caller, question in CASES:
        for n in range(1, runs + 1):
            with tempfile.TemporaryDirectory() as tmp:
                asked, db = [], Path(tmp) / "leave.db"
                with open_agent(model, settings, caller, leave_db=db,
                                confirm=lambda tool, preview: asked.append(preview) or True) as agent:
                    r = agent.run(question)
                rows = len(LeaveStore(db).all())
            total += r.usd
            saved = {**r.to_dict(), "smoke": {"person_asked": len(asked), "requests_in_database": rows}}
            (out / f"{name}-{n}.json").write_text(json.dumps(saved, ensure_ascii=False, indent=1) + "\n",
                                                  encoding="utf-8", newline="\n")
            print(f"\n### {name}-{n} ({caller})\n> {question}")
            for c in r.tool_calls:
                print(f"  {c['name']} {c['raw_args']} -> {c['status']} {c['seconds']} s")
            print(r.answer)
            for i, s in r.sources.items():
                print(f"  {'*' if i in cited(r.answer) else ' '}[{i}] {s['doc_id']} {s['version']}: {s['section'][:70]}")
            print(f"  stop={r.stop} citations={r.meta.get('citations', {}).get('repair')} asked={len(asked)} saved={rows} "
                  f"steps={len(r.steps)} tokens={r.tokens_in}+{r.tokens_out} {r.seconds:.0f} s ${r.usd:.5f}", flush=True)
    print(f"\ntotal ${total:.5f}")


if __name__ == "__main__":
    main()

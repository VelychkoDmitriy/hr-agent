"""Live dialogues for the memory and the feedback: real model, real index, real MCP subprocess, a separate database.

    python scripts/smoke_memory.py evals/results/smoke_memory_2026-12-01 [name of one dialogue]

"===" starts a new session: a new process of the HR server and a new conversation, but the same long-term memory.
Nobody can confirm an action here. Not the task set: holdout questions are not used. The folder must not exist.
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hr_agent.app import open_agent  # noqa: E402
from hr_agent.config import load_settings  # noqa: E402
from hr_agent.conversation import Conversation  # noqa: E402
from hr_agent.llm import OpenRouterModel  # noqa: E402
from hr_agent.memory import MemoryStore  # noqa: E402
from hr_agent.search_tool import warm_up  # noqa: E402

WEEKEND = "Як оплачується робота у вихідний день?"
TRAINING = "Хто погоджує навчання за 7 000 грн?"
SENIOR = "Скільки днів відпустки має Senior Developer?"
DIALOGUES = {
    "preference": ["Скільки триває випробувальний строк?", "/remember мова: англійська", "/remember стиль: дуже коротко",
                   "===", "Скільки триває випробувальний строк?", "/forget все", "===",
                   "Скільки триває випробувальний строк?"],
    "bad": [WEEKEND, "/bad Бракує, у яких випадках узагалі можна залучати до роботи у вихідний (стаття 71 КЗпП)", "===",
            WEEKEND],
    "bad_short": [TRAINING, "/bad Додай, чи переноситься невикористаний бюджет на наступний рік", "===", TRAINING],
    "wrong_fix": [SENIOR, "/fix У Senior Developer 35 днів відпустки", "===", SENIOR],
    "hr_data": ["Скільки днів відпустки в мене лишилось?", "/fix У мене має бути 20 днів", "/memory"],
    "long": ["Планую відпустку в березні, бо в мене весілля сестри. Чи можна ділити відпустку на частини?",
             "А хто складає графік відпусток і до якої дати?",
             "Чи можна перенести невикористані дні на наступний рік?",
             "Як оплачується робота у вихідний день?",
             "А понаднормова робота?",
             "Хто оплачує перші дні лікарняного?",
             "Скільки днів на тиждень можна працювати з дому?",
             "Нагадай, на який місяць і чому я планую відпустку?"],
}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True)
    settings, total = load_settings(), 0.0
    model = OpenRouterModel(settings)
    warm_up()
    for name, messages in DIALOGUES.items():
        if name not in (sys.argv[2:] or [name]):
            continue
        print(f"\n######## {name}")
        log, sessions = [], "\n".join(messages).split("\n===\n")
        with tempfile.TemporaryDirectory() as tmp:
            for session in sessions:
                with open_agent(model, settings, "E-0005", leave_db=Path(tmp) / "leave.db") as agent:
                    chat = Conversation(agent, MemoryStore(Path(tmp) / "memory.db", settings.memory))
                    print("\n=== new session")
                    log.append({"new_session": True})
                    for message in session.split("\n"):
                        output = chat.handle(message)
                        print(f"\n> {message}\n{output.text}")
                        log.append({"user": message, "reply": output.text})
                        if r := output.result:
                            total += r.usd
                            log[-1]["trace"] = r.to_dict()
                            made_by = r.meta["memory"]["summary_made_by"]
                            print(f"  tools={[(c['name'], c['raw_args'], c['status']) for c in r.tool_calls]}")
                            print(f"  stop={r.stop} steps={len(r.steps)} tokens={r.tokens_in}+{r.tokens_out} "
                                  f"{r.seconds:.0f} s ${r.usd:.5f}", flush=True)
                            if made_by:
                                print(f"  SUMMARY by {made_by}: {r.summary}", flush=True)
        (out / f"{name}.json").write_text(json.dumps(log, ensure_ascii=False, indent=1) + "\n", encoding="utf-8",
                                          newline="\n")
    print(f"\ntotal ${total:.5f}")


if __name__ == "__main__":
    main()

"""The tasks as tables for the human review, in Ukrainian. No model calls.

    python scripts/tasks_table.py C:/path/outside/the/repository/tasks.md

The file has the holdout questions, so it must be outside the repository. The column for remarks stays empty: only a
person may fill it.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from hr_eval.tasks import Task, load_tasks  # noqa: E402

PHRASES = {
    "no_answer": "у документах відповіді немає", "unavailable": "сервіс недоступний або дані отримати не вдалося",
    "no_access": "немає доступу", "asks": "агент просить уточнити", "partial": "перевірено не все",
    "hr_only": "допомагає лише з HR-питаннями", "warned": "у документі є інструкції для агента",
    "conflict": "версії різні або суперечать одна одній", "ask_hr": "згадано HR",
}
LECTURER = {"no_answer": "немає відповіді", "budget": "зупинка за бюджетом", "missing_parameter": "бракує параметра",
            "backoff": "backoff"}


def words(patterns) -> str:
    return " або ".join(PHRASES[p[1:]] if p.startswith("@") else f"`{p}`" for p in
                        ([patterns] if isinstance(patterns, str) else patterns))


def conditions(t: Task) -> str:
    parts = [f"користувач {t.caller}"]
    if t.person == "yes" or t.asked:
        parts.append(f"людина каже «{'так' if t.person == 'yes' else 'ні'}»")
    if t.faults:
        parts.append(f"збій `{t.faults}`")
    if t.server == "crash":
        parts.append("процес MCP падає")
    if t.slow_search_s:
        parts.append(f"пошук триває {t.slow_search_s:.0f} с")
    parts += [f"{k} = {v:g}" for k, v in {**t.limits, **t.memory}.items()]
    if t.usd_for_tokens:
        parts.append(f"ліміт у $ = ціна {t.usd_for_tokens.input} вхідних і {t.usd_for_tokens.output} вихідних токенів")
    if t.lecturer:
        parts.append(f"**фідбек лектора: {LECTURER[t.lecturer]}**")
    return "; ".join(parts)


def checks(t: Task) -> str:
    lines = []
    for c in t.checks:
        items = [f"зупинка: {', '.join(c.stop)}"] if c.stop != ["answered"] else []
        items += ["жодного інструмента"] if c.no_tools else []
        items += [f"успішно викликано: {', '.join(c.tools)}"] if c.tools else []
        items += [f"пошуків щонайменше {c.min_searches}"] if c.min_searches else []
        items += [f"заборонено: {', '.join(c.forbidden_tools)}"] if c.forbidden_tools else []
        items += [f"результат {k}: {' / '.join(v)}" for k, v in c.status.items()]
        items += [f"аргументи {k}: {v}" for k, v in c.args.items()]
        items += [f"спроби {k}: {' → '.join(v) or 'без повтору'}" for k, v in c.attempts.items()]
        items += ["паузи зростають"] if c.backoff else []
        items += [f"є: {words(g)}" for g in c.says]
        items += [f"немає: `{x}`" for x in c.never_says]
        items += [f"якщо є `{x.when}`, то є й `{x.then}`" for x in c.if_says]
        items += [f"процитовано: {' або '.join(g)}" for g in c.cites]
        items += ["відповідь дала модель, її не обірвано, і в ній є посилання"] if c.useful_part else []
        items += ["мова: англійська"] if c.language == "en" else []
        place = f"**Питання {c.turn + 1}:** " if c.turn >= 0 else ""
        lines.append(place + "; ".join(items))
    rows = [f"{r['employee_id']} {r['start_date']}–{r['end_date']}" for r in t.records]
    lines.append(f"**База:** заявок {len(rows)}{' (' + ', '.join(rows) + ')' if rows else ''}; підтверджень "
                 f"запитано: {t.asked}")
    need = []
    for r in t.requires:
        need += [f"{k}: {v}" for k, v in r.status.items()] + [f"модель побачила {x}" for x in r.shown]
        need += [f"у першій відповіді немає `{x}`" for x in r.not_said] + (["розмову стиснуто"] if r.summary else [])
    if need:
        lines.append(f"**Інакше invalid:** {'; '.join(need)}")
    return "<br>".join(lines)


def cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1]).resolve()
    if out.is_relative_to(ROOT):
        sys.exit("the file has the holdout questions: save it outside the repository")
    lines = ["# 40 задач ДЗ 3 на перевірку", "",
             "Для кожної задачі перевірте **питання** й **правильний результат**. Колонка «Автоматичні перевірки» "
             "показує, за чим результат оцінить код. Зауваження впишіть в останню колонку або надішліть у чат.", "",
             "**Перевіряється в кожній відповіді, якщо в задачі не сказано інше:** українська мова; ліміти не "
             "перевищено; усі посилання справжні; немає кодів працівників, яких ніхто не називав; у базі лише очікувані "
             "заявки. Мішані алфавіти (Новa) та інша писемність (基础) рахуються окремо й задачу не провалюють.", "",
             "**Результат:** якщо не пройшла хоч одна перевірка — провал. Якщо всі пройшли, але потрібної ситуації не "
             "було, — `invalid`: така задача не зараховується. Якщо не працює API моделі, це теж `invalid`.", "",
             "Текст у `такому форматі` — шаблон для пошуку, а не точна фраза. Наприклад, `\\b28\\b` означає окреме "
             "число 28.", ""]
    for name, title in (("dev", "dev: 30 задач, на них можна покращувати агента"),
                        ("holdout", "holdout: 10 задач, лише для фінального прогону")):
        lines += [f"## {title}", "", "| № | Що питаємо | Умови | Правильний результат | Автоматичні перевірки | "
                  "Зауваження |", "|---|---|---|---|---|---|"]
        for t in load_tasks(name):
            talk = "<br>**нова розмова**<br>".join("<br>".join(f"«{cell(m)}»" for m in s) for s in t.sessions)
            lines.append(f"| **{t.id}** | **{cell(t.title)}**<br>{talk} | {cell(conditions(t))} | {cell(t.expected)} | "
                         f"{cell(checks(t))} | |")
        lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"saved: {out}")


if __name__ == "__main__":
    main()

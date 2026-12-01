"""Where the value of a tool argument may come from. One rule for every tool, checked in code before the call.

Every parameter names its source in `Tool.sources`. A parameter without one stops the start, so a new tool cannot
forget it. The rules only check an argument. They never write the answer and know nothing about particular questions.

    free       the model's own choice: a search query, for example
    employee   the signed-in user's code, a code the user wrote, or one the HR system returned in this request
    month      a month the user wrote or described ("серпень", "this month", "влітку")
    date       a date the user wrote ("21 грудня", "21.12.2026", "завтра")
    end_date   the same, or the last day of the period the user gave ("з 21 грудня на 7 днів")

Only the person's own messages count: not documents, not tool results, not the assistant's earlier answers. The check
shows where a value came from, not that the model understood the question ("do not show E-0010" passes). That is why
the server still checks access, and a person confirms every action.
"""
import re
from collections.abc import Callable
from datetime import date, timedelta

# a code as people write it: any case, a Cyrillic "Е" (the other keyboard layout), any kind of hyphen
WRITTEN_CODE = re.compile(r"(?<!\w)[EeЕе][-‐‑–](\d{4})(?!\w)")

_UK = "ень|ня|ню|нем|ні"
MONTH_WORDS = [
    rf"січ(?:{_UK})|january|jan", r"лют(?:ий|ого|ому|им)|february|feb", rf"берез(?:{_UK})|march|mar",
    rf"квіт(?:{_UK})|april|apr", rf"трав(?:{_UK})|may", rf"черв(?:{_UK})|june|jun", rf"лип(?:{_UK})|july|jul",
    rf"серп(?:{_UK})|august|aug", rf"верес(?:{_UK})|september|sept|sep", rf"жовт(?:{_UK})|october|oct",
    r"листопад(?:а|у|ом|і)?|november|nov", rf"груд(?:{_UK})|december|dec",
]
_MONTH = "|".join(MONTH_WORDS)
_YEAR = r"(?:,?\s+(20\d\d))?(?!\d)"
_DAY = r"(?<![\d.])(\d{1,2})"
_ORDINAL = r"(?:-?(?:го|е|є|th|st|nd|rd))?"
SEASONS = [(r"взимку|зим(?:а|и|у|ою|ові|ових)|winter", (12, 1, 2)), (r"навесні|весн(?:а|и|у|ою|яні)|spring", (3, 4, 5)),
           (r"влітку|літ(?:о|а|ом|ні)|summer", (6, 7, 8)), (r"восени|ос(?:інь|ені|інню|інні)|autumn", (9, 10, 11))]
NUMBER_WORDS = {"один": 1, "одну": 1, "one": 1, "два": 2, "дві": 2, "two": 2, "три": 3, "three": 3, "чотири": 4,
                "four": 4}


def _normal(text: str) -> str:
    return re.sub(r"[‐‑–—]", "-", text.lower()).replace("\xa0", " ").replace("’", "'")


def _month_number(word: str) -> int:
    return next(n for n, pattern in enumerate(MONTH_WORDS, 1) if re.fullmatch(pattern, word))


def written_dates(text: str, today: date) -> set[date]:
    """Every full date in the text. A date without a year means the next such date, today included: the person sees
    the year again when confirming the action."""
    text, found = _normal(text), set()

    def add(day, month, year=None) -> None:
        for y in [int(year)] if year else [today.year, today.year + 1]:
            try:
                value = date(y, int(month), int(day))
            except ValueError:               # 31 June; 29 February may exist next year
                continue
            if year or value >= today:
                found.add(value)
                return

    for y, m, d in re.findall(r"(?<!\d)(20\d\d)-(\d\d)-(\d\d)(?!\d)", text):
        add(d, m, y)
    for d, m, y in re.findall(r"(?<!\d)(\d{1,2})[./](\d{1,2})[./](20\d\d)(?!\d)", text):
        add(d, m, y)
    for d, m in re.findall(r"(?<![\d.])(\d{1,2})\.(0[1-9]|1[0-2])(?!\d)(?!\.\d)", text):
        add(d, m)
    for first, last, word, y in re.findall(                                    # 21-27 грудня 2026, з 21 по 27 грудня
            rf"{_DAY}{_ORDINAL}\s*(?:-|по|до|to|until)\s*(\d{{1,2}}){_ORDINAL}\s+(?:of\s+)?({_MONTH})\b{_YEAR}", text):
        for d in (first, last):
            add(d, _month_number(word), y)
    for d, word, y in re.findall(rf"{_DAY}{_ORDINAL}\s+(?:of\s+)?({_MONTH})\b{_YEAR}", text):
        add(d, _month_number(word), y)
    for word, first, last, y in re.findall(                                    # December 21-27, 2026
            rf"\b({_MONTH})\s+(\d{{1,2}}){_ORDINAL}(?:\s*(?:-|to)\s*(\d{{1,2}}){_ORDINAL})?(?!\d){_YEAR}", text):
        for d in filter(None, (first, last)):
            add(d, _month_number(word), y)
    for pattern, days in ((r"сьогодні|today", 0), (r"завтра|tomorrow", 1), (r"післязавтра", 2)):
        if re.search(rf"\b(?:{pattern})\b", text):
            found.add(today + timedelta(days=days))
    return found


def written_durations(text: str) -> set[int]:
    """Lengths of a period in calendar days: "на 7 днів", "two weeks". Working days are not calendar days, so they do
    not count: the user is asked for the last date."""
    text, found = _normal(text), set()
    number = rf"(\d{{1,2}}|{'|'.join(NUMBER_WORDS)})"
    for n in re.findall(rf"\b{number}[\s-]+(?:(?:календарн\w+|calendar)\s+)?(?:день|дні|днів|дня|days?)\b", text):
        found.add(NUMBER_WORDS.get(n) or int(n))
    for n in re.findall(rf"\b{number}[\s-]+(?:тиж\w+|weeks?)\b", text):
        found.add(7 * (NUMBER_WORDS.get(n) or int(n)))
    if re.search(r"\b(?:на тиждень|for a week)\b", text):
        found.add(7)
    return found


def written_months(text: str, today: date) -> set[str]:
    """Every month the text names or describes, as YYYY-MM. A month without a year may be in the previous, this or the
    next year: the user did not say, and reading the schedule of one's own department changes nothing."""
    normal = _normal(text)
    found = {(d.year, d.month) for d in written_dates(text, today)}
    found |= {(int(y), int(m)) for y, m in re.findall(r"(?<!\d)(20\d\d)-(0[1-9]|1[0-2])(?![\d-])", normal)}
    found |= {(int(y), int(m)) for m, y in re.findall(r"(?<![\d./])(0?[1-9]|1[0-2])[./](20\d\d)(?!\d)", normal)}

    near = (today.year - 1, today.year, today.year + 1)
    for word, y in re.findall(rf"\b({_MONTH})\b{_YEAR}", normal):
        found |= {(year, _month_number(word)) for year in ([int(y)] if y else near)}
    rest = re.sub(rf"\b({_MONTH})\b{_YEAR}", " ", normal)              # "серпень 2026 року" is not the whole year
    for pattern, months in SEASONS:
        for y in re.findall(rf"\b(?:{pattern})\b{_YEAR}", rest):
            found |= {(year, m) for year in ([int(y)] if y else near) for m in months}
        rest = re.sub(rf"\b(?:{pattern})\b{_YEAR}", " ", rest)
    for y in re.findall(r"(?<!\d)(20\d\d)\s*(?:рік|року|році|р\.)|(?:year|in)\s+(20\d\d)(?![\d-])", rest):
        found |= {(int(y[0] or y[1]), m) for m in range(1, 13)}
    if re.search(r"\b(?:цього року|цей рік|увесь рік|весь рік|this year|whole year)\b", rest):
        found |= {(today.year, m) for m in range(1, 13)}

    for pattern, shift in ((r"зараз|нині|сьогодні|цього місяця|цьому місяці|цей місяць|поточн\w+ місяц\w+|now|today|"
                            r"currently|this month", 0),
                           (r"наступн\w+ місяц\w+|next month", 1), (r"минул\w+ місяц\w+|last month", -1)):
        if re.search(rf"\b(?:{pattern})\b", normal):
            index = today.year * 12 + today.month - 1 + shift
            found.add((index // 12, index % 12 + 1))
    return {f"{y}-{m:02d}" for y, m in found}


# ---------------------------------------------------------------- the rules: (value, all arguments, context) -> bool

def _free(value, args, ctx) -> bool:
    return True


def _employee(value, args, ctx) -> bool:
    return value in {ctx.caller_id, *ctx.seen_ids, *(f"E-{d}" for d in WRITTEN_CODE.findall(ctx.user_text))}


def _month(value, args, ctx) -> bool:
    return value in written_months(ctx.user_text, ctx.today)


def _date(value, args, ctx) -> bool:
    return _as_date(value) in written_dates(ctx.user_text, ctx.today)


def _end_date(value, args, ctx) -> bool:
    end, start = _as_date(value), _as_date(args.get("start_date"))
    if end is None:
        return False
    dates = written_dates(ctx.user_text, ctx.today)
    if start in dates and (end - start).days + 1 in written_durations(ctx.user_text):
        return True
    return end in dates and end != start         # one written date is not a whole period: the last day is missing


def _as_date(value) -> date | None:
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError):
        return None


RULES: dict[str, Callable[..., bool]] = {
    "free": _free, "employee": _employee, "month": _month, "date": _date, "end_date": _end_date,
}
ASK = {   # what the model should ask for. A refused value is never repeated here: it would become a hint
    "employee": "the exact employee code (E- and four digits)",
    "month": "the month",
    "date": "the exact first day of the period",
    "end_date": "the exact last day, or the length in calendar days",
}


def unconfirmed(sources: dict[str, str], args: dict, ctx) -> dict[str, str]:
    """The arguments whose source could not be confirmed -> what to ask the user for."""
    return {name: ASK[sources[name]] for name, value in args.items()
            if value is not None and not RULES[sources[name]](value, args, ctx)}


def undeclared(sources: dict[str, str], input_schema: dict) -> list[str]:
    """Parameters without a known source, and declared sources of parameters that do not exist."""
    parameters = set(input_schema.get("properties", {}))
    return sorted([p for p in parameters if sources.get(p) not in RULES] + [p for p in sources if p not in parameters])

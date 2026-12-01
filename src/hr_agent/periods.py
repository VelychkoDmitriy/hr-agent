"""Dates, lengths, months and employee codes as people write them, in Ukrainian and English.

For an action the words must belong together (provenance.py uses `periods` and `action_codes`):
- a period is one phrase: two dates joined by "по", "до" or "-", or one first day with a length ("з 14 грудня на 7
  днів"). "Мені лишилось 10 днів" is not a length of a leave, and "не з 14 по 20" is not a period;
- earlier messages count only as a request that the newest messages complete with short answers ("на 7 днів",
  "E-0012"). An answer without a new value ("так", "ці дати не підходять") brings nothing back.

When the words are ambiguous, the result is empty and the agent asks.
"""
import re
from dataclasses import dataclass, replace
from datetime import date, timedelta

# a code as people write it: any case, a Cyrillic "Е" (the other keyboard layout), any kind of hyphen
WRITTEN_CODE = re.compile(r"(?<!\w)[EeЕе][-‐‑–](\d{4})(?!\w)")
LIKE_A_CODE = re.compile(r"(?<!\w)[EeЕе][\W_]{0,2}\d+(?!\w)")

_UK = "ень|ня|ню|нем|ні"
MONTH_WORDS = [
    rf"січ(?:{_UK})|january|jan", r"лют(?:ий|ого|ому|им)|february|feb", rf"берез(?:{_UK})|march|mar",
    rf"квіт(?:{_UK})|april|apr", rf"трав(?:{_UK})|may", rf"черв(?:{_UK})|june|jun", rf"лип(?:{_UK})|july|jul",
    rf"серп(?:{_UK})|august|aug", rf"верес(?:{_UK})|september|sept|sep", rf"жовт(?:{_UK})|october|oct",
    r"листопад(?:а|у|ом|і)?|november|nov", rf"груд(?:{_UK})|december|dec",
]
_MONTH = "|".join(MONTH_WORDS)
_YEAR = r"(?:,?\s+(20\d\d))?(?!\d)"
_ORDINAL = r"(?:-?(?:ого|го|те|е|є|th|st|nd|rd))?"
_JOIN = r"(?:-|по|до|to|until|till|through)"
SEASONS = [(r"взимку|зим(?:а|и|у|ою|ові|ових)|winter", (12, 1, 2)), (r"навесні|весн(?:а|и|у|ою|яні)|spring", (3, 4, 5)),
           (r"влітку|літ(?:о|а|ом|ні)|summer", (6, 7, 8)), (r"восени|ос(?:інь|ені|інню|інні)|autumn", (9, 10, 11))]
NUMBER_WORDS = {word: n for n, words in enumerate((
    "один одну one", "два дві two", "три three", "чотири four", "п'ять five", "шість six", "сім seven", "вісім eight",
    "дев'ять nine", "десять ten", "одинадцять eleven", "дванадцять twelve", "тринадцять thirteen",
    "чотирнадцять fourteen"), 1) for word in words.split()}

_NUMBER = rf"(\d{{1,2}}|{'|'.join(NUMBER_WORDS)})"
_DAYS = r"(?:(?:календарн\w+|calendar)\s+)?(день|дні|днів|дня|days?|тиж\w+|weeks?)\b"     # working days do not count
_LENGTH = re.compile(rf"(?<!\w){_NUMBER}[\s-]+{_DAYS}")
REQUEST = re.compile(r"заявк|заяву|подай|подати|оформ|хочу|хотіл|хотів|потрібн|візьм|"
                     r"\b(?:submit|request|book|want|need|would like)\b")
LEAVE = re.compile(r"відпустк|\b(?:leave|vacation)\b")
ANSWER_WORDS = 8


def normal(text: str) -> str:
    text = re.sub(r"[‐‑–—]", "-", text.lower()).replace("\xa0", " ").replace("’", "'").replace("ʼ", "'")
    return re.sub(r"(?<=\d)\s*р\.", " року", text)              # its full stop does not end the sentence


# ---------------------------------------------------------------- single dates

@dataclass(frozen=True)
class Mention:
    """A date in a text. The year may be missing."""
    start: int
    end: int
    day: int
    month: int
    year: int | None

    def value(self, today: date) -> date | None:
        """Without a year, the next such date, today included: the person sees the year again when confirming."""
        for year in [self.year] if self.year else [today.year, today.year + 1]:
            try:
                found = date(year, self.month, self.day)
            except ValueError:               # 31 June; 29 February may exist next year
                continue
            if self.year or found >= today:
                return found
        return None


def _month_number(word: str) -> int:
    return next(n for n, pattern in enumerate(MONTH_WORDS, 1) if re.fullmatch(pattern, word))


def _year(text: str | None) -> int | None:
    return int(text) + (2000 if len(text) == 2 else 0) if text else None


def _mentions(text: str, today: date) -> list[Mention]:
    """Every date in a normalized text, in order. A bare day of a range ("14-20 грудня", "з 14 грудня до 20-го") takes
    its month and year from the other end."""
    found: list[Mention] = []

    def add(start: int, end: int, day, month, year=None) -> None:
        day, month = int(day), int(month)
        if 1 <= day <= 31 and 1 <= month <= 12 and not any(start < m.end and m.start < end for m in found):
            found.append(Mention(start, end, day, month, year))

    for m in re.finditer(r"(?<!\d)(20\d\d)-(\d\d)-(\d\d)(?!\d)", text):
        add(m.start(), m.end(), m[3], m[2], int(m[1]))
    for m in re.finditer(r"(?<![\d.,/])(\d{1,2})([./])(\d{1,2})\2(20\d\d|\d\d)(?!\d)", text):
        add(m.start(), m.end(), m[1], m[3], _year(m[4]))
    for m in re.finditer(rf"(?<![\d.])(\d{{1,2}}){_ORDINAL}\s+(?:of\s+)?({_MONTH})\b{_YEAR}", text):
        add(m.start(), m.end(), m[1], _month_number(m[2]), _year(m[3]))
    for m in re.finditer(rf"\b({_MONTH})\s+(\d{{1,2}}){_ORDINAL}(?!\d){_YEAR}", text):
        add(m.start(), m.end(), m[2], _month_number(m[1]), _year(m[3]))
    for m in re.finditer(r"(?<![\d.,/])(\d{1,2})([./])(0[1-9]|1[0-2])(?!\d)(?!\2\d)", text):
        add(m.start(), m.end(), m[1], m[3])
    for m in re.finditer(r"\b(?:(сьогодні|today)|(завтра|tomorrow)|(післязавтра))\b", text):
        day = today + timedelta(days=next(n for n in range(3) if m[n + 1]))
        add(m.start(), m.end(), day.day, day.month, day.year)

    for full in list(found):
        if m := re.search(rf"(?<![\d.,/])((\d{{1,2}}){_ORDINAL})\s*{_JOIN}\s*$", text[:full.start]):
            add(m.start(), m.end(1), m[2], full.month, full.year)
        after = re.match(rf"\s*{_JOIN}\s*(\d{{1,2}}){_ORDINAL}(?![\w./:])(?!\s*(?:{_MONTH}|д[не]|day|week|тиж|годин|hour|"
                         rf"o'clock|am\b|pm\b)){_YEAR}", text[full.end:])
        if after:
            year = full.year or _year(after[2])
            add(full.end + after.start(1), full.end + after.end(), after[1], full.month, year)
            found[found.index(full)] = replace(full, year=year)
    return sorted(found, key=lambda x: x.start)


def written_dates(text: str, today: date) -> set[date]:
    """Every date in the text."""
    return {value for m in _mentions(normal(text), today) if (value := m.value(today))}


# ---------------------------------------------------------------- months, for reading a schedule

def written_months(text: str, today: date) -> set[str]:
    """Every month the text names or describes, as YYYY-MM. A month without a year may be in the previous, this or the
    next year: the user did not say, and reading the schedule of one's own department changes nothing."""
    text = normal(text)
    found = {(d.year, d.month) for d in written_dates(text, today)}
    found |= {(int(y), int(m)) for y, m in re.findall(r"(?<!\d)(20\d\d)-(0[1-9]|1[0-2])(?![\d-])", text)}
    found |= {(int(y), int(m)) for m, y in re.findall(r"(?<![\d./])(0?[1-9]|1[0-2])[./](20\d\d)(?!\d)", text)}

    near = (today.year - 1, today.year, today.year + 1)
    for word, y in re.findall(rf"\b({_MONTH})\b{_YEAR}", text):
        found |= {(year, _month_number(word)) for year in ([int(y)] if y else near)}
    rest = re.sub(rf"\b({_MONTH})\b{_YEAR}", " ", text)                # "серпень 2026 року" is not the whole year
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
        if re.search(rf"\b(?:{pattern})\b", text):
            index = today.year * 12 + today.month - 1 + shift
            found.add((index // 12, index % 12 + 1))
    return {f"{y}-{m:02d}" for y, m in found}


# ---------------------------------------------------------------- one sentence of a request

@dataclass
class Parts:
    """What one sentence says about a period: whole periods, or separate parts of one."""
    whole: set[tuple[date, date]]
    starts: set[date]
    ends: set[date]
    lengths: set[int]

    def any(self) -> bool:
        return bool(self.whole or self.starts or self.ends or self.lengths)


def _lengths(text: str, starts: list[Mention]) -> list[tuple[int, int, int]]:
    """(start, end, days) of every length that is said as a length of a period: "на 7 днів", "a 7-day leave", one right
    next to the first day ("з 14 грудня, 7 днів"), or a text that says nothing else."""
    found = []
    for m in _LENGTH.finditer(text):
        days = (int(m[1]) if m[1].isdigit() else NUMBER_WORDS[m[1]]) * (7 if m[2].startswith(("тиж", "week")) else 1)
        before, after = text[:m.start()], text[m.end():]
        if (re.search(r"(?<!\w)(?:на|for|тривалістю)\s+(?:(?:лише|тільки|just|only)\s+)?$", before)
                or re.match(r"\s+(?:leave|vacation)\b", after) or not re.search(r"\w", before + after)
                or any(re.fullmatch(r"[\s,(]*", text[s.end:m.start()]) for s in starts if s.end <= m.start())
                or any(re.fullmatch(r"\s+(?:(?:з|із|from|starting)\s+)?", text[m.end():s.start]) for s in starts
                       if s.start >= m.end())):
            found.append((m.start(), m.end(), days))
    for m in re.finditer(r"(?<!\w)(?:на тиждень|for a week)\b", text):
        if not re.search(r"(?<!\w)(?:день|дні|днів|дня|раз\w*|days?|times?)\s+$", text[:m.start()]):       # "2 дні на тиждень"
            found.append((m.start(), m.end(), 7))
    return found


def _parts(text: str, today: date) -> Parts:
    mentions, parts, used = _mentions(text, today), Parts(set(), set(), set(), set()), set()
    for a, b in zip(mentions, mentions[1:]):
        joined = re.fullmatch(rf"\s*(?:року)?[\s,]*(?:а\s+)?(?:{_JOIN}|(?:останн\w+(?: день)?|last day)[\s:-]*)\s*",
                              text[a.end:b.start])
        if not joined or a in used:
            continue
        used |= {a, b}
        if _negated(text, a.start, b.end):
            continue
        if b.year and not a.year:
            a = replace(a, year=b.year - (a.month > b.month))
        first = a.value(today)
        if first and not b.year:
            b = replace(b, year=first.year + (b.month < a.month))
        if first and (last := b.value(today)):
            parts.whole.add((first, last))

    single = [m for m in mentions if m not in used and m.value(today) and not _negated(text, m.start, m.end)]
    ends = [m for m in single if re.search(rf"(?<!\w){_JOIN}\s+$", text[:m.start])]
    starts = [m for m in single if m not in ends and not re.search(r"(?<!\w)(?:після|after|before)\s+$", text[:m.start])]
    lengths = _lengths(text, starts)
    if not parts.whole and len(single) == 1 and starts:
        first = starts[0]
        if re.search(r"(?<!\w)(?:лише|тільки|only)\s+(?:(?:на|on)\s+)?$", text[:first.start]):
            lengths.append((first.start, first.start, 1))
        if len({days for *_, days in lengths}) == 1:
            left, right, days = lengths[0]
            between = text[first.end:left] if first.end <= left else text[right:first.start]
            if not re.search(r"[,:;-]", between) or not re.search(r"\w", between):           # the same part of a sentence
                value = first.value(today)
                parts.whole.add((value, value + timedelta(days=days - 1)))
    if not parts.whole:
        parts.starts, parts.ends = {m.value(today) for m in starts}, {m.value(today) for m in ends}
        parts.lengths = {days for *_, days in lengths}
    return parts


def _negated(text: str, start: int, end: int) -> bool:
    return bool(re.search(r"(?<!\w)(?:не|крім|окрім|not|except)\s+(?:(?:з|із|на|from|for|on)\s+)?$", text[:start])
                or re.match(r"[\s,]*(?:(?:мені|нам|вже|is|are|do|does)\s+)?(?:не|not|скасу\w*|cancel\w*)(?!\w)", text[end:]))


# ---------------------------------------------------------------- the messages of one request

def _sentences(message: str) -> list[str]:
    return [s for s in re.split(r"[!?;\n]+|\.(?=\s+[^\W\d_]|\s*$)", normal(message)) if s.strip()]


def _is_answer(message: str, today: date) -> bool:
    """A short message that gives a new value and asks for nothing itself."""
    return (len(message.split()) <= ANSWER_WORDS and "?" not in message and not REQUEST.search(normal(message))
            and bool(LIKE_A_CODE.search(message) or any(_parts(s, today).any() for s in _sentences(message))))


def _scope(messages: tuple[str, ...], today: date) -> tuple[str, ...]:
    """The newest message, or a request and the short answers that complete it."""
    first = len(messages) - 1
    while first > 0 and _is_answer(messages[first], today):
        first -= 1
    if REQUEST.search(normal(messages[first])):
        return messages[first:]
    return messages[-1:]


def _request_parts(messages: tuple[str, ...], today: date) -> list[Parts]:
    """The parts of each message, the newest first. In a request with answers, only its sentences about the request."""
    if not messages:
        return []
    scope, result = _scope(messages, today), []
    for n, message in enumerate(scope):
        total = Parts(set(), set(), set(), set())
        for sentence in _sentences(message):
            if len(scope) > 1 and n == 0 and not (REQUEST.search(sentence) or LEAVE.search(sentence)):
                continue
            p = _parts(sentence, today)
            total = Parts(total.whole | p.whole, total.starts | p.starts, total.ends | p.ends, total.lengths | p.lengths)
        result.insert(0, total)
    return result


def periods(messages: tuple[str, ...], today: date) -> set[tuple[date, date]]:
    """The whole periods the user asked for."""
    newer: list[Parts] = []
    for parts in _request_parts(messages, today):
        if parts.whole:
            return parts.whole if not any(p.any() for p in newer) else set()       # a newer part changes the old period
        newer.append(parts)
    starts = [(n, x) for n, p in enumerate(newer) for x in p.starts]
    others = [(n, x) for n, p in enumerate(newer) for x in (*p.ends, *p.lengths)]
    if len(starts) == len(others) == 1 and starts[0][0] != others[0][0]:           # one part from each message
        first, other = starts[0][1], others[0][1]
        return {(first, other if isinstance(other, date) else first + timedelta(days=other - 1))}
    return set()


def period_starts(messages: tuple[str, ...], today: date) -> set[date]:
    """First days that do not have to be asked for again, even if the rest of the period is missing."""
    whole = periods(messages, today)
    return {first for first, _ in whole} or {x for p in _request_parts(messages, today)[:2] for x in p.starts}


def action_codes(messages: tuple[str, ...], today: date = date.min) -> set[str] | None:
    """The employee codes of the request. None: it names nobody. An empty set: it has a code, but not an exact one."""
    for message in reversed(_scope(messages, today) if messages else ()):
        if LIKE_A_CODE.search(message):
            return {f"E-{digits}" for digits in WRITTEN_CODE.findall(message)}
    return None

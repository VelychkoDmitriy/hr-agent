"""Where the value of a tool argument may come from. One rule for every tool, checked in code before the call.

Every parameter names its source in `Tool.sources`. A parameter without one stops the start, so a new tool cannot
forget it. The rules only check an argument. They never write the answer and know nothing about particular questions.

Reading:
    free             the model's own choice: a search query, for example
    employee         the signed-in user's code, a code the user wrote, or one the HR system returned in this request
    month            a month the user wrote or described ("серпень", "this month", "влітку")
An action, stricter: the words must belong to this request, see periods.py:
    action_employee  the code in the request; the signed-in user's own only if the request has nothing like a code
    period_start     the first day of the period in the request
    period_end       the last day of the same period

Only the person's own messages count: not documents, not tool results (except for `employee`), not the memory, not the
assistant's earlier answers. The check shows where a value came from, not that the model understood the question ("do
not show E-0010" passes). That is why the server still checks access, and a person confirms every action.
"""
from collections.abc import Callable
from datetime import date

from .periods import WRITTEN_CODE, action_codes, period_starts, periods, written_months


# ---------------------------------------------------------------- the rules: (value, all arguments, context) -> bool

def _free(value, args, ctx) -> bool:
    return True


def _employee(value, args, ctx) -> bool:
    return value in {ctx.caller_id, *ctx.seen_ids, *(f"E-{d}" for d in WRITTEN_CODE.findall(ctx.user_text))}


def _month(value, args, ctx) -> bool:
    return value in written_months(ctx.user_text, ctx.today)


def _action_employee(value, args, ctx) -> bool:
    codes = action_codes(ctx.said, ctx.today)
    return value in codes if codes is not None else value == ctx.caller_id


def _period_start(value, args, ctx) -> bool:
    return _as_date(value) in period_starts(ctx.said, ctx.today)


def _period_end(value, args, ctx) -> bool:
    return (_as_date(args.get("start_date")), _as_date(value)) in periods(ctx.said, ctx.today)


def _as_date(value) -> date | None:
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError):
        return None


RULES: dict[str, Callable[..., bool]] = {
    "free": _free, "employee": _employee, "month": _month,
    "action_employee": _action_employee, "period_start": _period_start, "period_end": _period_end,
}
ASK = {   # what the model should ask for. A refused value is never repeated here: it would become a hint
    "employee": "the exact employee code (E- and four digits)",
    "month": "the month",
    "action_employee": "the exact code of the employee the request is for (E- and four digits)",
    "period_start": "the whole period in one message: its first day, and its last day or length in calendar days",
    "period_end": "the whole period in one message: its first day, and its last day or length in calendar days",
}


def unconfirmed(sources: dict[str, str], args: dict, ctx) -> dict[str, str]:
    """The arguments whose source could not be confirmed -> what to ask the user for."""
    return {name: ASK[sources[name]] for name, value in args.items()
            if value is not None and not RULES[sources[name]](value, args, ctx)}


def undeclared(sources: dict[str, str], input_schema: dict) -> list[str]:
    """Parameters without a known source, and declared sources of parameters that do not exist."""
    parameters = set(input_schema.get("properties", {}))
    return sorted([p for p in parameters if sources.get(p) not in RULES] + [p for p in sources if p not in parameters])

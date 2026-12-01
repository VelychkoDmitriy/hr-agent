"""The values of an action: they come from one phrase or from a short answer to a question about it (review, F3).

Half of the cases check that ordinary wording is NOT refused."""
from datetime import date

import pytest

from hr_agent.periods import action_codes, periods
from hr_agent.provenance import unconfirmed
from hr_agent.tools import RequestContext

TODAY = date(2026, 12, 1)
SOURCES = {"employee_id": "action_employee", "start_date": "period_start", "end_date": "period_end"}
WEEK = ("2026-12-14", "2026-12-20")


def refused(*messages: str, start=WEEK[0], end=WEEK[1], employee="E-0003", seen=()) -> set[str]:
    ctx = RequestContext("\n".join(messages), caller_id="E-0003", today=TODAY, messages=messages, seen_ids=set(seen))
    return set(unconfirmed(SOURCES, {"employee_id": employee, "start_date": start, "end_date": end}, ctx))


@pytest.mark.parametrize("text", [
    "Подай заявку з 14 по 20 грудня", "з 14 грудня по 20 грудня 2026 року", "з 14 грудня 2026 р. по 20 грудня 2026 р.",
    "14–20.12.2026", "з 14 по 20.12", "з 14.12.26 до 20.12.26", "з 14/12 по 20/12", "відпустка 14.12.2026-20.12.2026",
    "з 2026-12-14 по 2026-12-20", "2026-12-14 - 2026-12-20", "з 14 грудня до 20-го", "з 14 грудня по 20-те грудня",
    "з 14-го до 20-го грудня", "14-20 грудня, будь ласка", "Перший день 14.12, останній день 20.12",
    "from Dec 14th to Dec 20th", "from 14 to 20 December", "December 14-20, 2026",
    "з 14 грудня на 7 днів", "на 7 днів з 14 грудня", "з 14 грудня на сім календарних днів", "на тиждень з 14 грудня",
    "Хочу відпустку з 14 грудня на тиждень", "з 14 грудня, 7 днів", "з 14 грудня один тиждень", "7 днів з 14 грудня",
    "from December 14 for a week", "a 7-day leave from December 14",
    "Не з 21 по 27 грудня, а з 14 по 20 грудня", "Мені лишилось 10 днів. Подай заявку з 14 по 20 грудня",
])
def test_an_ordinary_period_is_accepted(text):
    assert refused(text) == set()


@pytest.mark.parametrize("text, start, end", [
    ("з 14 грудня на десять днів", "2026-12-14", "2026-12-23"), ("з 14 грудня два тижні", "2026-12-14", "2026-12-27"),
    ("лише на 14 грудня", "2026-12-14", "2026-12-14"), ("один день 14 грудня", "2026-12-14", "2026-12-14"),
    ("only on 14 December", "2026-12-14", "2026-12-14"), ("завтра на 3 дні", "2026-12-02", "2026-12-04"),
    ("з 28 грудня по 3 січня", "2026-12-28", "2027-01-03"), ("з 14 по 20 грудня 2027", "2027-12-14", "2027-12-20"),
    ("з 14 грудня по 20 грудня 2027", "2027-12-14", "2027-12-20"),
    ("з 14 грудня 2027 по 20 грудня", "2027-12-14", "2027-12-20"),
    ("з 28 листопада по 3 грудня", "2027-11-28", "2027-12-03"),
])
def test_other_ordinary_periods(text, start, end):
    assert refused(text, start=start, end=end) == set()


@pytest.mark.parametrize("text, start, end", [
    ("Мені лишилось 10 днів. Подай заявку на відпустку з 14 грудня", "2026-12-14", "2026-12-23"),
    ("Мені лишилось 10 днів, подай заявку на відпустку з 14 грудня", "2026-12-14", "2026-12-23"),
    ("Подай заявку з 14 грудня бо лишилось 10 днів", "2026-12-14", "2026-12-23"),
    ("Маю право на 10 днів, подай заявку з 14 грудня", "2026-12-14", "2026-12-23"),
    ("Працюю з дому на 2 дні. Подай заявку з 14 грудня", "2026-12-14", "2026-12-15"),
    ("Працюю з дому 2 дні на тиждень, подай заявку з 14 грудня", *WEEK),
    ("Працюю з дому 2 дні на тиждень з 14 грудня", *WEEK),
    ("Подай заявку з 14 грудня на 7 робочих днів", *WEEK),
    ("Подай заявку на 7 днів після 14 грудня", *WEEK),
    ("Подай заявку на 7 днів до 14 грудня", *WEEK),
    ("Подай заявку не з 14 по 20 грудня", *WEEK),
    ("Подай заявку, але з 14 по 20 грудня не підходить", *WEEK),
    ("14 грудня в мене зустріч, 20 грудня свято. Подай заявку", *WEEK),
    ("Подай заявку на 14 грудня і 20 грудня", *WEEK),
    ("з 14 грудня на 7 днів або на 10 днів", *WEEK),
    ("з 14 грудня по 20 грудня 2027", "2026-12-14", "2027-12-20"),
    ("зустріч 14 грудня до 18:00", "2026-12-14", "2026-12-18"), ("14 грудня до 18 години", "2026-12-14", "2026-12-18"),
    ("Подай заявку на відпустку", *WEEK), ("Подай заявку на 7 днів", *WEEK), ("Подай заявку з 14 грудня", *WEEK),
    ("Подай заявку з 14 грудня", "2026-12-14", "2026-12-14"), ("Подай заявку у грудні на тиждень", *WEEK),
])
def test_a_period_that_was_not_asked_for_is_refused(text, start, end):
    assert "end_date" in refused(text, start=start, end=end)


def test_a_known_first_day_is_not_asked_for_again():
    assert refused("Подай заявку з 14 грудня") == {"end_date"}
    assert refused("Подай заявку на відпустку") == {"start_date", "end_date"}


# ---------------------------------------------------------------- several messages

@pytest.mark.parametrize("messages", [
    ("Подай заявку на відпустку з 14 грудня", "на 7 днів"),
    ("Подай заявку на відпустку з 14 грудня", "7 днів"),
    ("Подай заявку на відпустку з 14 грудня", "до 20 грудня"),
    ("Хочу відпустку на тиждень", "з 14 грудня"),
    ("Подай заявку на відпустку", "з 14 по 20 грудня"),
    ("Подай заявку на відпустку", "з 14 грудня", "на 7 днів"),
    ("Подай заявку з 21 по 27 грудня", "Ні, краще з 14 по 20 грудня"),
    ("I want a leave", "from December 14 to December 20"),
])
def test_a_short_answer_completes_the_request(messages):
    assert refused(*messages) == set()


@pytest.mark.parametrize("messages", [
    ("Хочу з 14 по 20 грудня", "Ні, ті дати не підходять. Подай заявку пізніше"),
    ("Хочу з 14 по 20 грудня", "Ні, ті дати не підходять"),
    ("Подай заявку з 14 по 20 грудня", "Так"),
    ("Подай заявку з 14 по 20 грудня", "Ні, з 21 грудня"),                     # the old last day is not valid any more
    ("Чи вистачить днів з 14 по 20 грудня?", "Подай заявку на відпустку"),
    ("Який сьогодні день?", "Свято 20 грудня?", "Подай заявку на відпустку"),
    ("Працюю з дому 2 дні на тиждень", "Подай заявку на відпустку з 14 грудня"),
    ("Працюю з дому на 7 днів. Подай заявку на відпустку", "з 14 грудня"),
    ("Скільки триває випробування?", "на 7 днів", "з 14 грудня"),                # nothing was requested
    ("Подай заявку з 14 грудня", "А чи можна працювати з дому на 7 днів?"),
    ("Подай заявку з 14 грудня", "Скільки коштує навчання?", "на 7 днів"),
])
def test_words_of_another_message_do_not_complete_a_request(messages):
    assert "end_date" in refused(*messages)


# ---------------------------------------------------------------- the employee

def test_own_request_needs_no_code():
    assert refused("Подай заявку з 14 по 20 грудня") == set()


def test_an_employee_from_the_schedule_is_not_the_one_the_user_named():
    text = "Хто у відпустці за серпень? І подай заявку з 14 по 20 грудня"
    assert refused(text, employee="E-0005", seen={"E-0005"}) == {"employee_id"}
    assert refused(text + " для E-0005", employee="E-0005") == set()


@pytest.mark.parametrize("code", ["E-5", "Е-5", "e 12", "E-00050", "E0005"])
def test_a_wrong_code_is_not_replaced_with_the_users_own(code):
    assert refused(f"Подай заявку для {code} з 14 по 20 грудня") == {"employee_id"}
    assert refused(f"Подай заявку для {code} з 14 по 20 грудня", employee="E-0005") == {"employee_id"}


def test_the_code_belongs_to_this_request():
    period = "з 14 по 20 грудня"
    assert refused(f"Подай заявку для E-0012 {period}") == {"employee_id"}, "not the caller"
    assert refused("Скільки днів у E-0012?", f"Подай заявку {period}", employee="E-0012") == {"employee_id"}
    assert refused("Скільки днів у E-0012?", f"Подай заявку {period}") == set()
    assert refused(f"Подай заявку для E-5 {period}", "E-0005", employee="E-0005") == set()
    assert refused("Подай заявку для E-0012", period, employee="E-0012") == set()


def test_codes_of_the_request():
    assert action_codes(("Подай заявку",)) is None            # nobody is named: the signed-in user
    assert action_codes(("Заявка для E-5",)) == set()
    assert action_codes(("Заявка для е-0005",)) == {"E-0005"}


def test_periods_returns_only_whole_periods():
    assert periods(("Подай заявку з 14 грудня",), TODAY) == set()
    assert periods((), TODAY) == set() and periods(("",), TODAY) == set()

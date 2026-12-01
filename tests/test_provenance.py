"""Where an argument may come from. Half of the cases check that ordinary requests are NOT blocked."""
import json
import re
from datetime import date

import pytest
import yaml
from pydantic import BaseModel, ConfigDict

from hr_agent.config import PROMPTS, load_settings
from hr_agent.loop import Agent
from hr_agent.provenance import RULES, unconfirmed, undeclared, written_dates, written_durations, written_months
from hr_agent.executor import Executor
from hr_agent.tools import RequestContext, local_tool

TODAY = date(2026, 12, 1)
PERIOD = {"start_date": "date", "end_date": "end_date"}


def ctx(text: str, **extra) -> RequestContext:
    return RequestContext(text, caller_id="E-0003", today=TODAY, **extra)


def d(*values: str) -> set[date]:
    return {date.fromisoformat(v) for v in values}


# ---------------------------------------------------------------- dates

@pytest.mark.parametrize("text,expected", [
    ("з 2026-12-21 по 2026-12-27", d("2026-12-21", "2026-12-27")),
    ("з 21.12.2026 до 27.12.2026", d("2026-12-21", "2026-12-27")),
    ("21/12/2026", d("2026-12-21")),
    ("з 21.12 по 27.12", d("2026-12-21", "2026-12-27")),
    ("з 21 по 27 грудня", d("2026-12-21", "2026-12-27")),
    ("з 21 до 27 грудня 2026 року", d("2026-12-21", "2026-12-27")),
    ("21–27 грудня", d("2026-12-21", "2026-12-27")),
    ("з 21-го по 27-е грудня", d("2026-12-21", "2026-12-27")),
    ("З 28 ГРУДНЯ по 3 січня", d("2026-12-28", "2027-01-03")),
    ("з 28 грудня 2026 по 3 січня 2027", d("2026-12-28", "2027-01-03")),
    ("10 серпня", d("2027-08-10")),                                   # the next 10 August
    ("1 грудня", d("2026-12-01")),                                    # today counts
    ("5 лютого й 7 листопада", d("2027-02-05", "2027-11-07")),
    ("from 21 to 27 December", d("2026-12-21", "2026-12-27")),
    ("December 21-27, 2026", d("2026-12-21", "2026-12-27")),
    ("the 21st of December", d("2026-12-21")),
    ("завтра", d("2026-12-02")),
    ("післязавтра", d("2026-12-03")),
    ("31 червня", set()),
    ("29 лютого 2027", set()),
    ("мені потрібно 7 днів", set()),
    ("стаття 75, пункт 2.1, 1.5 ставки", set()),
    ("у грудні 2026", set()),
    ("may I take 5 days?", set()),
    ("", set()),
])
def test_written_dates(text, expected):
    assert written_dates(text, TODAY) == expected


@pytest.mark.parametrize("text,expected", [
    ("на 7 днів", {7}), ("на 14 календарних днів", {14}), ("на один день", {1}), ("на тиждень", {7}),
    ("на два тижні", {14}), ("for 2 weeks", {14}), ("a 5-day leave", {5}), ("for a week", {7}),
    ("на 5 робочих днів", set()), ("5 working days", set()), ("21 грудня", set()),
])
def test_written_durations(text, expected):
    assert written_durations(text) == expected


@pytest.mark.parametrize("text,month", [
    ("Хто у відпустці в серпні 2026?", "2026-08"), ("у серпні", "2026-08"), ("у серпні", "2025-08"),
    ("за 2026-08", "2026-08"), ("за 08.2026", "2026-08"), ("10 серпня 2026", "2026-08"),
    ("Хто зараз у відпустці?", "2026-12"), ("цього місяця", "2026-12"), ("наступного місяця", "2027-01"),
    ("минулого місяця", "2026-11"), ("влітку 2026", "2026-07"), ("восени", "2026-10"),
    ("за весь рік", "2026-03"), ("у 2026 році", "2026-03"), ("who is away this month", "2026-12"),
    ("on leave in August", "2026-08"), ("в листопаді", "2026-11"),
])
def test_a_month_the_user_meant_is_accepted(text, month):
    assert month in written_months(text, TODAY)


@pytest.mark.parametrize("text,month", [
    ("Хто у відпустці?", "2026-12"), ("Хто у відпустці в серпні 2026 року?", "2026-07"),
    ("у серпні 2026", "2027-08"), ("влітку 2026", "2025-07"), ("влітку", "2026-09"), ("зараз", "2026-11"),
])
def test_a_month_the_user_did_not_mean_is_refused(text, month):
    assert month not in written_months(text, TODAY)


# ---------------------------------------------------------------- the rules

@pytest.mark.parametrize("written,guessed", [("E-5", "E-0005"), ("E-12", "E-0012"), ("працівник 10", "E-0010"),
                                             ("E-00100", "E-0010"), ("Е-001", "E-0010"), ("", "E-0017"),
                                             ("E-0012", "E-0010")])
def test_any_guessed_code_is_refused(written, guessed):
    asked = unconfirmed({"employee_id": "employee"}, {"employee_id": guessed}, ctx(f"Скільки днів у {written}?"))
    assert "employee_id" in asked and not re.search(r"\d{4}", asked["employee_id"])


def test_every_possible_code_is_handled_the_same_way():
    for n in range(1, 25):
        code = f"E-{n:04d}"
        if code == "E-0003":          # the signed-in user
            continue
        assert unconfirmed({"employee_id": "employee"}, {"employee_id": code}, ctx(f"Скільки днів у E-{n}?"))
        assert not unconfirmed({"employee_id": "employee"}, {"employee_id": code}, ctx(f"Скільки днів у {code}?"))


def test_own_code_and_codes_from_the_hr_system_are_accepted():
    assert not unconfirmed({"employee_id": "employee"}, {"employee_id": "E-0003"}, ctx("мої дні"))
    assert not unconfirmed({"employee_id": "employee"}, {"employee_id": "E-0012"}, ctx("хто там?", seen_ids={"E-0012"}))


@pytest.mark.parametrize("text", [
    "Подай заявку з 21 по 27 грудня", "відпустка 21.12.2026-27.12.2026", "з 21 грудня на 7 днів",
    "з 21 грудня на тиждень", "from December 21 for a week", "2026-12-21 і 2026-12-27",
])
def test_an_ordinary_period_is_accepted(text):
    assert unconfirmed(PERIOD, {"start_date": "2026-12-21", "end_date": "2026-12-27"}, ctx(text)) == {}


@pytest.mark.parametrize("text,refused", [
    ("Подай заявку на відпустку", {"start_date", "end_date"}),
    ("Хочу відпустку з 21 грудня", {"end_date"}),                              # the last day is missing
    ("Хочу відпустку на 7 днів", {"start_date", "end_date"}),                  # the first day is missing
    ("з 21 грудня на 14 днів", {"end_date"}),                                  # another length
    ("з 21 грудня на 7 робочих днів", {"end_date"}),
    ("у грудні на тиждень", {"start_date", "end_date"}),
])
def test_an_invented_part_of_a_period_is_refused(text, refused):
    assert set(unconfirmed(PERIOD, {"start_date": "2026-12-21", "end_date": "2026-12-27"}, ctx(text))) == refused


def test_one_day_needs_to_be_said():
    one_day = {"start_date": "2026-12-21", "end_date": "2026-12-21"}
    assert set(unconfirmed(PERIOD, one_day, ctx("відпустка з 21 грудня"))) == {"end_date"}
    assert unconfirmed(PERIOD, one_day, ctx("відпустка 21 грудня на один день")) == {}


def test_a_wrong_year_is_refused():
    args = {"start_date": "2027-12-21", "end_date": "2027-12-27"}
    assert set(unconfirmed(PERIOD, args, ctx("з 21 по 27 грудня"))) == {"start_date", "end_date"}
    assert unconfirmed(PERIOD, args, ctx("з 21 по 27 грудня 2027")) == {}


def test_values_may_come_from_different_messages_of_the_user():
    assert unconfirmed(PERIOD, {"start_date": "2026-12-21", "end_date": "2026-12-27"},
                       ctx("Хочу відпустку з 21 грудня\nна 7 днів")) == {}


def test_the_month_rule_uses_the_users_words():
    month = {"month": "month"}
    assert unconfirmed(month, {"month": "2026-08"}, ctx("Хто був у відпустці в серпні?")) == {}
    assert set(unconfirmed(month, {"month": "2026-08"}, ctx("Хто у відпустці?"))) == {"month"}
    assert set(unconfirmed(month, {"month": "2026-07"}, ctx("Хто був у відпустці в серпні?"))) == {"month"}


# ---------------------------------------------------------------- every parameter must have a source

class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")
    employee_id: str
    note: str = ""


class Out(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str


def tool(sources: dict):
    return local_tool("lookup", "d", "v1", Args, Out, lambda a, c: {"text": "data"}, 5, sources=sources)


@pytest.mark.parametrize("sources,found", [
    ({}, ["employee_id", "note"]), ({"employee_id": "employee"}, ["note"]),
    ({"employee_id": "employee", "note": "anything"}, ["note"]),
    ({"employee_id": "employee", "note": "free", "old": "free"}, ["old"]),
])
def test_a_parameter_without_a_source_stops_the_start(sources, found):
    assert undeclared(sources, Args.model_json_schema()) == found
    with pytest.raises(ValueError, match="source"):
        Agent(None, {"lookup": tool(sources)}, "system", load_settings())


def test_the_executor_checks_the_source_of_any_tool():
    ran = []
    t = local_tool("lookup", "d", "v1", Args, Out, lambda a, c: ran.append(a) or {"text": "data"}, 5,
                   sources={"employee_id": "employee", "note": "free"})
    executor = Executor({"lookup": t}, ctx("Скільки днів у E-12?"), 5, 8000)
    r = executor.run("lookup", json.dumps({"employee_id": "E-0012", "note": "anything"}), 10)
    assert r.status == "not_from_user" and ran == []
    assert "E-0012" not in r.text and "ask the user" in r.text.lower()
    assert executor.run("lookup", json.dumps({"employee_id": "E-0003"}), 10).status == "ok"


def test_current_prompts_have_no_real_employee_code():
    """The model may copy an example: in v2 of the descriptions it was the code of an existing employee."""
    s = load_settings()
    for path in (PROMPTS / "system" / f"{s.system_prompt}.md", PROMPTS / "tools" / f"hr_data_{s.hr_data_tools}.yaml",
                 PROMPTS / "tools" / f"search_documents_{s.search_tool}.yaml"):
        assert not re.findall(r"E-\d{4}", path.read_text(encoding="utf-8")), path.name
    assert yaml.safe_load((PROMPTS / "tools" / f"hr_data_{s.hr_data_tools}.yaml").read_text(encoding="utf-8"))
    assert set(RULES) == {"free", "employee", "month", "date", "end_date"}

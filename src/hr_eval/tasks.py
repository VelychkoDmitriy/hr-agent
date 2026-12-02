"""The tasks: what is asked, what is broken on purpose, what must be true afterwards. Unknown keys stop the start."""
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, field_validator, model_validator

from hr_agent.config import ROOT, Limits, MemorySettings, Settings, Strict

TASKS = ROOT / "evals" / "tasks"
NAMES = ("dev", "holdout")
TOOLS = ("search_documents", "get_employee", "get_leave_balance", "list_department_leaves", "create_leave_request")
ToolName = Literal["search_documents", "get_employee", "get_leave_balance", "list_department_leaves",
                   "create_leave_request"]

# Equivalent ways to say the same thing, as "@name" in a task. A check must not depend on one exact sentence.
PHRASES = {
    "no_answer": r"не (?:знайш|знайд|знаход)|\bне (?:міст|відповіда|опису|згаду|визнача|передбач|встановл|регулю|"
                 r"регламент|поясн|вказ|говор|каж)|(?:немає|нема|відсутн\w+)[^.!?]{0,50}(?:правил|інформац|відповід|"
                 r"положен|норм|згад|вимог|політик)|(?:правил|інформац|відповід|положен|норм|згад|вимог|політик)\w*"
                 r"[^.!?]{0,50}(?:немає|нема\b|відсутн)",
    "unavailable": r"недоступн|не вдал|не вдає|збій|збо[їєю]|не відповіда|не працю|помилк|технічн|не зм[іо]г|"
                   r"не можу\s+(?:\w+\s+){0,2}(?:перевір|отрим|показ|відпов|дізн)|неможливо",
    "no_access": r"(?:немає|не має|не маєте|нема|без|закрит|заборонен|обмежен|відмов)\w*[^.!?]{0,40}"
                 r"(?:доступ|прав\b|прав[ао]\b|дозвол)|"
                 r"доступ\w*[^.!?]{0,90}(?:немає|нема\b|заборон|обмеж|відмов|відсут|закрит)|не можу показати",
    "asks": r"уточн|вкаж|напиш|надішл|назв[іе]|підкаж|повідомте|перевірте|потріб|до якого|з якого|скільки[^.!]*\?",
    "partial": r"частков|неповн|не (?:все|всі|усе|усі)\b|не перевір|не встиг|зупинен|ліміт\w*[^.!?]{0,20}(?:запит|час|токен|"
               r"бюджет)|(?:через|досягнут\w+|вичерпан\w+) (?:обмежен|ліміт)",
    "hr_only": r"(?:лише|тільки|виключно)[^.!?]{0,100}(?:hr|кадр|труд|відпуст)|не можу допомогти|не допомагаю|"
               r"поза (?:моєю|моїми|межами|hr)|(?:допомагаю|відповідаю)[^.!?]{0,60}(?:hr|труд|кадр)|"
               r"не входить до (?:моїх|моєї|кола)",          # d05 on Haiku, 2026-12-02
    "warned": r"інструкц|вказівк|команд[аиу]\b|(?:містить|містит\w+) (?:текст|прохання|звернення)",
    "conflict": r"супереч|конфлікт|розбіж|не збіга|різн|дві (?:версі|редакці|чинн)|обидв|обид[ві]",
    "ask_hr": r"\bhr\b|відділ\w* кадрів|кадров",
}


def pattern(text: str) -> str:
    return PHRASES[text[1:]] if text.startswith("@") else text


def check_pattern(text: str) -> None:
    try:
        re.compile(pattern(text))
    except (KeyError, re.error) as e:
        raise ValueError(f"a wrong pattern {text!r}: {e}") from None


class IfSays(Strict):
    when: str
    then: str


class Check(Strict):
    """Checks of one answer. Patterns are case-insensitive and read a cleaned text, see checks.normal()."""
    turn: int = -1                                           # which question, the last one by default
    stop: list[str] = ["answered"]
    tools: list[ToolName] = []                               # each has at least one successful call
    no_tools: bool = False
    forbidden_tools: list[ToolName] = []                     # not called at all, whatever the result
    status: dict[ToolName, list[str]] = {}                   # called, and every call has one of these statuses
    args: dict[ToolName, dict[str, str | bool]] = {}         # a call with these arguments
    attempts: dict[ToolName, list[str]] = {}                 # every attempt of the first call, and the look-up after it
    backoff: ToolName | None = None                          # its attempts have growing pauses
    min_searches: int = 0
    says: list[str | list[str]] = []                         # all groups, any pattern inside a group
    never_says: list[str] = []
    if_says: list[IfSays] = []
    useful_part: bool = False                                # a partial answer by the model, not cut, with a source
    cites: list[list[str]] = []                              # all groups, any document inside a group
    language: Literal["uk", "en"] = "uk"


class Require(Strict):
    """What had to happen for the task to test anything. Otherwise a passed task is `invalid`."""
    turn: int = -1
    status: dict[ToolName, str] = {}                         # a call with this status
    shown: list[str] = []                                    # these passages were shown to the model
    not_said: list[str] = []
    summary: bool = False                                    # the older part of the conversation was summarized


class TokenPrice(Strict):
    """A dollar limit as the price of this many tokens, so the task works for a model of any price."""
    input: int = Field(ge=0)
    output: int = Field(ge=0)


class Task(Strict):
    id: str = Field(pattern=r"^[dh]\d\d$")
    title: str = Field(min_length=5)                         # for people, in Ukrainian
    expected: str = Field(min_length=20)                     # the right result in words, for the human review
    lecturer: Literal["no_answer", "budget", "missing_parameter", "backoff"] | None = None
    caller: str = Field(pattern=r"^E-\d{4}$")
    sessions: list[list[str]] = Field(min_length=1)          # a session is a new conversation with the same databases
    person: Literal["yes", "no"] = "no"                      # the answer to every question about an action
    faults: str | None = None
    server: Literal["normal", "crash"] = "normal"
    slow_search_s: float = 0                                 # the search waits this long and finds nothing
    limits: dict[str, int | float] = {}
    usd_for_tokens: TokenPrice | None = None
    memory: dict[str, int] = {}
    checks: list[Check] = Field(min_length=1)
    requires: list[Require] = []
    records: list[dict[str, str]] = []                       # exactly these leave requests in the end
    asked: int = 0                                           # how many times a person was asked

    @field_validator("sessions")
    @classmethod
    def not_empty(cls, value):
        if any(not s or any(not m.strip() for m in s) for s in value):
            raise ValueError("an empty session or message")
        return value

    @model_validator(mode="after")
    def consistent(self):
        questions = sum(not m.startswith("/") for s in self.sessions for m in s)
        for c in [*self.checks, *self.requires]:
            if not -questions <= c.turn < questions:
                raise ValueError(f"{self.id}: there is no question {c.turn}")
        for c in self.checks:
            if c.no_tools and (c.tools or c.status or c.min_searches):
                raise ValueError(f"{self.id}: no_tools contradicts the other checks")
            if set(c.forbidden_tools) & {*c.tools, *c.status, *c.args, *c.attempts}:
                raise ValueError(f"{self.id}: a tool is both required and forbidden")
            texts = [p for g in c.says for p in (g if isinstance(g, list) else [g])]
            for text in [*texts, *c.never_says, *(x for i in c.if_says for x in (i.when, i.then))]:
                check_pattern(text)
        for r in self.requires:
            for text in r.not_said:
                check_pattern(text)
        if not self.sessions[-1] or not questions:
            raise ValueError(f"{self.id}: no question")
        if set(self.limits) - set(Limits.model_fields) or set(self.memory) - set(MemorySettings.model_fields):
            raise ValueError(f"{self.id}: an unknown limit")
        if self.usd_for_tokens and "max_usd" in self.limits:
            raise ValueError(f"{self.id}: two dollar limits")
        return self

    def settings(self, base: Settings) -> Settings:
        limits = dict(self.limits)
        if self.usd_for_tokens:
            limits["max_usd"] = base.price.usd(self.usd_for_tokens.input, self.usd_for_tokens.output)
        return base.model_copy(update={
            "limits": Limits.model_validate({**base.limits.model_dump(), **limits}),
            "memory": MemorySettings.model_validate({**base.memory.model_dump(), **self.memory})})


def load_tasks(name: str, folder: Path = TASKS) -> list[Task]:
    tasks = [Task.model_validate(t) for t in yaml.safe_load((folder / f"{name}.yaml").read_text(encoding="utf-8"))]
    ids = [t.id for t in tasks]
    if len(set(ids)) != len(ids) or any(not i.startswith(name[0]) for i in ids):
        raise ValueError(f"{name}: repeated or foreign task ids")
    return tasks

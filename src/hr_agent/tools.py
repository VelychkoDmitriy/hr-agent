"""The contract of a tool: what it must declare before the agent may use it. Calls are run by executor.py."""
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from pydantic import BaseModel, ValidationError

from .provenance import undeclared


class ToolError(Exception):
    """An expected failure. `status` goes to the trace, the message goes to the model."""

    def __init__(self, status: str, message: str, detail: str | None = None):
        super().__init__(message)
        self.status, self.detail = status, detail         # the detail is for the trace only


@dataclass
class Prepared:
    """What `prepare` of a writing tool found: the record that already exists, or what to show to the person."""
    preview: dict = field(default_factory=dict)
    existing: dict | None = None


@dataclass
class RequestContext:
    """State of one user request. The model cannot write to it."""
    user_text: str                                             # only what the person wrote, all messages together
    caller_id: str | None = None                               # the signed-in user, set by the application
    today: date = field(default_factory=date.today)
    sources: dict[str, dict] = field(default_factory=dict)     # "S1" -> the chunk a search returned
    messages: tuple[str, ...] = ()                             # the same, one by one; empty means only `user_text`
    first_source: int = 1                                      # ids are not reused within a conversation
    seen_ids: set[str] = field(default_factory=set)            # employee codes the HR system itself returned
    scratch: dict = field(default_factory=dict)                # from `prepare` to `run` of the same call
    attempts: list[dict] = field(default_factory=list)         # the trace of the current call
    read_tool: Callable[[str, dict, list], dict] | None = None      # set by the executor, for `prepare`

    @property
    def said(self) -> tuple[str, ...]:
        return self.messages or (self.user_text,)


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    version: str
    input_schema: dict
    check_args: Callable[[dict], dict]           # raises ValueError
    check_output: Callable[[Any], dict]          # raises ValueError
    run: Callable[[dict, RequestContext], Any]
    timeout_s: float
    sources: dict[str, str]                      # parameter -> where its value may come from, see provenance.py
    read_only: bool = True
    transport: str = "local"
    personal_data: bool = True                   # if it was called, feedback text is not saved; False only for documents
    # a tool that writes must have both; run() is called only after a person's yes, see executor.py
    prepare: Callable[[dict, RequestContext], Prepared] | None = None    # checks everything, writes nothing
    find: Callable[[dict, RequestContext], dict | None] | None = None    # the record of this very action

    def spec(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.input_schema}}


def local_tool(name: str, description: str, version: str, args: type[BaseModel], output: type[BaseModel],
               run: Callable[[dict, RequestContext], Any], timeout_s: float, sources: dict[str, str],
               read_only: bool = True, prepare=None, find=None,
               personal_data: bool = True) -> Tool:
    """A tool whose arguments and response are Pydantic models (both must forbid extra fields)."""
    for model in (args, output):
        if model.model_config.get("extra") != "forbid":
            raise ValueError(f"{name}: {model.__name__} must forbid extra fields")
    return Tool(name=name, description=description, version=version, input_schema=args.model_json_schema(),
                check_args=lambda a: args.model_validate(a).model_dump(mode="json"),
                check_output=lambda o: output.model_validate(o).model_dump(mode="json"),
                run=run, timeout_s=timeout_s, sources=sources, read_only=read_only, prepare=prepare,
                find=find, personal_data=personal_data)


def problems(e: ValueError) -> str:
    if isinstance(e, ValidationError):
        return "; ".join(f"{'.'.join(map(str, x['loc'])) or 'arguments'}: {x['msg']}" for x in e.errors()[:5])
    return str(e)


def check_contract(tools: dict[str, Tool]) -> None:
    """Stops the start if a tool could get around a check."""
    for t in tools.values():
        if wrong := undeclared(t.sources, t.input_schema):
            raise ValueError(f"{t.name}: no known source declared for {wrong}")
        if not t.read_only and not (t.prepare and t.find):
            raise ValueError(f"{t.name}: a tool that writes needs prepare and find")


def lint(tools: dict[str, Tool]) -> list[str]:
    """Problems in tool descriptions: too short, no 'when not to use it', a parameter without a description."""
    found = []
    for t in tools.values():
        if len(t.description.split()) < 25:
            found.append(f"{t.name}: the description is shorter than 25 words")
        if "do not use" not in t.description.lower():
            found.append(f"{t.name}: the description does not say when not to use the tool")
        if not t.version:
            found.append(f"{t.name}: no version")
        found += [f"{t.name}.{p}: no description" for p, s in t.input_schema.get("properties", {}).items()
                  if not s.get("description")]
    return found

"""Injected tool failures, switched on with the FAULTS variable. Off by default.

    FAULTS=timeout,schema                        every call of every tool
    FAULTS=search_documents:503                  one tool
    FAULTS=get_leave_balance:429:2               only the first 2 calls, then the tool works

    timeout, 429, 503   the tool does not run
    error               an unexpected exception inside the tool
    schema              the tool runs, and the first field of its response is renamed
    lost                the tool RUNS, then the connection is lost: a write is done, but its answer does not arrive

A wrapper around `Tool.run`, so retries, timeouts and schema checks are the same as for a real failure. An unknown tool
or kind stops the start: a typo must not turn a fault test into an ordinary run.
"""
from dataclasses import dataclass, replace

from .tools import Tool, ToolError

KINDS = ("timeout", "429", "503", "schema", "error", "lost")


@dataclass
class Fault:
    tool: str | None          # None: every tool
    kind: str
    left: int | None          # None: every call


def parse_faults(text: str | None, tools: dict[str, Tool]) -> list[Fault]:
    faults = []
    for item in filter(None, (x.strip() for x in (text or "").split(","))):
        parts = item.split(":")
        tool = None if parts[0] in KINDS else parts.pop(0)
        kind, count = (parts + [None])[:2] if parts else (None, None)
        if (tool is not None and tool not in tools) or kind not in KINDS or len(parts) > 2 \
                or (count is not None and not (count.isdigit() and int(count) > 0)):
            raise ValueError(f"FAULTS: {item!r}. Expected [tool:]kind[:count]; kinds: {', '.join(KINDS)}; "
                             f"tools: {', '.join(tools)}")
        faults.append(Fault(tool, kind, int(count) if count else None))
    return faults


def with_faults(tools: dict[str, Tool], faults: list[Fault]) -> dict[str, Tool]:
    return {name: replace(tool, run=_faulty(tool, faults)) if faults else tool for name, tool in tools.items()}


def _faulty(tool: Tool, faults: list[Fault]):
    def run(args, ctx):
        for fault in faults:
            if fault.tool in (None, tool.name) and fault.left != 0:
                if fault.left is not None:
                    fault.left -= 1
                return _fail(fault.kind, tool, args, ctx)
        return tool.run(args, ctx)
    return run


def _fail(kind: str, tool: Tool, args: dict, ctx):
    if kind == "timeout":
        raise ToolError("timeout", "no response in time")
    if kind == "429":
        raise ToolError("rate_limited", "too many requests (429)")
    if kind == "503":
        raise ToolError("unavailable", "service unavailable (503)")
    if kind == "error":
        raise RuntimeError("injected error")
    output = tool.run(args, ctx)
    if kind == "lost":
        raise ToolError("unavailable", "the connection was lost")
    first, *rest = output
    return {f"{first}_v2": output[first], **{k: output[k] for k in rest}}

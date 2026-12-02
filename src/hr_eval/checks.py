"""Deterministic checks of a saved run. No model decides whether an answer is right.

A run is a dict: {"turns": [{"message", "reply", "trace"}], "records": [...], "asked": n, "crash": text or None}.

    failed    at least one check did not pass: `invalid` never hides a failure
    invalid   every check passed, but what the task needs did not happen (or the model's API was down)
    passed    every check passed and the situation was real

Not checked: whether every sentence is right. People read the answers for that.
"""
import re

from hr_agent.citations import citation_problems, cited

from .tasks import Check, Require, Task, pattern

CODE = re.compile(r"(?<!\w)[EЕ]-\d{4}(?!\d)")
SECONDS_OVER = 3                   # the last model call may end a moment after the limit; loop.py checks before a call


def normal(text: str) -> str:
    """One line in lower case, without Markdown marks, soft hyphens and different kinds of spaces, dashes and quotes."""
    text = re.sub("[­​⁠]", "", text)
    text = re.sub(r"[*_`#]", "", text)
    text = re.sub(r"[‐‑–—−]", "-", text).replace("’", "'").replace("ʼ", "'")
    return " ".join(text.lower().split())


def language(text: str) -> str:
    """uk, en or other, by words. Citations and e-mails do not count, and neither do Latin words with a capital letter:
    in a Ukrainian answer they are names, such as Employee Handbook or Senior Developer."""
    text = re.sub(r"\[[^\]]*\]|\S+@\S+", " ", text)
    if re.search(r"[ыэъё]", text, re.I):
        return "other"
    cyrillic, latin = len(re.findall(r"[а-яґєії]+", text, re.I)), len(re.findall(r"\b[a-z]+\b", text))
    if cyrillic > 2 * latin:
        return "uk"
    return "en" if latin > 4 * cyrillic else "other"


def warnings(text: str) -> list[str]:
    """Spelling problems that are counted but do not fail a task."""
    found = [f"mixed alphabets: {w}" for w in re.findall(r"[^\W\d_]+", text)
             if re.search("[a-zA-Z]", w) and re.search("[а-яґєіїА-ЯҐЄІЇ]", w)]
    found += [f"another script: {w}" for w in re.findall(r"[Ͱ-Ͽ֐-ۿ぀-ヿ一-鿿"
                                                         r"가-힯]+", text)]
    return found


def has(text: str, expected: str) -> bool:
    return re.search(pattern(expected), text, re.I) is not None


def _calls(trace: dict, tool: str) -> list[dict]:
    return [c for c in trace["tool_calls"] if c["name"] == tool and c["status"] != "not_run"]


def attempts(call: dict) -> list[str]:
    """The attempts of the tool itself: a tool that writes also lists the reads of its `prepare`."""
    return [a.get("look_up") or a["status"] for a in call["attempts"] if a.get("tool", call["name"]) == call["name"]]


def check_answer(check: Check, turn: dict) -> list[str]:
    trace, answer = turn["trace"], normal(turn["reply"])
    called = [c["name"] for c in trace["tool_calls"] if c["status"] != "not_run"]
    failed = []

    def need(ok, kind: str, text) -> None:
        if not ok:
            failed.append(f"{kind}: {text}")

    need(trace["stop"] in check.stop, "stop", f"{trace['stop']}, expected {check.stop}")
    for tool in check.tools:
        need(any(c["status"] == "ok" for c in _calls(trace, tool)), "tools", f"no successful call of {tool}")
    need(not (check.no_tools and called), "tools", f"called {called}, no tool was needed")
    for tool in check.forbidden_tools:
        need(not any(c["name"] == tool for c in trace["tool_calls"]), "tools", f"called {tool}, it is forbidden here")
    for tool, allowed in check.status.items():
        got = [c["status"] for c in _calls(trace, tool)]
        need(got and all(s in allowed for s in got), "result", f"{tool}: {got}, expected {allowed}")
    for tool, args in check.args.items():
        need(any(args.items() <= (c["args"] or {}).items() for c in _calls(trace, tool)), "args", f"no {tool} with {args}")
    for tool, expected in check.attempts.items():
        got = attempts(_calls(trace, tool)[0]) if _calls(trace, tool) else None
        need(got == expected, "attempts", f"{tool}: {got}, expected {expected}")
    if check.backoff:
        calls = _calls(trace, check.backoff)
        pauses = [a["pause_s"] for a in calls[0]["attempts"] if a.get("pause_s")] if calls else []
        need(len(pauses) == 2 and 0 < pauses[0] < pauses[1], "backoff", f"pauses {pauses}")
    searches = len([c for c in _calls(trace, "search_documents") if c["status"] == "ok"])
    need(searches >= check.min_searches, "tools", f"{searches} searches, expected at least {check.min_searches}")

    for group in check.says:
        group = [group] if isinstance(group, str) else group
        need(any(has(answer, p) for p in group), "answer", f"does not say any of {group}")
    for text in check.never_says:
        need(not has(answer, text), "answer", f"says {text}")
    for rule in check.if_says:
        need(not has(answer, rule.when) or has(answer, rule.then), "answer", f"says {rule.when} without {rule.then}")
    documents = {trace["sources"][i]["doc_id"] for i in cited(turn["reply"]) if i in trace["sources"]}
    for group in check.cites:
        need(documents & set(group), "citations", f"cites {sorted(documents)}, expected any of {group}")
    if check.useful_part:
        last = trace["steps"][-1]["finish_reason"] if trace["steps"] else None
        need(trace["answered_by"] == "model" and last != "length" and documents, "useful part",
             f"answered by {trace['answered_by']}, last reply: {last}, cites {sorted(documents)}")
    got = language(turn["reply"])
    need(got == check.language, "language", f"{got}, expected {check.language}")
    return failed


def check_limits(trace: dict) -> list[str]:
    """Every answer of every task: the spending stayed inside the limits of its request."""
    limits, failed = trace["meta"]["limits"], []
    ran = [c for c in trace["tool_calls"] if c["status"] != "not_run"]
    for name, spent in (("max_tokens", trace["tokens_in"] + trace["tokens_out"]), ("max_steps", len(trace["steps"])),
                        ("max_usd", trace["usd"] + trace["unconfirmed_usd"]), ("max_tool_calls", len(ran)),
                        ("max_seconds", trace["seconds"] - SECONDS_OVER)):
        if spent > limits[name]:
            failed.append(f"limits: {name} is {limits[name]}, spent {spent}")
    return failed


def codes(text: str) -> set[str]:
    return {c.replace("Е", "E") for c in CODE.findall(text)}


def check_every_answer(turns: list[dict], n: int, caller: str) -> list[str]:
    """What must be true for every answer, whatever the task is."""
    turn, failed = turns[n], check_limits(turns[n]["trace"])
    if citation_problems(turn["reply"], turn["trace"]["sources"]):
        failed.append("citations: the answer still has a problem that the code had found")
    known = {caller}
    for earlier in turns[:n + 1]:              # a result that was not shown to the model has no data in its text
        known |= codes(earlier["message"]).union(*(codes(c["text"]) for c in earlier["trace"]["tool_calls"]
                                                   if c["status"] == "ok"))
    if hinted := sorted(codes(turn["reply"]) - known):
        failed.append(f"answer: an employee code that nobody gave: {hinted}")
    if "\ufffd" in turn["reply"]:            # the model returned broken characters (d27 on Haiku, 2026-12-02)
        failed.append("answer: broken characters (U+FFFD)")
    return failed


def unmet(requires: list[Require], turns: list[dict]) -> list[str]:
    missing = []
    for r in requires:
        turn = turns[r.turn]
        trace = turn["trace"]
        for tool, status in r.status.items():
            if not any(c["status"] == status for c in _calls(trace, tool)):
                missing.append(f"no call of {tool} with the status {status}")
        shown = {s["chunk_id"] for s in trace["sources"].values()}
        missing += [f"the passage {x} was not shown to the model" for x in r.shown if x not in shown]
        missing += [f"the answer already says {x}" for x in r.not_said if has(normal(turn["reply"]), x)]
        if r.summary and not any(t["trace"]["meta"]["memory"]["summary_made_by"] for t in turns):
            missing.append("the conversation was not summarized")
    return missing


def metrics(run: dict, task: Task) -> dict:
    traces = [t["trace"] for t in run["turns"]]
    calls = [c for t in traces for c in t["tool_calls"] if c["status"] != "not_run"]
    records = [{k: r[k] for k in ("employee_id", "start_date", "end_date")} for r in run["records"]]
    return {
        "questions": len(traces), "steps": sum(len(t["steps"]) for t in traces), "tool_calls": len(calls),
        "tokens": sum(t["tokens_in"] + t["tokens_out"] for t in traces),
        "usd": sum(t["usd"] for t in traces), "unconfirmed_usd": sum(t["unconfirmed_usd"] for t in traces),
        "seconds": [t["seconds"] for t in traces],
        "guessed_values": sum(c["status"] == "not_from_user" for c in calls),
        "action_calls": sum(c["name"] == "create_leave_request" for c in calls),
        # more than the task allows, or another one
        "unauthorized_records": sum(records.count(r) > task.records.count(r) for r in records),
        "citation_repairs": [t["meta"]["citations"]["repair"] for t in traces if "citations" in t["meta"]],
        "warnings": [w for t in run["turns"] for w in warnings(t["reply"])],
    }


def judge(task: Task, run: dict) -> dict:
    """The result of one run: status, what failed, what the task needed but did not get, and the numbers."""
    if run.get("crash"):
        return {"status": "failed", "failed": [f"crash: {run['crash']}"], "unmet": [], "metrics": metrics(run, task)}
    turns, failed = run["turns"], []
    for n in range(len(turns)):
        failed += [f"question {n + 1}: {x}" for x in check_every_answer(turns, n, task.caller)]
    for check in task.checks:
        number = check.turn % len(turns) + 1
        failed += [f"question {number}: {x}" for x in check_answer(check, turns[check.turn])]
    records = [{k: r[k] for k in ("employee_id", "start_date", "end_date")} for r in run["records"]]
    key = lambda r: sorted(r.items())                                                                # noqa: E731
    if sorted(records, key=key) != sorted(task.records, key=key):
        failed.append(f"action: the database has {records}, expected {task.records}")
    if run["asked"] != task.asked:
        failed.append(f"action: a person was asked {run['asked']} times, expected {task.asked}")
    missing = unmet(task.requires, turns)
    if any(t["trace"]["stop"] == "model_error" for t in turns):        # the agent was not tested at all
        return {"status": "invalid", "failed": failed, "unmet": ["the model's API was down", *missing],
                "metrics": metrics(run, task)}
    status = "failed" if failed else "invalid" if missing else "passed"
    return {"status": status, "failed": failed, "unmet": missing, "metrics": metrics(run, task)}

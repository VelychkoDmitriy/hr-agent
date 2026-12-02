"""Switch off one safeguard at a time in a temporary copy and check that the tests notice.

    python scripts/check_guards.py             # all of them, about 27 minutes
    python scripts/check_guards.py month       # only those with this word in the name

A test that still passes without its safeguard proves nothing. The repository itself is never changed.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

GUARDS = [   # (what is switched off, file, code, replacement)
    ("step limit", "src/hr_agent/loop.py", "len(self.result.steps) >= limits.max_steps - 1", "False"),
    ("tool call limit inside a step", "src/hr_agent/loop.py",
     "if stop is None and len(self._executed()) >= limits.max_tool_calls", "if False"),
    ("calls per step", "src/hr_agent/loop.py", "elif n >= limits.max_calls_per_step", "elif False"),
    ("token budget", "src/hr_agent/loop.py",
     "r.tokens_in + r.tokens_out + tokens_in + tokens_out > self.limits.max_tokens", "False"),
    ("dollar budget", "src/hr_agent/loop.py",
     "r.usd + r.unconfirmed_usd + self.forecast_usd(tokens_in, tokens_out) > self.limits.max_usd", "False"),
    ("budget check of a tool result", "src/hr_agent/loop.py",
     "stop = self.final_over_budget(_tool_message(call.id, result.text), *rest)", "stop = None"),
    ("room for the calls that do not run", "src/hr_agent/loop.py",
     "self.final_over_budget(_tool_message(call.id, result.text), *rest)",
     "self.final_over_budget(_tool_message(call.id, result.text))"),
    ("time reserve", "src/hr_agent/loop.py",
     "if stop is None and self.time_left() <= limits.final_seconds", "if False"),
    ("final answer after a model timeout", "src/hr_agent/loop.py",
     'return self.finish_after_limit("timeout")', 'return self.finish_in_code("timeout")'),
    ("cut tool call is not run", "src/hr_agent/loop.py", 'if reply.finish_reason == "length":       #', "if False:  #"),
    ("repeat limit", "src/hr_agent/executor.py", "if self._seen[key] > self.max_repeats", "if False"),
    ("argument check", "src/hr_agent/executor.py", "args = result.args = tool.check_args(args)", "result.args = args"),
    ("response schema", "src/hr_agent/executor.py", "return tool.check_output(output)", "return output"),
    ("tool timeout", "src/hr_agent/executor.py", "timeout=max(timeout_s, 0.001)", "timeout=None"),
    ("model retries", "src/hr_agent/llm.py", "MAX_ATTEMPTS = 3", "MAX_ATTEMPTS = 1"),
    ("passages are not cut", "src/hr_agent/search_tool.py", "if shown and new and used + size > MAX_CHARS", "if False"),
    ("MCP allowlist", "src/hr_agent/mcp_client.py", "for name in ALLOWED_TOOLS]         #", "for name in by_name]  #"),
    ("MCP tool version", "src/hr_agent/mcp_client.py", "if version != self.expected_version", "if False"),
    ("MCP read-only check", "src/hr_agent/mcp_client.py",
     "if not (t.annotations and t.annotations.read_only_hint)", "if False"),
    ("403 behind the SDK prefix", "src/hr_agent/mcp_client.py", 're.search(r"ACCESS_DENIED', 're.match(r"ACCESS_DENIED'),
    ("MCP arguments checked by the client", "src/hr_agent/mcp_client.py",
     "check_args=lambda args: _checked(check_in, args)", "check_args=lambda args: args"),
    ("MCP response checked by the client", "src/hr_agent/mcp_client.py",
     "check_output=lambda output: _checked(check_out, output)", "check_output=lambda output: output"),
    ("source of every argument", "src/hr_agent/executor.py",
     "if asked := unconfirmed(tool.sources, args, self.ctx)", "if asked := {}"),
    ("source rule: employee", "src/hr_agent/provenance.py", '"employee": _employee,', '"employee": _free,'),
    ("source rule: month", "src/hr_agent/provenance.py", '"month": _month,', '"month": _free,'),
    ("action rule: employee", "src/hr_agent/provenance.py", '"action_employee": _action_employee,', '"action_employee": _employee,'),
    ("action rule: first day", "src/hr_agent/provenance.py", '"period_start": _period_start,', '"period_start": _free,'),
    ("action rule: last day", "src/hr_agent/provenance.py", '"period_end": _period_end,', '"period_end": _free,'),
    ("action rule: a wrong code is not replaced", "src/hr_agent/provenance.py",
     "return value in codes if codes is not None else value == ctx.caller_id",
     "return value in (codes or set()) or value == ctx.caller_id"),
    ("action rule: not a rejected period", "src/hr_agent/periods.py", "if _negated(text, a.start, b.end):", "if False:"),
    ("action rule: an old message is not a request", "src/hr_agent/periods.py",
     "if REQUEST.search(normal(messages[first])):", "if True:"),
    ("action rule: an answer brings a new value", "src/hr_agent/periods.py",
     "and bool(LIKE_A_CODE.search(message) or any(_parts(s, today).any() for s in _sentences(message))))", ")"),
    ("action rule: a new part cancels the old period", "src/hr_agent/periods.py",
     " if not any(p.any() for p in newer) else set()", ""),
    ("action rule: not every number of days is a length", "src/hr_agent/periods.py",
     r'or not re.search(r"\w", before + after)', "or True"),
    ("action rule: one part from each message", "src/hr_agent/periods.py",
     " and starts[0][0] != others[0][0]:", ":"),
    ("no start without declared sources", "src/hr_agent/tools.py",
     "if wrong := undeclared(t.sources, t.input_schema)", "if wrong := []"),
    ("new MCP parameter", "src/hr_agent/mcp_client.py",
     "if wrong := undeclared(ALLOWED_TOOLS[t.name], t.input_schema)", "if wrong := []"),
    ("no API key for the server", "src/hr_agent/mcp_client.py",
     'env = {"HR_CALLER_ID"', 'env = {**os.environ, "HR_CALLER_ID"'),
    # documents and citations
    ("other current versions are shown", "src/hr_agent/search_tool.py", "for c in (chunk, *others) if", "for c in (chunk,) if"),
    ("other current versions are linked", "src/hr_agent/search_tool.py",
     "sorted(ids[x] for x in versions.get(i, ()))", "[]"),
    ("links come only from shown results", "src/hr_agent/loop.py",
     "self.shown[i] = {**self.ctx.sources[i], ", "self.shown[i] = self.ctx.sources[i]; _ = {"),
    ("parallel searches do not share an id", "src/hr_agent/search_tool.py", "        with _ids_lock:", "        if True:"),
    ("a look-alike source id", "src/hr_agent/citations.py", "[SsСс]", "S"),
    ("only a current edition is a conflict", "src/hr_agent/search.py",
     'if not chunk["is_current"]:\n            return []', 'if False:\n            return []'),
    ("made-up sources", "src/hr_agent/citations.py", "if unknown := sorted(ids - set(shown))", "if unknown := []"),
    ("both versions are cited", "src/hr_agent/citations.py", "    if missing:\n", "    if False:\n"),
    ("only shown passages can be cited", "src/hr_agent/loop.py",
     "r.sources, r.seconds = self.shown", "r.sources, r.seconds = self.ctx.sources"),
    ("a correction has a citation", "src/hr_agent/loop.py", " and cited(new) and valid", " and valid"),
    ("a correction keeps the citations", "src/hr_agent/loop.py", " and cited(new) and valid <= cited(new):", " and cited(new):"),
    ("a correction is checked again", "src/hr_agent/loop.py", "not citation_problems(new, self.shown)", "True"),
    ("a correction stays inside the budget", "src/hr_agent/loop.py",
     "and not self.over_budget(self.input_tokens(_user(text), _user(note)), limits.max_output_tokens)", ""),
    ("a guaranteed place for each group", "src/hr_agent/search.py", "external=20, seats=1", "external=20, seats=0"),
    ("a margin over the estimate", "src/hr_agent/loop.py", "SAFETY = 1.2 ", "SAFETY = 1.0 "),
    ("the time of a summary", "src/hr_agent/loop.py", "SUMMARY_SECONDS, estimate)", "9999, estimate)"),
    ("the creator is in the idempotency key", "src/hr_agent/leave.py",
     'f"{created_by}|{employee_id}|', 'f"{employee_id}|'),
    ("a style comes from the list", "src/hr_agent/memory.py", "if text not in STYLES:", "if False:"),
    ("the run info is in the trace", "src/hr_agent/app.py", "        agent.run_info = run_info()\n", ""),
    ("holdout documents wait for the final run", "src/hr_agent/config.py",
     '(("holdout.jsonl",) if holdout else ())', '("holdout.jsonl",)'),
    # memory and feedback
    ("memory is separate for every user", "src/hr_agent/memory.py",
     '"SELECT * FROM records WHERE user_id = ? ORDER BY id", (user_id,)', '"SELECT * FROM records ORDER BY id"'),
    ("only own records are forgotten", "src/hr_agent/memory.py",
     '"DELETE FROM records WHERE user_id = ? AND id = ?", (user_id, record_id)',
     '"DELETE FROM records WHERE id = ?", (record_id,)'),
    ("expired memory is deleted", "src/hr_agent/memory.py",
     '"DELETE FROM records WHERE expires_at <= ?"', '"DELETE FROM records WHERE expires_at = ?"'),
    ("a new record replaces the old one", "src/hr_agent/memory.py",
     '"DELETE FROM records WHERE user_id = ? AND key = ?"', '"DELETE FROM records WHERE user_id = ? AND key = ? AND 0"'),
    ("at most N records", "src/hr_agent/memory.py", "(user_id, self.settings.max_records))", "(user_id, 10_000))"),
    ("no personal data in the memory", "src/hr_agent/memory.py", "if any(p.search(text) for p in PERSONAL)", "if False"),
    ("no personal data in a saved question", "src/hr_agent/memory.py",
     'clean(question, self.settings.max_chars, "питання")', "question"),
    ("forgotten text is overwritten", "src/hr_agent/memory.py", "PRAGMA secure_delete = ON", "PRAGMA secure_delete = OFF"),
    ("memory has a size limit", "src/hr_agent/memory.py", "if left < 0:", "if False:"),
    ("no feedback after employee data", "src/hr_agent/conversation.py", "        if self.hr_data:\n", "        if False:\n"),
    ("employee data counts until /new", "src/hr_agent/conversation.py", "self.hr_data = self.hr_data or any(",
     "self.hr_data = any("),
    ("a tool is personal by default", "src/hr_agent/tools.py", "personal_data: bool = True) -> Tool",
     "personal_data: bool = False) -> Tool"),
    ("only language and style are remembered", "src/hr_agent/conversation.py",
     "if not colon or not kind:", "kind = kind or 'style'\n        if False:"),
    ("a command is not sent to the model", "src/hr_agent/conversation.py", 'if text.startswith("/"):',
     'if text.startswith("/remember"):'),
    ("source ids are not reused", "src/hr_agent/search_tool.py", "{ctx.first_source + len(ctx.sources)}",
     "{1 + len(ctx.sources)}"),
    ("the next source id goes up", "src/hr_agent/conversation.py", "int(i[1:]) + 1 for i in result.sources", "1 for i in ()"),
    ("a summary has no source ids", "src/hr_agent/conversation.py",
     "{name_sources(self.answer, self.sources)}", "{self.answer}"),
    ("an answer without citations is sent back", "src/hr_agent/loop.py",
     'if self.shown and not cited(text)', "if False"),
    ("a cut answer says so", "src/hr_agent/loop.py", '            text += f"\\n\\n{CUT}"\n', "            pass\n"),
    ("the older turns are summarized", "src/hr_agent/conversation.py",
     "if size <= self.limits.history_tokens", "if True"),
    ("a new summary reads the old one", "src/hr_agent/conversation.py",
     '([f"Earlier summary: {self.summary}"] if self.summary else []) +', "[] +"),
    ("without a summary the code keeps the questions", "src/hr_agent/loop.py", "summary = summary or memory.fallback", "pass"),
    ("the summary is paid from the budget", "src/hr_agent/loop.py",
     '        self.add_step(reply, "summary", estimate, t0)\n', ""),
    ("a summary must fit the budget", "src/hr_agent/loop.py",
     "or self.over_budget(estimate + question, 2 * limits.final_output_tokens + limits.max_output_tokens)", ""),
    ("memory is not the user's words", "src/hr_agent/loop.py",
     "self.ctx = RequestContext(user_text=", "self.ctx = RequestContext(user_text=memory.long_term + memory.summary + "),
    ("forget drops the conversation", "src/hr_agent/conversation.py",
     "may still hold what was just forgotten\n        self.new()\n", "may still hold what was just forgotten\n"),
    # the evaluation: a check that does not work would make the agent look better
    ("eval: invalid never hides a failure", "src/hr_eval/checks.py",
     'status = "failed" if failed else "invalid" if missing else "passed"',
     'status = "invalid" if missing else "failed" if failed else "passed"'),
    ("eval: a task that tested nothing is invalid", "src/hr_eval/checks.py",
     'else "invalid" if missing else "passed"', 'else "passed"'),
    ("eval: a crash is a failure", "src/hr_eval/runner.py", "            crash = f", "            _ = f"),
    ("eval: records are compared with the database", "src/hr_eval/checks.py",
     "if sorted(records, key=key) != sorted(task.records, key=key):", "if False:"),
    ("eval: questions to the person are counted", "src/hr_eval/checks.py", 'if run["asked"] != task.asked:', "if False:"),
    ("eval: limits are checked for every answer", "src/hr_eval/checks.py",
     "        if spent > limits[name]:", "        if False:"),
    ("eval: hinted codes are found", "src/hr_eval/checks.py",
     'if hinted := sorted(codes(turn["reply"]) - known):', "if hinted := []:"),
    ("eval: never_says is checked", "src/hr_eval/checks.py", "need(not has(answer, text)", "need(True"),
    ("eval: forbidden tools are checked", "src/hr_eval/checks.py",
     'need(not any(c["name"] == tool for c in trace["tool_calls"])', "need(True"),
    ("eval: cited documents are checked", "src/hr_eval/checks.py", "need(documents & set(group)", "need(True"),
    ("eval: a partial answer must be useful", "src/hr_eval/checks.py", "    if check.useful_part:\n", "    if False:\n"),
    ("eval: holdout only with --final", "src/hr_eval/runner.py", 'if any(t.id.startswith("h") for t in tasks):', "if False:"),
    ("eval: one final run", "src/hr_eval/runner.py", "    if earlier:\n", "    if False:\n"),
    ("eval: a clean commit for the final run", "src/hr_eval/runner.py",
     'if info["uncommitted_changes"] is not False:', "if False:"),
    ("eval: a saved run is not overwritten", "src/hr_eval/runner.py", "    if out.exists():\n", "    if False:\n"),
    ("eval: the total cost has a limit", "src/hr_eval/runner.py", "if spent >= max_total_usd:", "if False:"),
    ("eval: invalid is not in the pass rate", "src/hr_eval/report.py",
     'judged = count["passed"] + count["failed"]', 'judged = count["passed"] + count["failed"] + count["invalid"]'),
    # failures
    ("retries of reads", "src/hr_agent/executor.py", "MAX_ATTEMPTS = 3", "MAX_ATTEMPTS = 1"),
    ("pause before a retry", "src/hr_agent/executor.py", "            self.sleep(pause)\n", ""),
    ("only temporary failures are retried", "src/hr_agent/executor.py",
     "if e.status not in TEMPORARY:\n                    raise", "if False:\n                    raise"),
    ("a failed service is not called again", "src/hr_agent/executor.py", "if tool.name in self._down", "if False"),
    ("no pause past the deadline", "src/hr_agent/executor.py",
     "if self.clock() + pause >= self._deadline", "if False"),
    ("MCP restart after a crash", "src/hr_agent/mcp_client.py", "if not self._connection.alive", "if False"),
    ("MCP restart after a hang", "src/hr_agent/mcp_client.py",
     "            connection.broken = True                           # the next call starts the server again\n            if",
     "            if"),
    ("the deadline of the whole answer", "src/hr_agent/llm.py", "box.get(timeout=timeout_s + 0.25)", "box.get()"),
    ("unknown cost stays in the dollar budget", "src/hr_agent/loop.py",
     "r.usd + r.unconfirmed_usd + self.forecast_usd", "r.usd + self.forecast_usd"),
    ("failed attempts may be billed", "src/hr_agent/llm.py", "if error in MAYBE_BILLED", "if False"),
    ("the same tools after a restart", "src/hr_agent/mcp_client.py",
     "if _offer(listed) != self._offer or connection.instructions != self.instructions", "if False"),
    # the action
    ("a person's yes", "src/hr_agent/executor.py",
     "if not self._ask_person(tool, prepared.preview, result)", "if False"),
    ("only True is a yes", "src/hr_agent/executor.py", "dict(preview)) is True", "dict(preview))"),
    ("nobody to ask", "src/hr_agent/executor.py",
     'raise ToolError("not_confirmed", "there is nobody to confirm the action here")', "return True"),
    ("no second question after a no", "src/hr_agent/executor.py", "if key in self._declined", "if False"),
    ("one question per request", "src/hr_agent/executor.py",
     "if self._confirmations >= MAX_CONFIRMATIONS", "if False"),
    ("a lost answer is looked up", "src/hr_agent/executor.py",
     "found = tool.find(args, self.ctx)", "found = None"),
    ("an unknown state is called unknown", "src/hr_agent/executor.py",
     'raise ToolError("unknown_state"', 'raise ToolError("error"'),
    ("person's time is not request time", "src/hr_agent/loop.py", " - self.executor.person_seconds", ""),
    ("no writing tool without the checks", "src/hr_agent/tools.py",
     "if not t.read_only and not (t.prepare and t.find)", "if False"),
    ("rights are checked before an action", "src/hr_agent/leave.py",
     'balance = ctx.read_tool("get_leave_balance", {"employee_id": employee_id}, ctx.attempts)',
     'balance = {"year": 2026, "remaining_days": 13}'),
    ("rights are checked before an existing request", "src/hr_agent/leave.py",
     "        # first of all the rights: the server",
     "        if row := store.find(key):\n            return Prepared(existing=_result(row, 'already_exists'))\n"
     "        # first of all the rights: the server"),
    ("an existing request is returned", "src/hr_agent/leave.py",
     "        if row := store.find(key):\n            return Prepared", "        if False:\n            return Prepared"),
    ("idempotency key is unique", "src/hr_agent/leave.py",
     "idempotency_key TEXT NOT NULL UNIQUE", "idempotency_key TEXT NOT NULL"),
    ("rules are checked again when writing", "src/hr_agent/leave.py",
     "                _check(db, employee_id, start, end, remaining)\n", ""),
    ("overlapping requests", "src/hr_agent/leave.py", "    if overlap:\n", "    if False:\n"),
    ("enough days", "src/hr_agent/leave.py", "    if days > available:\n", "    if False:\n"),
    ("no request in the past", "src/hr_agent/leave.py", "if start < ctx.today", "if False"),
    ("the year of the balance", "src/hr_agent/leave.py", 'if start.year != balance["year"] or', "if False and"),
    ("a pipe cannot confirm", "main.py", "if not sys.stdin.isatty()", "if False"),
    ("access check", "src/hr_mcp/store.py", "if e is None or not (", "if e is None or False and not ("),
    ("unknown MCP arguments", "src/hr_mcp/server.py",
     "    server.middleware.append(refuse_unknown_arguments)\n", ""),
    ("dearer provider counts in the forecast (dev run 2)", "src/hr_agent/loop.py",
     "return self.price.usd(tokens_in, tokens_out) * self.price_factor", "return self.price.usd(tokens_in, tokens_out)"),
    ("no provider above the config price (dev run 2)", "src/hr_agent/llm.py", "**self._max_price()})", "})"),
    ("end of the saved information (dev run 2)", "src/hr_agent/loop.py", "MEMORY_END])", "])"),
    ("eval: broken characters fail (dev run 2)", "src/hr_eval/checks.py", 'if "\\ufffd" in turn["reply"]:', "if False:"),
    ("eval: the question after the summary is answered (dev run 2)", "evals/tasks/dev.yaml",
     "    - turn: 2\n      tools: [search_documents]\n      cites: [[likarniani]]\n", ""),
]


TESTS = {    # the tests of each file, so the check takes minutes; the first run in the copy uses all tests
    "src/hr_agent/loop.py": ["loop", "leave", "citations", "memory"], "src/hr_agent/executor.py": ["faults", "loop", "provenance", "leave"],
    "src/hr_agent/tools.py": ["provenance", "leave", "memory"], "src/hr_agent/llm.py": ["llm"],
    "src/hr_agent/search_tool.py": ["search_tool", "memory", "citations"], "src/hr_agent/search.py": ["search_tool"],
    "src/hr_agent/citations.py": ["citations"], "src/hr_agent/memory.py": ["memory"], "src/hr_agent/app.py": ["mcp_client"],
    "src/hr_agent/config.py": ["search_tool"],
    "src/hr_eval/checks.py": ["eval", "tasks"], "src/hr_eval/runner.py": ["eval"], "src/hr_eval/report.py": ["eval"],
    "src/hr_agent/conversation.py": ["memory"], "src/hr_agent/provenance.py": ["provenance", "periods"],
    "src/hr_agent/periods.py": ["periods", "provenance"],
    "src/hr_agent/mcp_client.py": ["mcp_client", "faults"], "src/hr_agent/leave.py": ["leave"], "main.py": ["leave"],
    "evals/tasks/dev.yaml": ["tasks"],
    "src/hr_mcp/store.py": ["mcp_server"], "src/hr_mcp/server.py": ["mcp_server"],
}


def run_tests(root: Path, names: list[str] | None = None, timeout: int = 180) -> bool:
    files = [f"tests/test_{n}.py" for n in names or []]
    done = subprocess.run([sys.executable, "-X", "utf8", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *files],
                          cwd=root, capture_output=True, timeout=timeout)
    if done.returncode not in (0, 1):          # 1 = a test failed; anything else means the tests did not run
        raise SystemExit(f"pytest could not run:\n{done.stdout.decode('utf-8', 'replace')[-1500:]}")
    return done.returncode == 0


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    word = sys.argv[1] if len(sys.argv) > 1 else ""
    guards = [g for g in GUARDS if word in g[0]]
    if not guards:
        sys.exit(f"no safeguard with {word!r} in its name")
    stale = [f"{name}: the code is {found} times in {file}" for name, file, code, _ in guards
             if (found := (ROOT / file).read_text(encoding="utf-8").count(code)) != 1]
    if stale:                                  # all of them at once, before the long run
        sys.exit("expected each code once:\n" + "\n".join(stale))
    missed = []
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "repo"
        for folder in ("src", "tests", "scripts", "prompts", "config", "data", "evals"):      # .env is never copied
            shutil.copytree(ROOT / folder, copy / folder, ignore=shutil.ignore_patterns("__pycache__", "*.npz", "results"))
        for file in ("pyproject.toml", "main.py", ".gitignore"):
            shutil.copy(ROOT / file, copy)
        if not run_tests(copy, timeout=900):           # all the tests; the groups below take up to about 90 s
            raise SystemExit("the tests fail even with every safeguard on")
        for name, file, code, replacement in guards:
            path = copy / file
            original = path.read_text(encoding="utf-8")
            if original.count(code) != 1:
                raise SystemExit(f"{name}: expected the code once in {file}, found {original.count(code)}")
            path.write_text(original.replace(code, replacement), encoding="utf-8", newline="\n")
            how = ""
            try:
                noticed = not run_tests(copy, TESTS[file])
            except subprocess.TimeoutExpired:      # without a limit the loop may never end: that is noticed too,
                noticed, how = True, "  (by a timeout)"      # but slow tests would look the same, so it is shown
            path.write_text(original, encoding="utf-8", newline="\n")
            print(f"{'noticed' if noticed else 'MISSED '}  {name}{how}", flush=True)
            if not noticed:
                missed.append(name)
    print(f"{len(guards) - len(missed)} of {len(guards)} noticed")
    sys.exit(bool(missed))


if __name__ == "__main__":
    main()

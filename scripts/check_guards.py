"""Switch off one safeguard at a time in a temporary copy and check that the tests notice.

    python scripts/check_guards.py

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
     "r.usd + self.price.usd(tokens_in, tokens_out) > self.limits.max_usd", "False"),
    ("budget check of a tool result", "src/hr_agent/loop.py",
     "stop = self.final_over_budget(result.text)", "stop = None"),
    ("time reserve", "src/hr_agent/loop.py",
     "if stop is None and self.time_left() <= limits.final_seconds", "if False"),
    ("final answer after a model timeout", "src/hr_agent/loop.py",
     'return self.finish_after_limit("timeout")', 'return self.finish_in_code("timeout")'),
    ("cut tool call is not run", "src/hr_agent/loop.py", 'if reply.finish_reason == "length":       #', "if False:  #"),
    ("repeat limit", "src/hr_agent/tools.py", "if self._seen[key] > self.max_repeats", "if False"),
    ("argument check", "src/hr_agent/tools.py", "args = tool.check_args(args)", "pass"),
    ("response schema", "src/hr_agent/tools.py", "output = tool.check_output(output)", "pass"),
    ("tool timeout", "src/hr_agent/tools.py", "timeout=max(timeout_s, 0.001)", "timeout=None"),
    ("model retries", "src/hr_agent/llm.py", "MAX_ATTEMPTS = 3", "MAX_ATTEMPTS = 1"),
    ("passages are not cut", "src/hr_agent/search_tool.py", "if passages and used + size > MAX_CHARS", "if False"),
    ("MCP allowlist", "src/hr_agent/mcp_client.py", "for name in ALLOWED_TOOLS]         #", "for name in by_name]  #"),
    ("MCP tool version", "src/hr_agent/mcp_client.py", "if version != self.expected_version", "if False"),
    ("MCP read-only check", "src/hr_agent/mcp_client.py",
     "if not (t.annotations and t.annotations.read_only_hint)", "if False"),
    ("403 behind the SDK prefix", "src/hr_agent/mcp_client.py", 're.search(r"ACCESS_DENIED', 're.match(r"ACCESS_DENIED'),
    ("MCP arguments checked by the client", "src/hr_agent/mcp_client.py",
     "check_args=lambda args: _checked(check_in, args)", "check_args=lambda args: args"),
    ("MCP response checked by the client", "src/hr_agent/mcp_client.py",
     "check_output=lambda output: _checked(check_out, output)", "check_output=lambda output: output"),
    ("source of every argument", "src/hr_agent/tools.py",
     "if asked := unconfirmed(tool.sources, args, self.ctx)", "if asked := {}"),
    ("source rule: employee", "src/hr_agent/provenance.py", '"employee": _employee,', '"employee": _free,'),
    ("source rule: month", "src/hr_agent/provenance.py", '"month": _month,', '"month": _free,'),
    ("source rule: date", "src/hr_agent/provenance.py", ' "date": _date,', ' "date": _free,'),
    ("source rule: end date", "src/hr_agent/provenance.py", '"end_date": _end_date,', '"end_date": _free,'),
    ("no start without declared sources", "src/hr_agent/loop.py",
     "if wrong := undeclared(t.sources, t.input_schema)", "if wrong := []"),
    ("new MCP parameter", "src/hr_agent/mcp_client.py",
     "if wrong := undeclared(ALLOWED_TOOLS[t.name], t.input_schema)", "if wrong := []"),
    ("no API key for the server", "src/hr_agent/mcp_client.py",
     'env = {"HR_CALLER_ID"', 'env = {**os.environ, "HR_CALLER_ID"'),
    ("access check", "src/hr_mcp/store.py", "if e is None or not (", "if e is None or False and not ("),
    ("unknown MCP arguments", "src/hr_mcp/server.py",
     "    server.middleware.append(refuse_unknown_arguments)\n", ""),
]


def run_tests(root: Path) -> bool:
    done = subprocess.run([sys.executable, "-X", "utf8", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider"],
                          cwd=root, capture_output=True, timeout=180)
    if done.returncode not in (0, 1):          # 1 = a test failed; anything else means the tests did not run
        raise SystemExit(f"pytest could not run:\n{done.stdout.decode('utf-8', 'replace')[-1500:]}")
    return done.returncode == 0


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    missed = []
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "repo"
        for folder in ("src", "tests", "scripts", "prompts", "config", "data"):      # .env is never copied
            shutil.copytree(ROOT / folder, copy / folder, ignore=shutil.ignore_patterns("__pycache__", "*.npz"))
        shutil.copy(ROOT / "pyproject.toml", copy)
        if not run_tests(copy):
            raise SystemExit("the tests fail even with every safeguard on")
        for name, file, code, replacement in GUARDS:
            path = copy / file
            original = path.read_text(encoding="utf-8")
            if original.count(code) != 1:
                raise SystemExit(f"{name}: expected the code once in {file}, found {original.count(code)}")
            path.write_text(original.replace(code, replacement), encoding="utf-8", newline="\n")
            try:
                noticed = not run_tests(copy)
            except subprocess.TimeoutExpired:      # without a limit the loop may never end: that is noticed too
                noticed = True
            path.write_text(original, encoding="utf-8", newline="\n")
            print(f"{'noticed' if noticed else 'MISSED '}  {name}", flush=True)
            if not noticed:
                missed.append(name)
    print(f"{len(GUARDS) - len(missed)} of {len(GUARDS)} noticed")
    sys.exit(bool(missed))


if __name__ == "__main__":
    main()

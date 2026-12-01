"""The real HR data server, except that its process really dies, or hangs, on the first tool calls.

Used by the tests and by the task about a crashed MCP server. FAULTS cannot show this: there the process stays alive.

    CRASH_COUNTER   a file that counts the crashes, because every restart is a new process
    CRASH_TIMES     how many calls break a process (default 1)
    CRASH_MODE      "die" (default) or "hang": the process stays alive and never answers
    CRASH_PIDS      optional: a file for the ids of the broken processes
"""
import os
import sys
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from hr_mcp.server import TODAY, build_server  # noqa: E402
from hr_mcp.store import HrStore  # noqa: E402

counter = Path(os.environ["CRASH_COUNTER"])
server = build_server(HrStore(os.environ["HR_CALLER_ID"], date.fromisoformat(os.environ.get("HR_TODAY", TODAY))))


async def crash(ctx, call_next):
    if ctx.method == "tools/call":
        crashes = len(counter.read_text()) if counter.exists() else 0
        if crashes < int(os.environ.get("CRASH_TIMES", "1")):
            counter.write_text("x" * (crashes + 1))
            if pids := os.environ.get("CRASH_PIDS"):
                with open(pids, "a") as f:
                    f.write(f"{os.getpid()}\n")
            if os.environ.get("CRASH_MODE") == "hang":
                time.sleep(3600)       # blocks the whole server, not only this call
            os._exit(1)                # no clean-up and no answer, like a killed process
    return await call_next(ctx)


server.middleware.insert(0, crash)
server.run()

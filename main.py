"""Run the agent.

    python main.py ask "Скільки днів відпустки в мене лишилось?" --as E-0005
    python main.py lint                # check the tool descriptions, no model calls

--as is the signed-in user (or HR_CALLER_ID). It stands for a login: the chat cannot change it. E-0003 manages the
development department, E-0006 manages sales, the others are ordinary employees.

A leave request is created only after you answer the question in the console. FAULTS=tool:kind[:count] switches on
injected failures, see src/hr_agent/faults.py. Every request is saved to runtime/traces/ (git-ignored).
"""
import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from hr_agent.app import open_agent  # noqa: E402
from hr_agent.config import load_settings  # noqa: E402
from hr_agent.mcp_client import McpStartError, caller_from_environment  # noqa: E402
from hr_agent.search_tool import warm_up  # noqa: E402


def confirm_in_console(tool: str, preview: dict) -> bool:
    """The only way to say yes. Every value was checked by code, so it cannot hold a hidden text."""
    if not sys.stdin.isatty():            # a pipe or a script is not a person
        return False
    print(f"\nПідтвердження дії ({tool}):")
    print(f"  працівник:             {preview['employee_id']}")
    print(f"  період:                {preview['start_date']} – {preview['end_date']} ({preview['days']} дн.)")
    print(f"  залишиться після цього: {preview['days_left_after']} дн.")
    return input("Створити заявку? [y/N] ").strip().lower() in ("y", "yes", "т", "так")


def ask(question: str, caller: str) -> None:
    from hr_agent.llm import OpenRouterModel
    settings = load_settings()
    model = OpenRouterModel(settings)             # fails fast without a key, before the search models are loaded
    print("Loading the search index and models...", file=sys.stderr, flush=True)
    warm_up()
    with open_agent(model, settings, caller, confirm=confirm_in_console,
                    faults=os.environ.get("FAULTS")) as agent:
        result = agent.run(question)
    print(result.answer)
    for source_id, s in result.sources.items():
        if f"[{source_id}]" in result.answer:
            print(f"  [{source_id}] {s['title']}, {s['section']} ({s['version']})")
    path = ROOT / "runtime" / "traces" / f"{datetime.now():%Y%m%d-%H%M%S-%f}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nstop={result.stop} steps={len(result.steps)} tools={len(result.tool_calls)} "
          f"tokens={result.tokens_in}+{result.tokens_out} ${result.usd:.5f} {result.seconds:.1f}s {path.name}",
          file=sys.stderr)


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    ask_parser = commands.add_parser("ask")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--as", dest="caller", help="the signed-in user, for example E-0003")
    commands.add_parser("lint")
    args = parser.parse_args()
    try:
        if args.command == "ask":
            ask(args.question, caller_from_environment(args.caller))
        else:
            with open_agent(None, load_settings(), "E-0003") as agent:       # open_agent stops on a lint problem
                print("tool descriptions: ok:", ", ".join(agent.tools))
    except (McpStartError, ValueError) as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()

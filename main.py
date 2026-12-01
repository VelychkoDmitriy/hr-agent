"""Run the agent.

    python main.py ask "Скільки днів відпустки має Senior Developer?"
    python main.py lint                # check the tool descriptions, no model calls

Every request is saved to runtime/traces/ (git-ignored).
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from hr_agent.config import load_settings, load_system_prompt  # noqa: E402
from hr_agent.search_tool import make_search_tool, warm_up  # noqa: E402
from hr_agent.tools import lint  # noqa: E402


def build_tools(settings) -> dict:
    tools = [make_search_tool(settings.search_tool)]
    return {t.name: t for t in tools}


def ask(question: str) -> None:
    from hr_agent.llm import OpenRouterModel
    from hr_agent.loop import Agent
    settings = load_settings()
    model = OpenRouterModel(settings)             # fails fast without a key, before the search models are loaded
    print("Loading the search index and models...", file=sys.stderr, flush=True)
    warm_up()
    result = Agent(model, build_tools(settings), load_system_prompt(settings.system_prompt), settings).run(question)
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
    commands.add_parser("ask").add_argument("question")
    commands.add_parser("lint")
    args = parser.parse_args()
    if args.command == "ask":
        ask(args.question)
    else:
        found = lint(build_tools(load_settings()))
        print("\n".join(found) or "tool descriptions: ok")
        sys.exit(bool(found))


if __name__ == "__main__":
    main()

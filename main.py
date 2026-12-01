"""Run the agent.

    python main.py --as E-0005         # chat; /help shows the commands of the memory and the feedback
    python main.py ask "Скільки днів відпустки в мене лишилось?" --as E-0005
    python main.py bad-answers --as E-0005         # answers marked with /bad, as candidates for the task set (JSON lines)
    python main.py lint                # check the tool descriptions and the tasks, no model calls
    python main.py eval                # the dev tasks once, with the real model (paid)
    python main.py eval --help         # other models, some of the tasks, more runs, the final run
    python main.py report evals/results/<run>      # count the numbers of a saved run again, no model calls

--as is the signed-in user (or HR_CALLER_ID). It stands for a login: the chat cannot change it. E-0003 manages the
development department, E-0006 manages sales, the others are ordinary employees.

A leave request is created only after you answer the question in the console. FAULTS=tool:kind[:count] switches on
injected failures, see src/hr_agent/faults.py. Every request is saved to runtime/traces/ (git-ignored).
"""
import argparse
import json
import os
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from hr_agent.app import open_agent, run_info  # noqa: E402
from hr_agent.citations import cited  # noqa: E402
from hr_agent.config import load_settings  # noqa: E402
from hr_agent.conversation import Conversation, Output  # noqa: E402
from hr_agent.mcp_client import McpStartError, caller_from_environment  # noqa: E402
from hr_agent.memory import MemoryStore  # noqa: E402
from hr_agent.search_tool import warm_up  # noqa: E402
from hr_eval.report import write_report  # noqa: E402
from hr_eval.runner import check_allowed  # noqa: E402
from hr_eval.tasks import NAMES, load_tasks  # noqa: E402


def confirm_in_console(tool: str, preview: dict) -> bool:
    """The only way to say yes. Every value was checked by code, so it cannot hold a hidden text."""
    if not sys.stdin.isatty():            # a pipe or a script is not a person
        return False
    print(f"\nПідтвердження дії ({tool}):")
    print(f"  працівник:             {preview['employee_id']}")
    print(f"  період:                {preview['start_date']} – {preview['end_date']} ({preview['days']} дн.)")
    print(f"  залишиться після цього: {preview['days_left_after']} дн.")
    return input("Створити заявку? [y/N] ").strip().lower() in ("y", "yes", "т", "так")


@contextmanager
def open_conversation(caller: str):
    from hr_agent.llm import OpenRouterModel
    settings = load_settings()
    model = OpenRouterModel(settings)             # fails fast without a key, before the search models are loaded
    print("Loading the search index and models...", file=sys.stderr, flush=True)
    warm_up()
    with open_agent(model, settings, caller, confirm=confirm_in_console,
                    faults=os.environ.get("FAULTS")) as agent:
        yield Conversation(agent, MemoryStore(ROOT / "runtime" / "memory.db", settings.memory))


def show(output: Output) -> None:
    print(output.text)
    if output.result is None:
        return
    result, used = output.result, cited(output.text)
    for source_id, s in result.sources.items():
        if source_id in used:
            print(f"  [{source_id}] {s['title']}, {s['section']} ({s['version']})")
    path = ROOT / "runtime" / "traces" / f"{datetime.now():%Y%m%d-%H%M%S-%f}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nstop={result.stop} steps={len(result.steps)} tools={len(result.tool_calls)} "
          f"tokens={result.tokens_in}+{result.tokens_out} ${result.usd:.5f} {result.seconds:.1f}s {path.name}",
          file=sys.stderr)


def chat(caller: str) -> None:
    with open_conversation(caller) as conversation:
        print(f"Користувач: {caller}. Поставте питання або введіть /help.")
        while True:
            try:
                text = input("\n> ")
            except (EOFError, KeyboardInterrupt):
                return
            output = conversation.handle(text)
            show(output)
            if output.done:
                return


def evaluate(args) -> None:
    from hr_agent.llm import OpenRouterModel
    from hr_eval.runner import RESULTS, run_all
    settings = load_settings()
    if args.model:
        if args.model not in settings.prices:
            raise ValueError(f"no price for {args.model} in config/agent.yaml")
        settings = settings.model_copy(update={"model": args.model})
    tasks = load_tasks("dev") + (load_tasks("holdout") if args.final else [])
    if args.tasks:
        if args.final:
            raise ValueError("the final run has all the tasks")
        if unknown := sorted(set(args.tasks) - {t.id for t in tasks}):
            raise ValueError(f"unknown dev tasks: {unknown}")
        tasks = [t for t in tasks if t.id in args.tasks]
    runs = args.runs or (3 if args.final else 1)
    kind = "final" if args.final else "dev"
    out = Path(args.out).resolve() if args.out else RESULTS / f"{kind}_{datetime.now():%Y-%m-%d_%H%M%S}"
    check_allowed(tasks, runs, out, args.final, run_info())      # before the key and the search models
    OpenRouterModel(settings)                                    # fails fast without a key
    print(f"{len(tasks)} tasks x {runs}, {settings.model}, at most about ${args.max_usd}: {out}")
    print("Loading the search index and models...", flush=True)
    warm_up()
    summary = run_all(tasks, runs, out, settings, OpenRouterModel, args.final, args.max_usd)
    print(f"\n{summary['all']}  ${summary['usd']}  {out / 'summary.md'}")
    sys.exit(0 if summary["complete"] else 1)


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("chat", "ask", "bad-answers"):
        command = commands.add_parser(name)
        command.add_argument("--as", dest="caller", help="the signed-in user, for example E-0003")
        if name == "ask":
            command.add_argument("question")
    commands.add_parser("lint")
    command = commands.add_parser("eval", description="Run the tasks with the real model. It costs money.")
    command.add_argument("--tasks", nargs="+", metavar="ID", help="only these dev tasks, for example d01 d24")
    command.add_argument("--runs", type=int, choices=range(1, 11), metavar="N", help="1 by default, 3 for --final")
    command.add_argument("--model", help="another model from config/agent.yaml")
    command.add_argument("--out", help="a new folder inside evals/results")
    command.add_argument("--max-usd", type=float, default=1.0, help="no new task starts after this much (default 1)")
    command.add_argument("--final", action="store_true",
                         help="dev and holdout x 3, only once: needs HR_HOLDOUT_DOCS=1 and a clean commit")
    commands.add_parser("report").add_argument("folder")
    argv = sys.argv[1:]
    if not argv or argv[0].startswith("--as"):
        argv = ["chat", *argv]
    args = parser.parse_args(argv)
    try:
        if args.command == "chat":
            chat(caller_from_environment(args.caller))
        elif args.command == "ask":
            with open_conversation(caller_from_environment(args.caller)) as conversation:
                result = conversation.ask(args.question)
                show(Output(result.answer, result))
        elif args.command == "eval":
            evaluate(args)
        elif args.command == "report":
            print(write_report(Path(args.folder))["all"])
        elif args.command == "bad-answers":
            store = MemoryStore(ROOT / "runtime" / "memory.db", load_settings().memory)
            for r in store.records(caller_from_environment(args.caller)):
                if r.kind == "bad":            # a person decides what goes into the task set, and writes the checks
                    print(json.dumps({"question": r.question, "complaint": r.text, "saved": r.created_at, **r.details},
                                     ensure_ascii=False))
        else:
            with open_agent(None, load_settings(), "E-0003") as agent:       # open_agent stops on a lint problem
                print("tool descriptions: ok:", ", ".join(agent.tools))
            print("tasks: ok:", {name: len(load_tasks(name)) for name in NAMES})
    except (McpStartError, ValueError) as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()

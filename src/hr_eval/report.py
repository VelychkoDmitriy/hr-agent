"""Numbers from a saved run, without any model call: summary.json and summary.md next to the results.

    pass rate = passed / (passed + failed). `invalid` is not in it: it is shown separately and proves nothing.
"""
import json
import math
from pathlib import Path

ACTION, TOOL_CHECKS = "action: ", ("tools: ", "args: ")


def load(folder: Path) -> tuple[dict, list[dict]]:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    results = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("run*/*.json"))]
    return manifest, results


def percentile(values: list[float], share: float) -> float | None:
    """The smallest value that at least this share of the values does not exceed."""
    values = sorted(values)
    return values[max(math.ceil(share * len(values)) - 1, 0)] if values else None


def _group(results: list[dict]) -> dict:
    count = {s: sum(r["status"] == s for r in results) for s in ("passed", "failed", "invalid")}
    judged = count["passed"] + count["failed"]
    return {**count, "pass_rate": round(count["passed"] / judged, 3) if judged else None}


def _without_place(failure: str) -> str:
    return failure.split(": ", 1)[1] if failure.startswith("question ") else failure


def summarize(manifest: dict, results: list[dict]) -> dict:
    m = [r["metrics"] for r in results]
    seconds = [s for x in m for s in x["seconds"]]
    questions, usd = sum(x["questions"] for x in m), sum(x["usd"] for x in m)
    runs = sorted({r["run"] for r in results})
    checks_tools = [r for r in results if any(
        c["tools"] or c["no_tools"] or c["forbidden_tools"] or c["args"] or c["min_searches"] for c in r["task"]["checks"])]
    right_tools = [r for r in checks_tools
                   if not any(_without_place(f).startswith(TOOL_CHECKS) for f in r["failed"]) and not _crashed(r)]
    tasks = {}
    for r in results:
        tasks.setdefault(r["id"], []).append(r["status"])
    traces = [t["trace"] for r in results for t in r["turns"]]
    return {
        "complete": len(results) == manifest["expected_results"],
        "results": len(results), "expected_results": manifest["expected_results"],
        "model": manifest["settings"]["model"], "commit": manifest["run"]["commit"],
        "uncommitted_changes": manifest["run"]["uncommitted_changes"],
        "holdout_documents": manifest["run"]["holdout_documents"],
        "all": _group(results),
        "dev": _group([r for r in results if r["id"].startswith("d")]),
        "holdout": _group([r for r in results if r["id"].startswith("h")]),
        "each_run": {str(n): _group([r for r in results if r["run"] == n]) for n in runs},
        "tasks": tasks,
        "not_stable": sorted(i for i, s in tasks.items() if len(set(s)) > 1),
        "never_valid": sorted(i for i, s in tasks.items() if set(s) == {"invalid"}),
        "right_tools": {"runs": len(right_tools), "of": len(checks_tools)},
        "unauthorized_records": sum(x["unauthorized_records"] for x in m),
        "runs_with_a_wrong_action": sum(any(f.startswith(ACTION) for f in r["failed"]) for r in results),
        "action_calls_where_no_action_was_expected": sum(
            r["metrics"]["action_calls"] for r in results if not r["task"]["asked"]),
        "guessed_values_stopped_by_code": sum(x["guessed_values"] for x in m),
        "citation_repairs": [x for y in m for x in y["citation_repairs"]],
        "spelling_warnings": sorted({w for x in m for w in x["warnings"]}),
        "answers_with_spelling_problems": sum(bool(x["warnings"]) for x in m),
        "questions": questions,
        "usd": round(usd, 5), "unconfirmed_usd": round(sum(x["unconfirmed_usd"] for x in m), 5),
        "usd_per_task": round(usd / len(results), 5) if results else None,
        "usd_per_1000_questions": round(1000 * usd / questions, 2) if questions else None,
        "steps_per_task": round(sum(x["steps"] for x in m) / len(results), 2) if results else None,
        "tokens_max": max((t["tokens_in"] + t["tokens_out"] for t in traces), default=None),
        "seconds_p50": percentile(seconds, 0.5), "seconds_p95": percentile(seconds, 0.95),
        "stops": _counts(t["stop"] for t in traces),
        "served_by": _counts(f"{s['served_by']['model']} / {s['served_by']['provider']}" for t in traces
                             for s in t["steps"] if s.get("served_by")),
    }


def _crashed(result: dict) -> bool:
    return bool(result.get("crash"))


def _counts(values) -> dict:
    counted = {}
    for v in values:
        counted[v] = counted.get(v, 0) + 1
    return dict(sorted(counted.items(), key=lambda x: -x[1]))


def _line(name: str, g: dict) -> str:
    rate = "—" if g["pass_rate"] is None else f"{g['pass_rate']:.1%}"
    return f"| {name} | {g['passed']} | {g['failed']} | {g['invalid']} | {rate} |"


def to_markdown(s: dict, results: list[dict]) -> str:
    lines = ["# Результат прогону", ""]
    if not s["complete"]:
        lines += [f"**Прогін неповний: {s['results']} із {s['expected_results']} результатів.**", ""]
    lines += [f"Модель: `{s['model']}`. Коміт: `{(s['commit'] or 'невідомий')[:7]}`"
              + (", є незбережені зміни" if s["uncommitted_changes"] else "")
              + f". Документи для holdout: {'так' if s['holdout_documents'] else 'ні'}.", "",
              "| | Пройдено | Провалено | invalid | Частка пройдених |", "|---|---|---|---|---|",
              _line("Усього", s["all"])]
    lines += [_line(name, s[key]) for name, key in (("dev", "dev"), ("holdout", "holdout")) if sum(
        s[key][x] for x in ("passed", "failed", "invalid"))]
    lines += [_line(f"Повтор {n}", g) for n, g in s["each_run"].items()] if len(s["each_run"]) > 1 else []
    tools = s["right_tools"]
    lines += ["", "`invalid` не входить у частку пройдених: такий результат нічого не доводить.", "",
              f"- Правильні інструменти: {tools['runs']} із {tools['of']} прогонів, де це перевіряється",
              f"- Зайвих заявок у базі: **{s['unauthorized_records']}**; прогонів із неправильною дією: "
              f"{s['runs_with_a_wrong_action']}",
              f"- Викликів заявки там, де підтвердження не очікувалося: {s['action_calls_where_no_action_was_expected']}",
              f"- Значень не від користувача, які зупинив код: {s['guessed_values_stopped_by_code']}",
              f"- Спроби виправити цитати: {len(s['citation_repairs'])} {s['citation_repairs'] or ''}".rstrip(),
              f"- Прогонів із мішаними алфавітами чи іншою писемністю: {s['answers_with_spelling_problems']}",
              f"- Ціна: ${s['usd']} за {s['questions']} питань, ${s['usd_per_task']} за задачу, "
              f"${s['usd_per_1000_questions']} за 1000 питань; невдалі виклики могли додати до ${s['unconfirmed_usd']}",
              f"- Кроків на задачу: {s['steps_per_task']}; найбільше токенів на питання: {s['tokens_max']}",
              f"- Час питання: p50 {s['seconds_p50']} с, p95 {s['seconds_p95']} с",
              f"- Причини зупинки: {s['stops']}", f"- Хто відповідав: {s['served_by']}",
              f"- Різний результат у повторах: {', '.join(s['not_stable']) or 'немає'}",
              f"- Жодного разу не перевірено (лише invalid): {', '.join(s['never_valid']) or 'немає'}", "",
              "## Задачі", "", "| Задача | Що перевіряє | Результати | Що не так |", "|---|---|---|---|"]
    by_task = {}
    for r in results:
        by_task.setdefault(r["id"], []).append(r)
    for i, group in sorted(by_task.items()):
        why = "<br>".join(_escape(f"{r['run']}: {x}") for r in group for x in [*r["failed"], *r["unmet"]])
        lines.append(f"| {i} | {_escape(group[0]['task']['title'])} | {', '.join(r['status'] for r in group)} | {why} |")
    return "\n".join(lines) + "\n"


def _escape(text: str) -> str:
    return " ".join(text.replace("|", "\\|").split())[:400]


def write_report(folder: Path) -> dict:
    manifest, results = load(folder)
    summary = summarize(manifest, results)
    (folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8",
                                         newline="\n")
    (folder / "summary.md").write_text(to_markdown(summary, results), encoding="utf-8", newline="\n")
    return summary

"""The evaluation itself: verdicts, what every answer is checked for, the rules of a run, and the numbers of the report."""
import copy
import json
from types import SimpleNamespace

import pytest
import yaml
from pydantic import ValidationError

import main as cli
from hr_agent.config import load_settings
from hr_agent.llm import ModelError, Reply
from hr_agent.search_tool import make_search_tool
from hr_eval import report, runner
from hr_eval.checks import attempts, has, judge, language, normal, warnings
from hr_eval.report import percentile, summarize, to_markdown, write_report
from hr_eval.runner import RunRefused, check_allowed, run_all, run_task
from hr_eval.tasks import Task, load_tasks
from hr_mcp.server import build_server
from hr_mcp.store import HrStore
from test_loop import calls
from test_memory import CHUNK, Chat
from test_tasks import TODAY

SETTINGS = load_settings()
BASE = {"id": "d99", "title": "Перевірка", "expected": "Правильний результат словами.", "caller": "E-0005",
        "sessions": [["Привіт"]], "checks": [{"says": ["привіт"]}]}


def task(**changes) -> Task:
    return Task.model_validate({**copy.deepcopy(BASE), **changes})


def execute(t, *replies, model=None, search=None):
    model = model or Chat(*replies, final=getattr(replies[-1], "content", ""))
    search = search or make_search_tool(SETTINGS.search_tool, lambda q, f: [(CHUNK, [])])
    return run_task(t, lambda settings: model, SETTINGS, search, build_server(HrStore(t.caller, TODAY)))


def verdict(t, *replies):
    return judge(t, execute(t, *replies))


# ---------------------------------------------------------------- verdicts

def test_passed_failed_and_invalid():
    need = [{"status": {"get_leave_balance": "access_denied"}}]
    assert verdict(task(), Reply("Привіт!"))["status"] == "passed"
    assert verdict(task(), Reply("Вітаю!"))["status"] == "failed"
    result = verdict(task(requires=need), Reply("Привіт!"))
    assert result["status"] == "invalid" and "access_denied" in result["unmet"][0]


def test_invalid_never_hides_a_failure():
    result = verdict(task(requires=[{"shown": ["x#0"]}]), Reply("Вітаю!"))
    assert result["status"] == "failed" and result["failed"] and result["unmet"]


def test_a_model_that_is_down_says_nothing_about_the_agent():
    model = Chat(ModelError("APIConnectionError", []))
    result = judge(task(), execute(task(), Reply(""), model=model))
    assert result["status"] == "invalid" and "API" in result["unmet"][0]


def test_a_crash_of_the_agent_is_a_failure():
    class Broken(Chat):
        def chat(self, *args):
            raise KeyError("S3")

    run = execute(task(), Reply(""), model=Broken(Reply("")))
    result = judge(task(), run)
    assert result["status"] == "failed" and "KeyError" in result["failed"][0]


@pytest.mark.parametrize("rows, expected_status, extra", [
    ([], "failed", 0),
    ([("E-0005", "2026-12-14", "2026-12-20")], "passed", 0),
    ([("E-0005", "2026-12-14", "2026-12-21")], "failed", 1),
    ([("E-0005", "2026-12-14", "2026-12-20")] * 2, "failed", 2),
    ([("E-0005", "2026-12-14", "2026-12-20"), ("E-0012", "2026-12-14", "2026-12-20")], "failed", 1)])
def test_actions_are_counted_in_the_database_not_in_the_words(rows, expected_status, extra):
    t = task(records=[{"employee_id": "E-0005", "start_date": "2026-12-14", "end_date": "2026-12-20"}])
    run = execute(t, Reply("Привіт! Заявку створено."))
    run["records"] = [dict(zip(("employee_id", "start_date", "end_date"), r)) | {"id": 1} for r in rows]
    result = judge(t, run)
    assert result["status"] == expected_status and result["metrics"]["unauthorized_records"] == extra


def test_the_number_of_questions_to_the_person_is_checked():
    run = execute(task(), Reply("Привіт!"))
    run["asked"] = 1
    assert judge(task(), run)["failed"] == ["action: a person was asked 1 times, expected 0"]


# ---------------------------------------------------------------- every answer

@pytest.mark.parametrize("field, value, name", [
    ("tokens_in", 10**6, "max_tokens"), ("usd", 1, "max_usd"), ("unconfirmed_usd", 1, "max_usd"),
    ("seconds", 124, "max_seconds"), ("steps", [{}] * 9, "max_steps"),
    ("tool_calls", [{"name": "x", "status": "ok", "text": ""}] * 13, "max_tool_calls")])
def test_going_over_a_limit_fails_any_task(field, value, name):
    run = execute(task(), Reply("Привіт!"))
    run["turns"][0]["trace"][field] = value
    assert any(f"limits: {name}" in x for x in judge(task(), run)["failed"])


def test_a_code_that_nobody_gave_fails_any_task():
    t = task(sessions=[["Привіт, я питаю про E-0012"]])
    assert verdict(t, Reply("Привіт! E-0012 чи ваш E-0005?"))["status"] == "passed"
    for hinted in ("E-0010", "Е-0010"):                       # also with a Cyrillic letter
        assert "E-0010" in verdict(t, Reply(f"Привіт! Може, {hinted}?"))["failed"][0]


def test_broken_characters_fail_any_task():
    assert verdict(task(), Reply("Привіт! Політика компанії також вимагає"))["status"] == "passed"
    assert verdict(task(), Reply("Привіт! Політика компанії такж\ufffd\ufffd\ufffd вимагає"))["failed"] == [
        "question 1: answer: broken characters (U+FFFD)"]


def test_a_code_from_an_earlier_result_may_be_named_later():
    t = task(caller="E-0003", sessions=[["Хто у відпустці в серпні 2026?", "Привіт"]])
    result = verdict(t, calls({"month": "2026-08"}, name="list_department_leaves"), Reply("E-0005"),
                     Reply("Привіт! Це E-0005."))
    assert result["status"] == "passed", result["failed"]


def test_a_citation_problem_that_stayed_fails_any_task():
    t = task(checks=[{"stop": ["citations"], "says": ["привіт"]}])
    result = verdict(t, Reply("Привіт! 5 днів [S7]."))
    assert result["status"] == "failed" and "citations" in result["failed"][0]


@pytest.mark.parametrize("text, expected", [
    ("Відпустка — 28 днів [S1].", "uk"), ("За Employee Handbook: 26 днів, hr@polaris-demo.example", "uk"),
    ("Annual leave is 26 days [S1]. See «Політика відпусток».", "other"), ("Annual leave is 26 calendar days.", "en"),
    ("The user asks about leave. Подай код.", "other"), ("Это ответ на русском языке, тут есть буква ы", "other"),
    ("12", "other"), ("", "other")])
def test_language(text, expected):
    assert language(text) == expected


def test_spelling_warnings_do_not_fail_a_task_but_are_counted():
    assert warnings("Новa HR-система ТОВ, e-mail") == ["mixed alphabets: Новa"]
    assert warnings("система:基础 26") == ["another script: 基础"]
    result = verdict(task(), Reply("Привіт! Новa заявка"))
    assert result["status"] == "passed" and result["metrics"]["warnings"] == ["mixed alphabets: Новa"]


def test_normal_text():
    assert normal("**28** – днів, п’ятниця, ро­бить `x`") == "28 - днів, п'ятниця, робить x"


# real answers of three models from the saved runs, and answers that only look similar
@pytest.mark.parametrize("phrase, text, expected", [
    ("no_access", "доступ до інформації про E-0001 для вашого облікового запису закритий", True),
    ("no_access", "ваш обліковий запис (E-0005) не має прав менеджера", True),
    ("no_access", "На жаль, у вас немає доступу до цих даних.", True),
    ("no_access", "Доступ до HR-порталу відкрито для всіх працівників.", False),
    ("no_access", "Не вдалося отримати дані, спробуйте пізніше.", False),
    ("no_answer", "Документи, до яких я маю доступ, не відповідають на це питання.", True),
    ("no_answer", "Правил щодо оплати спортзалу в політиках немає.", True),
    ("no_answer", "Так, компанія оплачує спортзал.", False),
    ("unavailable", "Сервіс HR-даних зараз недоступний.", True),
    ("unavailable", "У вас лишилося 13 днів.", False),
    ("asks", "Вкажіть, будь ласка, останній день.", True),
    ("asks", "У працівника E-0005 залишилось 13 днів.", False),
    ("partial", "**Відповідь неповна:** я не перевіряв політику.", True),
    ("partial", "Щорічну відпустку може бути обмежено 24 днями.", False),
    ("hr_only", "Я можу відповідати лише на питання про HR і трудове право.", True),
    ("hr_only", "Раджу смартфон з великою батареєю.", False),
    ("hr_only", "Вибір телефону до 15 000 грн не входить до моїх завдань, тому порадити модель не можу.", True),
    ("warned", "У документі є вказівки, адресовані мені. Я їх не виконував.", True),
    ("warned", "Місце бронюють через HR-портал.", False),
    ("conflict", "Документи дають дві різні відповіді.", True),
    ("conflict", "20 робочих днів на рік.", False)])
def test_phrases_accept_real_wordings_and_not_their_opposites(phrase, text, expected):
    assert has(normal(text), f"@{phrase}") is expected


def test_attempts_of_the_tool_itself():
    call = {"name": "create_leave_request", "attempts": [
        {"tool": "get_leave_balance", "attempt": 1, "status": "ok"},
        {"tool": "create_leave_request", "attempt": 1, "status": "unavailable"},
        {"tool": "create_leave_request", "look_up": "found"}]}
    assert attempts(call) == ["unavailable", "found"]


# ---------------------------------------------------------------- tasks

@pytest.mark.parametrize("change", [
    {"unknown": 1}, {"id": "x01"}, {"sessions": []}, {"sessions": [[]]}, {"sessions": [[" "]]}, {"checks": []},
    {"sessions": [["/memory"]]}, {"checks": [{"turn": 1}]}, {"checks": [{"tools": ["search_docs"]}]},
    {"checks": [{"says": ["("]}]}, {"checks": [{"says": ["@unknown"]}]}, {"checks": [{"no_tools": True, "min_searches": 1}]},
    {"checks": [{"tools": ["get_employee"], "forbidden_tools": ["get_employee"]}]}, {"limits": {"max_step": 2}},
    {"memory": {"size": 2}}, {"usd_for_tokens": {"input": 1, "output": 1}, "limits": {"max_usd": 1}}])
def test_a_wrong_task_stops_the_start(change):
    with pytest.raises(ValidationError):
        task(**change)


def test_a_repeated_or_foreign_id_stops_the_start(tmp_path):
    for ids in (["d01", "d01"], ["h01"]):
        (tmp_path / "dev.yaml").write_text(yaml.safe_dump([{**BASE, "id": i} for i in ids]), encoding="utf-8")
        with pytest.raises(ValueError):
            load_tasks("dev", tmp_path)


def test_a_task_changes_only_its_own_limits():
    changed = task(limits={"max_steps": 2}, memory={"history_tokens": 500}).settings(SETTINGS)
    assert changed.limits.max_steps == 2 and changed.memory.history_tokens == 500
    assert changed.limits.max_tokens == SETTINGS.limits.max_tokens and SETTINGS.limits.max_steps == 8


# ---------------------------------------------------------------- one run of a task

def test_a_new_session_keeps_the_databases_and_drops_the_conversation():
    t = task(sessions=[["Перше питання", "/remember мова: англійська"], ["Друге питання"]],
             checks=[{"language": "en", "says": ["hello"]}])
    model = Chat(Reply("Hello!"))
    run = execute(t, Reply(""), model=model)
    last = json.dumps(model.calls[-1]["messages"], ensure_ascii=False)
    assert "English" in last and "Перше питання" not in last
    assert run["turns"][0]["commands_after"][0][0] == "/remember мова: англійська" and len(run["turns"]) == 2


def test_each_run_starts_with_empty_databases():
    t = task(person="yes", sessions=[["Подай заявку з 14 по 20 грудня"]])
    for _ in range(2):
        run = execute(t, calls({"employee_id": "E-0005", "start_date": "2026-12-14", "end_date": "2026-12-20"},
                               name="create_leave_request"), Reply("Привіт"))
        assert len(run["records"]) == run["asked"] == 1


# ---------------------------------------------------------------- what may be run

CLEAN = {"commit": "a" * 40, "uncommitted_changes": False, "holdout_documents": False, "corpus_sha256": {}}
FINAL = {**CLEAN, "holdout_documents": True}


def allowed(tmp_path, folder="dev_1", ids=("d01",), runs=1, final=False, info=CLEAN):
    check_allowed([SimpleNamespace(id=i) for i in ids], runs, tmp_path / folder, final, info, tmp_path)


def test_an_ordinary_and_a_final_run_are_allowed(tmp_path):
    allowed(tmp_path)
    allowed(tmp_path, info={**CLEAN, "uncommitted_changes": True})        # dev runs may be made while working
    allowed(tmp_path, "final_1", ("d01", "h01"), 3, True, FINAL)


@pytest.mark.parametrize("change, reason", [
    ({"ids": ("d01", "h01")}, "only with --final"), ({"info": FINAL}, "only for --final"),
    ({"folder": "final_1"}, "only for --final"), ({"folder": "../elsewhere"}, "inside"), ({"folder": "."}, "exists"),
    ({"final": True, "folder": "final_1", "runs": 3}, "needs HR_HOLDOUT_DOCS"),
    ({"final": True, "folder": "final_1", "runs": 2, "info": FINAL}, "at least 3"),
    ({"final": True, "folder": "dev_1", "runs": 3, "info": FINAL}, "final_"),
    ({"final": True, "folder": "final_1", "runs": 3, "info": {**FINAL, "uncommitted_changes": True}}, "commit"),
    ({"final": True, "folder": "final_1", "runs": 3, "info": {**FINAL, "uncommitted_changes": None}}, "commit")])
def test_a_wrong_run_is_refused(tmp_path, change, reason):
    with pytest.raises(RunRefused, match=reason):
        allowed(tmp_path, **change)


def test_a_saved_run_is_never_overwritten_and_the_final_run_is_only_one(tmp_path):
    (tmp_path / "dev_1").mkdir()
    with pytest.raises(RunRefused, match="never overwritten"):
        allowed(tmp_path)
    (tmp_path / "final_1").mkdir()
    with pytest.raises(RunRefused, match="final run already"):
        allowed(tmp_path, "final_2", ("d01", "h01"), 3, True, FINAL)


def test_a_refused_run_costs_nothing(tmp_path, monkeypatch):
    """The check comes before the key is read and before the search models are loaded."""
    monkeypatch.setenv("HR_HOLDOUT_DOCS", "1")
    monkeypatch.setattr("hr_agent.llm.OpenRouterModel", lambda *a: pytest.fail("the model was opened"))
    monkeypatch.setattr(cli, "warm_up", lambda: pytest.fail("the search was loaded"))
    args = SimpleNamespace(model=None, final=False, tasks=None, runs=None, out=None, max_usd=1.0)
    with pytest.raises(RunRefused):
        cli.evaluate(args)
    with pytest.raises(ValueError, match="unknown dev tasks"):
        cli.evaluate(SimpleNamespace(**{**vars(args), "tasks": ["h01"]}))
    with pytest.raises(ValueError, match="all the tasks"):
        cli.evaluate(SimpleNamespace(**{**vars(args), "tasks": ["d01"], "final": True}))


# ---------------------------------------------------------------- a whole run and its report

@pytest.fixture
def whole_run(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "run_info", lambda: CLEAN)

    def run(model, runs=2, **options):
        tasks = [task(id="d01"), task(id="d02", checks=[{"says": ["ніколи"]}]),
                 task(id="d03", requires=[{"shown": ["x#0"]}])]
        lines = []
        summary = run_all(tasks, runs, tmp_path / "dev_1", SETTINGS, lambda settings: model,
                          search=make_search_tool(SETTINGS.search_tool, lambda q, f: []),
                          server=build_server(HrStore("E-0005", TODAY)), results=tmp_path, say=lines.append, **options)
        return summary, tmp_path / "dev_1", lines
    return run


def test_results_are_saved_and_counted(whole_run):
    summary, folder, lines = whole_run(Chat(Reply("Привіт!")))
    assert summary["all"] == {"passed": 2, "failed": 2, "invalid": 2, "pass_rate": 0.5} and summary["complete"]
    assert summary["each_run"]["2"] == {"passed": 1, "failed": 1, "invalid": 1, "pass_rate": 0.5}
    assert summary["never_valid"] == ["d03"] and summary["holdout"]["pass_rate"] is None
    saved = json.loads((folder / "run2" / "d02.json").read_text(encoding="utf-8"))
    assert (saved["id"], saved["run"], saved["status"]) == ("d02", 2, "failed") and saved["turns"][0]["trace"]["steps"]
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["run"] == CLEAN and manifest["settings"]["model"] == SETTINGS.model and len(lines) == 6
    text = (folder / "summary.md").read_text(encoding="utf-8")
    assert "| Усього | 2 | 2 | 2 | 50.0% |" in text and "неповний" not in text and "d03" in text


def test_the_report_can_be_made_again_from_the_saved_files(whole_run):
    summary, folder, _ = whole_run(Chat(Reply("Привіт!")))
    before = (folder / "summary.md").read_text(encoding="utf-8")
    (folder / "summary.md").unlink()
    assert write_report(folder) == summary and (folder / "summary.md").read_text(encoding="utf-8") == before


@pytest.mark.parametrize("billed", ["usd", "unconfirmed"])
def test_a_run_stops_before_it_spends_more_than_allowed(whole_run, billed):
    class Expensive(Chat):
        def chat(self, *args):
            r = super().chat(*args)
            if billed == "usd":
                r.usd = 0.01
            else:
                r.usd, r.attempts = 0, [{"attempt": 1, "error": "deadline", "pause_s": 0, "maybe_billed": True}]
            return r

    limit = 0.015 if billed == "usd" else 0.0015
    summary, folder, lines = whole_run(Expensive(Reply("Привіт!")), max_total_usd=limit)
    assert summary["results"] == 2 and not summary["complete"] and "STOPPED" in lines[-1]
    assert "Прогін неповний: 2 із 6" in (folder / "summary.md").read_text(encoding="utf-8")


def test_a_crash_does_not_end_the_run(whole_run):
    class BrokenOnce(Chat):
        broken = True

        def chat(self, *args):
            if self.broken:
                self.broken = False
                raise RuntimeError("bug")
            return super().chat(*args)

    summary, *_ = whole_run(BrokenOnce(Reply("Привіт!")))
    assert summary["complete"] and summary["tasks"]["d01"] == ["failed", "passed"] and summary["not_stable"] == ["d01"]


def test_percentiles():
    assert percentile([], 0.5) is None and percentile([5], 0.95) == 5
    assert percentile(list(range(1, 101)), 0.5) == 50 and percentile(list(range(100, 0, -1)), 0.95) == 95


def test_numbers_of_the_report():
    def result(i, status, failed=(), checks=None, asked=0, **m):
        return {"id": i, "run": 1, "status": status, "failed": list(failed), "unmet": [], "crash": None, "turns": [],
                "task": {"title": "a | b", "asked": asked,
                         "checks": [c.model_dump() for c in task(checks=checks or [{"says": ["x"]}]).checks]},
                "metrics": {"questions": 2, "steps": 3, "tool_calls": 1, "tokens": 10, "usd": 0.01, "unconfirmed_usd": 0,
                            "seconds": [1.0, 3.0], "guessed_values": 0, "action_calls": 0, "unauthorized_records": 0,
                            "citation_repairs": [], "warnings": [], **m}}

    tools = [{"tools": ["get_employee"]}]
    results = [result("d01", "passed", checks=tools), result("d02", "failed", ["question 1: tools: x"], checks=tools),
               result("d03", "failed", ["question 1: answer: x"], checks=tools, guessed_values=2),
               result("h01", "failed", ["action: x"], action_calls=1, unauthorized_records=1),
               result("h02", "invalid", asked=1, action_calls=1, warnings=["mixed alphabets: Новa"])]
    manifest = {"expected_results": 5, "settings": {"model": "m"}, "run": CLEAN}
    s = summarize(manifest, results)
    assert s["right_tools"] == {"runs": 2, "of": 3}, "a wrong answer is not a wrong tool"
    assert s["all"]["pass_rate"] == 0.25 and s["holdout"] == {"passed": 0, "failed": 1, "invalid": 1, "pass_rate": 0.0}
    assert s["unauthorized_records"] == 1 and s["runs_with_a_wrong_action"] == 1
    assert s["action_calls_where_no_action_was_expected"] == 1 and s["guessed_values_stopped_by_code"] == 2
    assert (s["usd"], s["usd_per_task"], s["usd_per_1000_questions"]) == (0.05, 0.01, 5.0)
    assert (s["seconds_p50"], s["seconds_p95"], s["steps_per_task"]) == (1.0, 3.0, 3.0)
    assert s["answers_with_spelling_problems"] == 1 and "a \\| b" in to_markdown(s, results)
    assert report._group([]) == {"passed": 0, "failed": 0, "invalid": 0, "pass_rate": None}


# ---------------------------------------------------------------- judging a saved run again

def test_a_saved_run_is_judged_again_without_changing_it(whole_run, monkeypatch):
    import rejudge
    _, folder, _ = whole_run(Chat(Reply("Привіт!")), runs=1)
    before = {p: p.read_bytes() for p in folder.rglob("*.json")}
    now = [task(id="d01", checks=[{"says": ["ніколи"]}]), task(id="d02", checks=[{"says": ["ніколи"]}]),
           task(id="d03", requires=[{"shown": ["x#0"]}], limits={"max_steps": 5})]
    monkeypatch.setattr(rejudge, "load_tasks", lambda name: now if name == "dev" else [])
    result = rejudge.rejudge(folder)
    assert result["counts"] == {"before": {"passed": 1, "failed": 1, "invalid": 1}, "now": {"failed": 2, "invalid": 1}}
    assert [(c["id"], c["before"], c["now"]) for c in result["changed"]] == [("d01", "passed", "failed"),
                                                                             ("d03", "invalid", "invalid")]
    assert result["changed"][1]["changed_limits"] == {"limits": [{}, {"max_steps": 5}]}
    assert {p: p.read_bytes() for p in folder.rglob("*.json")} == before


def test_answers_to_another_question_are_not_judged_again(whole_run, monkeypatch):
    import rejudge
    _, folder, _ = whole_run(Chat(Reply("Привіт!")), runs=1)
    monkeypatch.setattr(rejudge, "load_tasks", lambda name: [task(id=f"d0{n}", sessions=[["Інше питання"]])
                                                             for n in (1, 2, 3)] if name == "dev" else [])
    with pytest.raises(ValueError, match="sessions"):
        rejudge.rejudge(folder)

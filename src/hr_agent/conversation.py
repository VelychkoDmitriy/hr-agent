"""A conversation of one signed-in user: short-term memory, and the commands that write to the long-term one.

Short-term memory is kept only while the program runs: the last questions and answers word for word, and a summary of
the older ones. Two rules keep it safe:
- source ids are not reused in a conversation. Otherwise "S1" of an old answer would be another passage in the next
  request, and the citation check would accept it. (Names instead of ids did not work: the model copied them into new
  answers, where the check could not see them.) Only the text to summarize has names, because the ids do not stay;
- the summary is written by a model, so it is not the user's words: a code or a date from it cannot become an argument
  of a tool (see provenance.py).
"""
import re
from dataclasses import dataclass, field

from .citations import BRACKETS, SOURCE_ID, cited
from .loop import TOKENS_PER_CHAR, Agent, AgentResult, Memory, whole_sentences
from .memory import MemoryRefused, MemoryStore, memory_text

HELP = """Команди:
  /remember мова: англійська      мова відповідей (українська або англійська)
  /remember стиль: коротко        коротко, дуже коротко, докладно, списком або простими словами
  /good                           остання відповідь добра
  /bad <що не так>                зауваження до останньої відповіді
  /fix <як правильно>             виправлення: агент перевірить його за документами
  /memory                         що збережено і до якого дня
  /forget <номер> | /forget все   видалити запис або всю довгу пам'ять
  /new                            почати нову розмову
  /exit                           вийти"""

HR_DATA = ("Не збережено: у цій розмові були кадрові дані, а в пам'ять вони не потрапляють. Помилку в кадрових даних "
           "виправляє HR. Щоб залишити відгук про документи, почніть нову розмову (/new) і поставте питання ще раз.")
QUESTION_CHARS = 250               # of one old question, if the code makes the summary
KINDS = {"language": "мова", "style": "стиль", "good": "добра відповідь", "bad": "зауваження", "fix": "виправлення"}


@dataclass
class Turn:
    question: str
    answer: str
    sources: dict[str, str] = field(default_factory=dict)          # cited id -> the name of the document
    details: dict = field(default_factory=dict)          # for feedback: what the answer was built from, not its text

    def text(self) -> str:
        """For the summary."""
        return f"User: {self.question}\nAssistant: {name_sources(self.answer, self.sources)}"

    def documents(self) -> str:
        return "\n".join(f"{i}: {name}" for i, name in self.sources.items())

    def size(self) -> int:
        return tokens(self.question + self.answer + self.documents())


@dataclass
class Output:
    text: str
    result: AgentResult | None = None          # only for a question
    done: bool = False


def source_name(s: dict) -> str:
    return f"{s['title']}, {(s['section'] or '').split(' > ')[-1]}, {s['version']}"


def name_sources(answer: str, names: dict[str, str]) -> str:
    return BRACKETS.sub(lambda part: SOURCE_ID.sub(lambda m: names.get(m.group(), "невідоме джерело"), part.group()),
                        answer)


def tokens(text: str) -> int:
    return int(len(text) * TOKENS_PER_CHAR) + 1


class Conversation:
    def __init__(self, agent: Agent, store: MemoryStore):
        self.agent, self.store = agent, store
        self.user = agent.session["caller_id"]
        self.limits = agent.settings.memory
        self.new()

    def new(self) -> None:
        self.turns: list[Turn] = []
        self.summary = ""
        self.last: Turn | None = None
        self.next_source = 1
        self.hr_data = False          # an HR tool was called in this conversation

    def handle(self, text: str) -> Output:
        """One message of the person. The only way to a command: what a model or a document says never comes here."""
        text = text.strip()
        if text.startswith("/"):
            return self._command(text)
        if not text:
            return Output(HELP)
        result = self.ask(text)
        return Output(result.answer, result)

    # ---------------------------------------------------------------- a question

    def ask(self, question: str) -> AgentResult:
        older, recent = self._split()
        long_term = memory_text(self.store.records(self.user), int(self.limits.long_term_tokens / TOKENS_PER_CHAR))
        summary, to_summarize, fallback = self.summary, "", ""
        if older:
            text = ([f"Earlier summary: {self.summary}"] if self.summary else []) + [t.text() for t in older]
            summary, to_summarize, fallback = "", "\n\n".join(text), self._fallback(older)
        memory = Memory(long_term, summary, to_summarize, fallback,
                        "\n".join(filter(None, (t.documents() for t in recent))), self.next_source)
        history = [m for t in recent for m in ({"role": "user", "content": t.question},
                                               {"role": "assistant", "content": t.answer})]
        result = self.agent.run(question, history, memory)
        if older:                                  # even if the request failed later, the summary is already made
            self.turns, self.summary = recent, result.summary
        self.hr_data = self.hr_data or any(self._is_hr_data(c["name"]) for c in result.tool_calls)
        self.next_source = max([self.next_source, *(int(i[1:]) + 1 for i in result.sources)])
        self.last = None
        if result.status != "error":
            used = cited(result.answer)
            self.last = Turn(question, result.answer, {i: source_name(s) for i, s in result.sources.items() if i in used}, {
                "model": result.meta["model"], "system_prompt": result.meta["system_prompt"], "stop": result.stop,
                "tools": [c["name"] for c in result.tool_calls],
                "chunks": [s["chunk_id"] for s in result.sources.values()]})
            self.turns.append(self.last)
        return result

    def _fallback(self, older: list[Turn]) -> str:
        """Without the model: what the user asked, newest first, in half of the place, then the old summary. A long
        question is cut and says so: it must not push out everything else."""
        room = int(self.limits.summary_tokens / TOKENS_PER_CHAR)
        lines, used = [], 0
        for turn in reversed(older):
            q = " ".join(turn.question.split())
            line = "The user wrote: " + (q if len(q) <= QUESTION_CHARS else q[:QUESTION_CHARS] + "... (cut)")
            used += len(line) + 1
            if used > room // 2:
                break
            lines.insert(0, line)
        old = whole_sentences(self.summary, room - sum(len(x) + 1 for x in lines))
        return "\n".join(filter(None, [old, *lines]))

    def _is_hr_data(self, name: str) -> bool:
        tool = self.agent.tools.get(name)
        return tool is not None and tool.personal_data

    def _split(self) -> tuple[list[Turn], list[Turn]]:
        """(to summarize, to keep word for word). Nothing is summarized while everything fits."""
        size = tokens(self.summary) + sum(t.size() for t in self.turns)
        if size <= self.limits.history_tokens:
            return [], list(self.turns)
        recent, used = [], 0
        for turn in reversed(self.turns):
            used += turn.size()
            # the last turn stays if it can: "and for the next year?" makes no sense without it
            if used > (self.limits.keep_tokens if recent else self.limits.history_tokens - self.limits.summary_tokens):
                break
            recent.insert(0, turn)
        return self.turns[:len(self.turns) - len(recent)], recent

    # ---------------------------------------------------------------- commands

    def _command(self, text: str) -> Output:
        name, _, rest = text.partition(" ")
        rest = rest.strip()
        try:
            match name.lower():
                case "/remember":
                    return Output(self._remember(rest))
                case "/good" | "/bad" | "/fix":
                    return Output(self._feedback(name.lower()[1:], rest))
                case "/memory":
                    return Output(self._list())
                case "/forget":
                    return Output(self._forget(rest))
                case "/new":
                    self.new()
                    return Output("Нову розмову розпочато. Довгу пам'ять не змінено.")
                case "/exit":
                    return Output("До побачення!", done=True)
        except MemoryRefused as e:
            return Output(f"Не збережено: {e}.")
        return Output(HELP)                        # an unknown command is not sent to the model

    def _remember(self, rest: str) -> str:
        key, colon, value = rest.partition(":")
        kind = {"мова": "language", "language": "language", "стиль": "style", "style": "style"}.get(key.strip().lower())
        if not colon or not kind:
            return ("Не збережено: запам'ятати можна лише мову і стиль відповідей, наприклад "
                    "«/remember мова: англійська».")
        self.store.save_preference(self.user, kind, value)
        return f"Збережено на {self.limits.preference_days} днів. Попереднє побажання цього типу замінено."

    def _feedback(self, kind: str, text: str) -> str:
        if self.last is None:
            return "Немає відповіді, яку можна оцінити. Спершу поставте питання."
        if kind != "good" and not text:
            return f"Додайте текст: «/{kind} …»."
        if self.hr_data:
            return HR_DATA
        self.store.save_feedback(self.user, kind, self.last.question, text if kind != "good" else "",
                                 self.last.details)
        saved = f"Збережено на {self.limits.feedback_days} днів."
        return {"good": f"{saved} Це лише оцінка: на відповіді вона не впливає.",
                "bad": f"{saved} Агент урахує зауваження в наступних відповідях.",
                "fix": f"{saved} Агент перевірить це за документами. Якщо вони кажуть інакше, відповість за ними."}[kind]

    def _list(self) -> str:
        records = self.store.records(self.user)
        if not records:
            return "Довга пам'ять порожня."
        return "\n".join(f"  {r.id}. {KINDS[r.kind]}: {r.text or '—'}" + (f" (питання: {r.question})" if r.question else "")
                         + f", до {r.expires_at[:10]}" for r in records)

    def _forget(self, rest: str) -> str:
        if rest.lower() in ("все", "всі", "усе", "all"):
            count = self.store.forget(self.user)
        elif rest.isascii() and rest.isdigit():
            count = self.store.forget(self.user, int(rest))
        else:
            return "Вкажіть номер запису з /memory або «/forget все»."
        # the summary and the old answers may still hold what was just forgotten
        self.new()
        return (f"Видалено записів: {count}. Також розпочато нову розмову. На цьому комп'ютері в папці runtime "
                "залишаються trace, кеш пошуку, журнал HR-сервера і заявки.")

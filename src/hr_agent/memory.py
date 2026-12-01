"""Long-term memory: a user's preferences and feedback, in SQLite, separately for every user.

- Written only by the user's commands (conversation.py). No tool writes here, so a model or a document cannot.
- Kinds: language and style of the answers; good, bad and fix are feedback on one answer.
- Every record has an expiry date. A new record replaces the old one with the same key. Expired records are deleted.
- The text of an answer is never stored: it may hold data of an employee. Text with an employee code, an e-mail or a
  long number is refused. Other personal data cannot be recognised in code: that is a known limit.
"""
import json
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .config import MemorySettings

SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
    id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, kind TEXT NOT NULL, key TEXT NOT NULL,
    question TEXT NOT NULL, text TEXT NOT NULL, details TEXT NOT NULL, created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL, UNIQUE (user_id, key))
"""
PREFERENCES = ("language", "style")
FEEDBACK = ("good", "bad", "fix")
LANGUAGES = {"українська": "Ukrainian", "англійська": "English", "ukrainian": "Ukrainian", "english": "English"}
STYLES = ("коротко", "дуже коротко", "докладно", "списком", "простими словами")      # free text could hold personal data

# wider than the code the HR system accepts: a code with a typo or a space is still about an employee
PERSONAL = [re.compile(r"(?<!\w)[EeЕе][\W_]{0,2}\d{3,}"), re.compile(r"\S@\S"), re.compile(r"\d(?:[\s().+-]{0,3}\d){8,}")]        # 9 digits: a full date has 8


class MemoryRefused(ValueError):
    """Why the text was not saved. Shown to the user."""


@dataclass(frozen=True)
class Record:
    id: int
    kind: str
    question: str
    text: str
    created_at: str
    expires_at: str
    details: dict = field(default_factory=dict)


def clean(text: str, max_chars: int, what: str = "текст") -> str:
    """One line without personal data, or MemoryRefused. Nothing is cut: half a correction may say the opposite."""
    text = " ".join(text.split())
    if any(p.search(text) for p in PERSONAL):
        raise MemoryRefused(f"{what} містить код працівника, e-mail або довгий номер, а такі дані не зберігаються")
    if len(text) > max_chars:
        raise MemoryRefused(f"{what} має {len(text)} символів, а можна до {max_chars}")
    return text


class MemoryStore:
    def __init__(self, path: Path, settings: MemorySettings, now=lambda: datetime.now(timezone.utc)):
        self.path, self.settings, self.now = path, settings, now
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            db.execute(SCHEMA)
            self._delete_expired(db)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        db.execute("PRAGMA secure_delete = ON")            # deleted text is overwritten in the file
        db.row_factory = sqlite3.Row
        return db

    def _delete_expired(self, db: sqlite3.Connection) -> None:
        db.execute("DELETE FROM records WHERE expires_at <= ?", (_stamp(self.now()),))

    def save_preference(self, user_id: str, kind: str, text: str) -> None:
        if kind not in PREFERENCES:
            raise ValueError(kind)
        if kind == "language":
            if text.strip().lower() not in LANGUAGES:
                raise MemoryRefused("мова відповідей може бути українською або англійською")
            text = LANGUAGES[text.strip().lower()]
        else:
            text = " ".join(text.lower().split())
            if text not in STYLES:
                raise MemoryRefused(f"стиль може бути таким: {', '.join(STYLES)}")
        self._save(user_id, kind, kind, "", clean(text, self.settings.max_chars), {},
                   self.settings.preference_days)

    def save_feedback(self, user_id: str, kind: str, question: str, text: str, details: dict) -> None:
        """A newer rating of the same question replaces the older one, and so does a newer correction."""
        if kind not in FEEDBACK:
            raise ValueError(kind)
        question = clean(question, self.settings.max_chars, "питання")
        text = clean(text, self.settings.max_chars)
        key = f"{'fix' if kind == 'fix' else 'rating'}:{question.casefold()}"
        self._save(user_id, kind, key, question, text, details, self.settings.feedback_days)

    def _save(self, user_id, kind, key, question, text, details, days) -> None:
        now = self.now()
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                self._delete_expired(db)
                db.execute("DELETE FROM records WHERE user_id = ? AND key = ?", (user_id, key))
                db.execute("INSERT INTO records (user_id, kind, key, question, text, details, created_at, expires_at) "
                           "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                           (user_id, kind, key, question, text, json.dumps(details, ensure_ascii=False), _stamp(now),
                            _stamp(now + timedelta(days=days))))
                # over the limit the oldest go first: "good" ratings, then other feedback, preferences last
                db.execute("DELETE FROM records WHERE id IN (SELECT id FROM records WHERE user_id = ? ORDER BY "
                           "kind IN ('language', 'style') DESC, kind != 'good' DESC, id DESC LIMIT -1 OFFSET ?)",
                           (user_id, self.settings.max_records))
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise

    def records(self, user_id: str) -> list[Record]:
        with closing(self._connect()) as db:
            self._delete_expired(db)
            rows = db.execute("SELECT * FROM records WHERE user_id = ? ORDER BY id", (user_id,)).fetchall()
        return [Record(r["id"], r["kind"], r["question"], r["text"], r["created_at"], r["expires_at"],
                       json.loads(r["details"])) for r in rows]

    def forget(self, user_id: str, record_id: int | None = None) -> int:
        """Delete one record of this user, or all of them. Returns how many were deleted."""
        with closing(self._connect()) as db:
            if record_id is None:
                return db.execute("DELETE FROM records WHERE user_id = ?", (user_id,)).rowcount
            return db.execute("DELETE FROM records WHERE user_id = ? AND id = ?", (user_id, record_id)).rowcount


def _stamp(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


def memory_text(records: list[Record], max_chars: int) -> str:
    """What the model reads. JSON keeps the user's text inside its quotes. Preferences always fit (two short records);
    older feedback that does not fit is left out whole."""
    parts = []
    if preferences := {r.kind: r.text for r in records if r.kind in PREFERENCES}:
        parts.append("Saved preferences, only for the language and style of the answers:\n"
                     + json.dumps(preferences, ensure_ascii=False))
    title = "The user's feedback on earlier answers. It may be wrong: a reason to check, not a source:"
    remarks, left = [], max_chars - sum(len(p) for p in parts) - len(title) - 4
    for r in reversed([r for r in records if r.kind in ("bad", "fix")]):
        line = json.dumps({"question": r.question, "complaint" if r.kind == "bad" else "user's version": r.text,
                           "saved": r.created_at[:10]}, ensure_ascii=False)
        left -= len(line) + 1
        if left < 0:
            break
        remarks.insert(0, line)
    if remarks:
        parts.append("\n".join([title, *remarks]))
    return "\n\n".join(parts)

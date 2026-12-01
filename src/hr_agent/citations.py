"""Checks of the citations in an answer, in code.

- Every cited source_id was shown to the model in this request.
- If two documents of one group are both marked as current, an answer that cites one of them cites the other too.
- If passages were shown and the answer cites none, the model is asked once to add the citations (see loop.py). It may
  answer that no fact comes from the passages, for example when they do not answer the question. A partial or cut
  answer is not sent back and gets a warning.

Not checked: that the source really says what the sentence says. People read the answers for that.
"""
import re

BRACKETS = re.compile(r"\[[^\[\]]*\]|\([^()]*\)")
# also with a Cyrillic or a small letter: such an id is never one of ours, so it is found and has to be corrected
SOURCE_ID = re.compile(r"(?<!\w)[SsСс]\d+(?!\w)")


def cited(answer: str) -> set[str]:
    return {x for part in BRACKETS.findall(answer) for x in SOURCE_ID.findall(part)}


def citation_problems(answer: str, shown: dict[str, dict]) -> dict:
    """{} if all is well, else {"unknown": [ids], "missing_versions": {cited id: [ids that must be cited with it]}}."""
    ids, found = cited(answer), {}
    if unknown := sorted(ids - set(shown)):
        found["unknown"] = unknown
    missing = {i: gone for i in sorted(ids & set(shown))
               if (gone := [v for v in shown[i].get("other_versions", []) if v in shown and v not in ids])}
    if missing:
        found["missing_versions"] = missing
    return found


def repair_note(found: dict) -> str:
    """What the model is asked to correct. It has the passages above, so no tool is needed."""
    lines = ["[System note, not from the user] A check of your last answer found problems with its citations:"]
    if "unknown" in found:
        lines.append(f"- {', '.join(found['unknown'])}: you did not receive these sources for this question. Cite "
                     "the source that states the fact; if none does, remove the fact.")
    if "uncited" in found:
        lines.append("- There is no source_id, although you received passages. A document name is not a citation: put "
                     "the source_id, such as [S1], after every fact from a passage. If no fact comes from the "
                     "passages, write the same answer again.")
    for source_id, others in found.get("missing_versions", {}).items():
        lines.append(f"- {source_id} has another version that is also marked as current: {', '.join(others)}. Give "
                     "both rules with their edition dates, cite both, say that they conflict, and suggest asking HR.")
    return "\n".join([*lines, "Write the whole corrected answer in the same language as that answer. Keep the other "
                              "facts and citations. Do not mention this check."])


def warning(found: dict, shown: dict[str, dict]) -> str:
    """Added to the answer if it could not be corrected. Built only from the ids and the metadata of the documents."""
    lines = ["Увага: автоматична перевірка джерел знайшла проблему."]
    if "unknown" in found:
        lines.append(f"Джерел {', '.join(found['unknown'])} серед знайдених немає: не покладайтеся на твердження з "
                     "цими посиланнями.")
    if "uncited" in found:
        lines.append("У відповіді немає посилань на знайдені джерела: перевірте її, перш ніж на неї покладатися.")
    for source_id, others in found.get("missing_versions", {}).items():
        versions = ", ".join(f"редакція {shown[i]['version']} [{i}]" if i in shown else f"[{i}]"
                             for i in [source_id, *others])
        lines.append(f"Документ «{shown[source_id]['title']}» має кілька версій із позначкою «чинна»: {versions}. "
                     "Відповідь враховує не всі. Уточніть у HR, яка з них діє.")
    return "\n".join(lines)

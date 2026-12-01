"""Build data/corpus/added.jsonl from data/added/*.md and embed the new passages: one passage per "## " section.

    python scripts/add_documents.py

These documents were written for this homework: two versions of one rule, both marked current, and a page with a
prompt injection. They are kept apart from the corpus imported from block 2, so the search can be checked without them.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from hr_agent.search import PROCESSED, Index  # noqa: E402


def sha256(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()


def passages(path: Path) -> list[dict]:
    _, meta, text = path.read_text(encoding="utf-8").split("---\n", 2)
    meta, text = yaml.safe_load(meta), text.strip()
    preamble, *parts = re.split(r"(?m)^(?=## )", text)
    parts[0] = preamble + parts[0]                           # the title and the date, as in block 2
    rows = []
    for n, part in enumerate(parts):
        part = part.strip()
        section = re.search(r"(?m)^## (.+)$", part).group(1)
        rows.append({"chunk_id": f"{path.stem}#{n}", "doc_id": path.stem, "title": meta["title"], "section": section,
                     "header": f"{meta['title']} > {section}", "text": part, "lang": meta["lang"],
                     "doc_type": meta["doc_type"], "format": "md", "version": meta["version"],
                     "version_group": meta["version_group"], "is_current": meta["is_current"],
                     "source": f"data/added/{path.name}", "doc_hash": sha256(text), "chunk_hash": sha256(part),
                     "chunk_index": n})
    return rows


def main() -> None:
    rows = [r for path in sorted((ROOT / "data/added").glob("*.md")) for r in passages(path)]
    (PROCESSED / "added.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                           encoding="utf-8", newline="\n")
    print(f"{len(rows)} passages of {len({r['doc_id'] for r in rows})} documents; {len(Index().chunks)} in the index")


if __name__ == "__main__":
    main()

"""Build data/corpus/added.jsonl from data/added/*.md and holdout.jsonl from data/added/holdout/*.md, one passage per
"## " section, and embed the new passages.

    python scripts/add_documents.py

These documents were written for this homework: two versions of one rule, both marked current, and a page with a
prompt injection. They are kept apart from the corpus imported from block 2, so the search can be checked without them.
The holdout documents are in the index only with HR_HOLDOUT_DOCS=1, for the final run: an unrelated question may find
any document, so not asking about them is not enough.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from hr_agent.search import PROCESSED, Index, corpus_files  # noqa: E402

FOLDERS = {"added.jsonl": "data/added", "holdout.jsonl": "data/added/holdout"}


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
                     "source": path.relative_to(ROOT).as_posix(), "doc_hash": sha256(text), "chunk_hash": sha256(part),
                     "chunk_index": n})
    return rows


def build(folder: str) -> list[dict]:
    return [r for path in sorted((ROOT / folder).glob("*.md")) for r in passages(path)]


def main() -> None:
    for name, folder in FOLDERS.items():
        rows = build(folder)
        (PROCESSED / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                      encoding="utf-8", newline="\n")
        print(f"{name}: {len(rows)} passages of {len({r['doc_id'] for r in rows})} documents")
    print(f"{len(Index(corpus_files(holdout=True)).chunks)} in the index with holdout, "
          f"{len(Index(corpus_files(holdout=False)).chunks)} without")


if __name__ == "__main__":
    main()

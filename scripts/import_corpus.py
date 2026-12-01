"""One-off import of the block 2 corpus (hr-rag) into this repository.

    python scripts/import_corpus.py ../hr-rag

Left out on purpose:
- natlex_*: unofficial translations, we have not checked the right to redistribute their text;
- hrafik_vidpustok_2026: leave data of every employee. In the search index it would be a way around the 403 of the
  MCP server, so personal leave data is available only through that server.
Vectors are keyed by the sha1 of the passage text, so the remaining chunks need no new embeddings.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from hr_agent.search import passage  # noqa: E402

EXCLUDED = {"natlex_kzpp_en", "natlex_employment_en", "hrafik_vidpustok_2026"}
VECTORS = "emb_structure_multilingual-e5-large.npz"


def main() -> None:
    src = Path(sys.argv[1])
    rows = [json.loads(x) for x in (src / "data/processed/chunks.jsonl").open(encoding="utf-8")]
    kept = [r for r in rows if r["doc_id"] not in EXCLUDED]
    out = ROOT / "data/corpus/chunks.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8", newline="\n")
    vectors = np.load(src / "data/index" / VECTORS)
    keys = {hashlib.sha1(passage(r).encode("utf-8")).hexdigest() for r in kept}
    missing = keys - set(vectors.files)
    np.savez_compressed(ROOT / "data/index" / VECTORS, **{k: vectors[k] for k in sorted(keys - missing)})
    print(f"chunks {len(rows)} -> {len(kept)}, documents {len({r['doc_id'] for r in kept})}, "
          f"vectors {len(keys) - len(missing)}, missing {len(missing)}")


if __name__ == "__main__":
    main()

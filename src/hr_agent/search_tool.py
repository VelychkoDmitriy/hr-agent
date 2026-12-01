"""search_documents: the block 2 search (hybrid + reranker) as an agent tool. The model decides when to call it.

If another document of the same version group is also marked as current, its passage on the same subject is added next
to the found one, whatever its score: the user must see the conflict, not the version that happened to rank higher.
"""
import json
import threading
from collections.abc import Callable

import yaml
from pydantic import BaseModel, ConfigDict, Field

from .config import PROMPTS
from .tools import RequestContext, Tool, local_tool

TOP_K = 5
MAX_PASSAGES = 2 * TOP_K        # with the other versions
MAX_CHARS = 7500                # JSON of all passages, below max_result_chars. Passages are never cut: the end of a
                                # law article often holds the exception. The least relevant are left out whole.
TIMEOUT_S = 45                  # the reranker takes 12-16 s on a CPU without its cache


class Passage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_id: str = Field(pattern=r"^S\d+$")
    document: str = Field(min_length=1)
    section: str
    edition: str = Field(min_length=1)
    is_current: bool
    other_current_versions: list[str]        # source_ids of passages from other documents that are also current
    text: str = Field(min_length=1)


class Passages(BaseModel):
    model_config = ConfigDict(extra="forbid")
    passages: list[Passage] = Field(max_length=MAX_PASSAGES)
    left_out: int = Field(ge=0)


Found = list[tuple[dict, list[dict]]]        # (chunk, its other current versions), best first


def make_search_tool(version: str, search: Callable[[str, dict | None], Found] | None = None) -> Tool:
    """`search(query, filters)`: tests pass a fake one; by default it is the real index."""
    spec = yaml.safe_load((PROMPTS / "tools" / f"search_documents_{version}.yaml").read_text(encoding="utf-8"))
    find = search or _real_search

    class SearchArgs(BaseModel):
        model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
        query: str = Field(min_length=3, max_length=300, description=spec["params"]["query"])
        include_outdated: bool = Field(default=False, description=spec["params"]["include_outdated"])

    def run(args: dict, ctx: RequestContext) -> dict:
        found = find(args["query"], None if args["include_outdated"] else {"is_current": True})[:TOP_K]
        shown, versions, used = {}, {}, 0
        for chunk, others in found:                    # a passage is never shown without its other versions
            new = [c for c in (chunk, *others) if c["chunk_id"] not in shown]
            size = sum(len(json.dumps(_passage(c, "S000", ["S000"] * len(others)), ensure_ascii=False)) + 2 for c in new)
            if shown and new and used + size > MAX_CHARS:
                break                                  # only shown passages get a source_id and can be cited
            shown |= {c["chunk_id"]: c for c in new}
            used += size
            for other in others:
                versions.setdefault(chunk["chunk_id"], set()).add(other["chunk_id"])
                versions.setdefault(other["chunk_id"], set()).add(chunk["chunk_id"])
        ids = {chunk_id: _source_id(c, ctx) for chunk_id, c in shown.items()}
        for chunk_id, linked in versions.items():
            source = ctx.sources[ids[chunk_id]]
            source["other_versions"] = sorted({*source["other_versions"], *(ids[x] for x in linked)})
        return {"passages": [_passage(c, ids[i], ctx.sources[ids[i]]["other_versions"]) for i, c in shown.items()],
                "left_out": sum(c["chunk_id"] not in shown for c, _ in found)}

    return local_tool("search_documents", spec["description"], spec["version"], SearchArgs, Passages, run, TIMEOUT_S,
                      sources={"query": "free", "include_outdated": "free"}, personal_data=False)


def _passage(chunk: dict, source_id: str, other_versions: list[str]) -> dict:
    return {"source_id": source_id, "document": chunk["title"], "section": chunk.get("section") or "",
            "edition": chunk["version"], "is_current": chunk["is_current"],
            "other_current_versions": other_versions, "text": chunk["text"].strip()}


def _source_id(chunk: dict, ctx: RequestContext) -> str:
    """The same passage keeps its id when another search of the request finds it again."""
    for source_id, known in ctx.sources.items():
        if known["chunk_id"] == chunk["chunk_id"]:
            return source_id
    source_id = f"S{ctx.first_source + len(ctx.sources)}"
    ctx.sources[source_id] = {k: chunk.get(k) for k in ("chunk_id", "doc_id", "title", "section", "version",
                                                        "is_current", "source")}
    ctx.sources[source_id]["other_versions"] = []
    return source_id


# The index is not thread-safe, and a timed-out search may still be running in its abandoned thread.
_lock = threading.Lock()
_index = None


def _real_search(query: str, filters: dict | None) -> Found:
    with _lock:
        index = load_index()
        return [(hit.chunk, index.other_versions(query, hit.chunk)) for hit in index.agent_search(query, TOP_K, filters)]


def load_index():
    global _index
    if _index is None:
        from .search import Index
        _index = Index()
    return _index


def warm_up() -> None:
    """Load the index and both models before the first question, so that loading does not count as a slow search."""
    with _lock:
        load_index().agent_search("щорічна відпустка", 1, {"is_current": True})
        from .search import embedder, reranker
        embedder(), reranker()

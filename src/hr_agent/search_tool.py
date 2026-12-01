"""search_documents: the block 2 search (hybrid + reranker) as an agent tool. The model decides when to call it."""
import json
import threading
from collections.abc import Callable

import yaml
from pydantic import BaseModel, ConfigDict, Field

from .config import PROMPTS
from .tools import RequestContext, Tool, local_tool

TOP_K = 5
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
    text: str = Field(min_length=1)


class Passages(BaseModel):
    model_config = ConfigDict(extra="forbid")
    passages: list[Passage] = Field(max_length=TOP_K)
    left_out: int = Field(ge=0)


def make_search_tool(version: str, search: Callable[[str, dict | None], list[dict]] | None = None) -> Tool:
    """`search(query, filters)` returns chunks, best first. Tests pass a fake one; by default it is the real index."""
    spec = yaml.safe_load((PROMPTS / "tools" / f"search_documents_{version}.yaml").read_text(encoding="utf-8"))
    find = search or _real_search

    class SearchArgs(BaseModel):
        model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
        query: str = Field(min_length=3, max_length=300, description=spec["params"]["query"])
        include_outdated: bool = Field(default=False, description=spec["params"]["include_outdated"])

    def run(args: dict, ctx: RequestContext) -> dict:
        chunks = find(args["query"], None if args["include_outdated"] else {"is_current": True})
        passages, used = [], 0
        for chunk in chunks[:TOP_K]:
            size = len(json.dumps(_passage(chunk, "S00"), ensure_ascii=False)) + 2
            if passages and used + size > MAX_CHARS:
                break                                  # only shown passages get a source_id and can be cited
            passages.append(_passage(chunk, _source_id(chunk, ctx)))
            used += size
        return {"passages": passages, "left_out": len(chunks[:TOP_K]) - len(passages)}

    return local_tool("search_documents", spec["description"], spec["version"], SearchArgs, Passages, run, TIMEOUT_S,
                      sources={"query": "free", "include_outdated": "free"})


def _passage(chunk: dict, source_id: str) -> dict:
    return {"source_id": source_id, "document": chunk["title"], "section": chunk.get("section") or "",
            "edition": chunk["version"], "is_current": chunk["is_current"], "text": chunk["text"].strip()}


def _source_id(chunk: dict, ctx: RequestContext) -> str:
    """The same passage keeps its id when another search of the request finds it again."""
    for source_id, known in ctx.sources.items():
        if known["chunk_id"] == chunk["chunk_id"]:
            return source_id
    source_id = f"S{len(ctx.sources) + 1}"
    ctx.sources[source_id] = {k: chunk.get(k) for k in ("chunk_id", "doc_id", "title", "section", "version",
                                                        "is_current", "source")}
    return source_id


# The index is not thread-safe, and a timed-out search may still be running in its abandoned thread.
_lock = threading.Lock()
_index = None


def _real_search(query: str, filters: dict | None) -> list[dict]:
    with _lock:
        return [hit.chunk for hit in load_index().hybrid_rerank(query, TOP_K, filters)]


def load_index():
    global _index
    if _index is None:
        from .search import Index
        _index = Index()
    return _index


def warm_up() -> None:
    """Load the index and both models before the first question, so that loading does not count as a slow search."""
    with _lock:
        load_index().hybrid_rerank("щорічна відпустка", 1, {"is_current": True})
        from .search import embedder, reranker
        embedder(), reranker()

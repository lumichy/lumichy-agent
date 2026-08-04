"""RAG tools and context building for the Agent.

Exposes ``make_rag_tools(store)`` which returns a ``rag_search`` tool spec that
the Agent can register, and ``build_context(store, query)`` which formats the
top retrieved chunks as a system-prompt context block.
"""

from __future__ import annotations

from typing import Any, Optional

from .tools.registry import ToolSpec
from .rag import Chunk


def _format_chunk(ch: Chunk) -> str:
    src = ch.source or "unknown"
    score = ch.metadata.get("score")
    head = f"[source: {src}]"
    if score is not None:
        head += f" (score: {score:.3f})"
    return f"{head}\n{ch.text}"


def make_rag_tools(store: Any) -> list[ToolSpec]:
    """Return a ``rag_search`` tool bound to the given store.

    Args:
        store: a ``VectorStore`` or ``ChromaStore`` with a ``search`` method
            returning ``list[Chunk]``.
    """

    def _rag_search(query: str, top_k: int = 5, source: str = "") -> str:
        """Search the local document index for passages relevant to the
        user's question. Use it before answering questions that depend on
        internal docs, code, or files. Returns matched passages with their
        source. Prefer this over guessing from general knowledge."""
        hits = store.search(query, top_k=top_k, source_filter=source)
        if not hits:
            return "No relevant documents found."
        return "\n\n---\n\n".join(_format_chunk(h) for h in hits)

    spec = ToolSpec(
        name="rag_search",
        description=(
            "Search the local document index for passages relevant to the "
            "user's question. Use it before answering questions that depend on "
            "internal docs, code, or files."
        ),
        func=_rag_search,
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The information need to look up.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Max number of passages to return (default 5).",
                },
                "source": {
                    "type": "string",
                    "description": "Optional source/file name to filter by.",
                },
            },
            "required": ["query"],
        },
    )
    return [spec]


def build_context(store: Any, query: str, top_k: int = 5) -> str:
    """Retrieve top chunks for ``query`` and format them as a context block
    suitable for injecting into the system prompt."""
    hits = store.search(query, top_k=top_k)
    if not hits:
        return ""
    blocks = [_format_chunk(h) for h in hits]
    return "Relevant documents:\n" + "\n\n".join(blocks)

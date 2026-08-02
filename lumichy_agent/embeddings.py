"""Embedding backends shared by long-term memory and RAG.

This module provides a single :class:`Embedder` abstraction so the same
provider (currently Jina AI) can power both:

* ``LongTermMemory`` semantic recall (one sentence / fact at a time), and
* future RAG pipelines (many document chunks + a query).

The interface is intentionally provider-agnostic: anything exposing
``embed(texts: list[str]) -> list[list[float]]`` can be dropped in
(e.g. a local ``sentence-transformers`` model) without touching callers.

Reference implementation follows ``test_ch05_rag.py`` which used the
Jina embeddings API with ``task`` routing (``retrieval.query`` /
``retrieval.passage``) and ``cosine_similarity`` for search.
"""

from __future__ import annotations

import os
from typing import Optional, Protocol, runtime_checkable


@runtime_checkable
class Embedder(Protocol):
    """Minimal embedding contract used across the codebase.

    Implementations must accept a *list* of texts and return a list of
    equal-length float vectors. ``task`` lets providers optimise for
    query vs passage embedding when supported.
    """

    dim: int

    def embed(self, texts: list[str], task: str = "retrieval.passage") -> list[list[float]]:
        ...


class JinaEmbedder:
    """Jina AI embeddings API client.

    Usage::

        from lumichy_agent.embeddings import JinaEmbedder
        emb = JinaEmbedder()                       # reads JINA_API_KEY
        vec = emb.embed(["hello world"])[0]

    For RAG, passages and queries can use distinct tasks::

        passage_vecs = emb.embed(chunks, task="retrieval.passage")
        query_vecs   = emb.embed([question], task="retrieval.query")
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "jina-embeddings-v5-text-small",
        dim: int = 1024,
        timeout: float = 30.0,
    ) -> None:
        self.api_key = api_key or os.environ.get("JINA_API_KEY")
        if not self.api_key:
            raise ValueError(
                "JinaEmbedder requires JINA_API_KEY env var or api_key argument."
            )
        self.model = model
        self.dim = dim
        self.timeout = timeout

    def embed(
        self,
        texts: list[str],
        task: str = "retrieval.passage",
    ) -> list[list[float]]:
        """Return embedding vectors for ``texts`` via the Jina API.

        Args:
            texts: One or more strings to embed (batch request).
            task: ``retrieval.query``, ``retrieval.passage``,
                ``text-matching``, etc. (provider hints).
        """
        import requests  # local import: keep heavy dep optional

        url = "https://api.jina.ai/v1/embeddings"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        payload = {
            "model": self.model,
            "task": task,
            "input": texts,
            "encoding_type": "float",
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        if resp.status_code != 200:
            raise RuntimeError(
                f"Jina embeddings API error {resp.status_code}: {resp.text}"
            )
        data = resp.json()
        return [item["embedding"] for item in data["data"]]


def make_embedder(name: str = "jina", **kwargs) -> Embedder:
    """Factory returning an :class:`Embedder` by name.

    Supported: ``"jina"``. Extend here when adding local models
    (e.g. ``sentence-transformers``) so memory/RAG callers stay unchanged.
    """
    name = name.lower()
    if name == "jina":
        return JinaEmbedder(**kwargs)
    raise ValueError(f"Unknown embedder: {name!r}")


def as_single_embed_fn(embedder: Embedder, task: str = "retrieval.passage"):
    """Adapt an :class:`Embedder` to the ``str -> list[float]`` shape that
    ``LongTermMemory`` expects for its ``embed`` callable.

    This lets the same provider back both memory recall and RAG search.
    """

    def _embed_one(text: str) -> list[float]:
        return embedder.embed([text], task=task)[0]

    return _embed_one

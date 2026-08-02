"""Lightweight RAG: chunking + vector search.

Two embedding backends are supported:

* **Offline (default)**: a deterministic bag-of-words embedding with no
  external dependency (deliberate simplification vs Chroma-backed RAG).
* **Provider-backed**: pass an :class:`~lumichy_agent.embeddings.Embedder`
  (e.g. :class:`JinaEmbedder`) to ``VectorStore(embedder=...)`` for real
  semantic retrieval. The same embedder can back ``LongTermMemory`` too, so
  memory and RAG share one vector space.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class Chunk:
    text: str
    vector: list[float]


_STOP = set("the a an and or of to in on for is are be with as at by from".split())


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9一-鿿]+", text.lower()) if w not in _STOP]


def _bow_embed(text: str, vocab: dict[str, int]) -> list[float]:
    vec = [0.0] * len(vocab)
    for tok in tokenize(text):
        if tok in vocab:
            vec[vocab[tok]] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two equal-length vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def chunk_text(text: str, size: int = 400, overlap: int = 50) -> list[str]:
    """Split text into fixed-length overlapping chunks (cf. test_ch05_rag)."""
    words = text.split()
    if not words:
        return []
    chunks = []
    i = 0
    while i < len(words):
        chunks.append(" ".join(words[i:i + size]))
        i += max(1, size - overlap)
    return chunks


class VectorStore:
    """Chunked document index with cosine search.

    Args:
        embedder: optional :class:`~lumichy_agent.embeddings.Embedder`. When
            given, passages are embedded with ``task="retrieval.passage"`` and
            queries with ``task="retrieval.query"`` (provider-optimised).
            When omitted, falls back to the offline bag-of-words embedder.
    """

    def __init__(self, embedder: Optional[Any] = None) -> None:
        self.embedder = embedder
        self.vocab: dict[str, int] = {}
        self.chunks: list[Chunk] = []

    # -- embedding dispatch ------------------------------------------
    def _embed_texts(self, texts: list[str], task: str) -> list[list[float]]:
        if self.embedder is not None:
            return self.embedder.embed(texts, task=task)
        # Offline path: maintain a shared vocab across all chunks.
        vecs: list[list[float]] = []
        for t in texts:
            for tok in tokenize(t):
                if tok not in self.vocab:
                    self.vocab[tok] = len(self.vocab)
            vecs.append(_bow_embed(t, self.vocab))
        return vecs

    def add(self, text: str) -> None:
        chunks = chunk_text(text)
        if not chunks:
            return
        if self.embedder is not None:
            vecs = self._embed_texts(chunks, task="retrieval.passage")
            self.chunks.extend(Chunk(text=ch, vector=v) for ch, v in zip(chunks, vecs))
        else:
            # Offline: vocab may grow, so re-embed everything once.
            for ch in chunks:
                for tok in tokenize(ch):
                    if tok not in self.vocab:
                        self.vocab[tok] = len(self.vocab)
                self.chunks.append(Chunk(text=ch, vector=_bow_embed(ch, self.vocab)))
            for c in self.chunks:
                c.vector = _bow_embed(c.text, self.vocab)

    def search(self, query: str, top_k: int = 3) -> list[str]:
        if not self.chunks:
            return []
        (qvec,) = self._embed_texts([query], task="retrieval.query")
        scored = sorted(self.chunks, key=lambda c: cosine(qvec, c.vector), reverse=True)
        return [c.text for c in scored[:top_k]]


def build_index(path: str, embedder: Optional[Any] = None) -> VectorStore:
    store = VectorStore(embedder=embedder)
    try:
        with open(path, "r", encoding="utf-8") as f:
            store.add(f.read())
    except OSError:
        pass
    return store


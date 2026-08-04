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
import os
import re
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class Chunk:
    text: str
    vector: list[float]
    source: str = ""
    metadata: dict = field(default_factory=dict)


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


def _has_cjk(text: str) -> bool:
    """Heuristic: True when the text contains a meaningful amount of CJK chars.

    Languages like Japanese / Chinese / Korean have no inter-word spaces, so
    word-based chunking collapses the whole document into one chunk. We detect
    CJK presence and fall back to character-based chunking instead.
    """
    cjk = sum(1 for ch in text if "一" <= ch <= "鿿")
    return cjk > 0 and cjk >= len(text) * 0.1


def chunk_text(text: str, size: int = 400, overlap: int = 50) -> list[str]:
    """Split text into fixed-length overlapping chunks.

    For languages with word spaces (English etc.) it chunks by word, matching
    the reference ``test_ch05_rag`` behaviour. For CJK text (Japanese, Chinese,
    Korean) it chunks by character, since those languages have no word spaces
    and would otherwise collapse into a single chunk.
    """
    if not text.strip():
        return []

    if _has_cjk(text):
        # Character-based chunking with overlap. Prefer sentence boundaries
        # when a natural break sits near the chunk edge.
        step = max(1, size - overlap)
        chunks = []
        i = 0
        n = len(text)
        while i < n:
            end = min(n, i + size)
            # Extend to the next sentence boundary (。！？.!\n) if close.
            if end < n:
                for j in range(end, min(n, end + 40)):
                    if text[j] in "。！？.!?\n":
                        end = j + 1
                        break
            chunks.append(text[i:end])
            i += step
        return chunks

    # Word-based chunking for space-delimited languages.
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

    def add(self, text: str, source: str = "") -> None:
        chunks = chunk_text(text)
        if not chunks:
            return
        if self.embedder is not None:
            vecs = self._embed_texts(chunks, task="retrieval.passage")
            self.chunks.extend(
                Chunk(text=ch, vector=v, source=source) for ch, v in zip(chunks, vecs)
            )
        else:
            # Offline: vocab may grow, so re-embed everything once.
            for ch in chunks:
                for tok in tokenize(ch):
                    if tok not in self.vocab:
                        self.vocab[tok] = len(self.vocab)
                self.chunks.append(Chunk(text=ch, vector=_bow_embed(ch, self.vocab), source=source))
            for c in self.chunks:
                c.vector = _bow_embed(c.text, self.vocab)

    def search(self, query: str, top_k: int = 3, source_filter: str = "") -> list[Chunk]:
        if not self.chunks:
            return []
        (qvec,) = self._embed_texts([query], task="retrieval.query")
        candidates = [
            c for c in self.chunks if not source_filter or c.source == source_filter
        ]
        scored = sorted(candidates, key=lambda c: cosine(qvec, c.vector), reverse=True)
        return scored[:top_k]


def build_index(path: str, embedder: Optional[Any] = None) -> VectorStore:
    """Build an in-memory :class:`VectorStore` from a single text file.

    For a persistent, metadata-aware index backed by chromadb, use
    :class:`ChromaStore` instead.
    """
    store = VectorStore(embedder=embedder)
    try:
        with open(path, "r", encoding="utf-8") as f:
            store.add(f.read(), source=os.path.basename(path))
    except OSError:
        pass
    return store


class ChromaStore:
    """Persistent RAG index backed by chromadb.

    Uses a shared :class:`~lumichy_agent.embeddings.Embedder` (e.g.
    :class:`JinaEmbedder`) as the embedding function, so the same vector space
    can be reused by :class:`~lumichy_agent.memory.LongTermMemory`. Chroma
    handles persistence and metadata filtering natively.

    Args:
        embedder: an ``Embedder`` instance. Required (no offline fallback, by
            design — semantic retrieval needs real vectors).
        persist_directory: where the index is stored on disk.
        collection: collection name inside the index.
    """

    def __init__(
        self,
        embedder: Any,
        persist_directory: str = "./.rag_index",
        collection: str = "atlas_rag",
    ) -> None:
        if embedder is None:
            raise ValueError("ChromaStore requires an Embedder instance.")
        self.embedder = embedder
        self.persist_directory = persist_directory
        self.collection_name = collection

        import chromadb
        from chromadb.config import Settings

        self._client = chromadb.PersistentClient(
            path=persist_directory, settings=Settings(anonymized_telemetry=False)
        )
        # Inject our Embedder so chromadb uses it for BOTH indexing and query,
        # keeping the vector space identical to LongTermMemory's embeddings.
        self._coll = self._client.get_or_create_collection(
            name=collection,
            embedding_function=self._embedding_function(),
            metadata={"hnsw:space": "cosine"},
        )

    # -- embedding adapter for chroma -------------------------------
    def _embedding_function(self):
        """Wrap the Embedder into chroma's embedding-function interface.

        chromadb requires the function to expose a ``name()`` method (used to
        detect embedding-function changes between runs), so we add it.
        """
        embedder = self.embedder

        class _Fn:
            def __call__(self, input: list[str]) -> list[list[float]]:
                return embedder.embed(input, task="retrieval.passage")

            def name(self) -> str:
                model = getattr(embedder, "model", None)
                return f"lumichy.{type(embedder).__name__}" + (f":{model}" if model else "")

        return _Fn()

    def add(self, text: str, source: str = "", chunk_size: int = 400, overlap: int = 50) -> None:
        chunks = chunk_text(text, size=chunk_size, overlap=overlap)
        if not chunks:
            return
        start_id = self._coll.count()
        ids = [f"{source or 'doc'}_{start_id + i}" for i in range(len(chunks))]
        metadatas = [{"source": source or "doc"} for _ in chunks]
        # Documents are embedded by the collection's embedding_function (our
        # Embedder). Pass documents only — no manual vectors needed.
        self._coll.add(documents=chunks, ids=ids, metadatas=metadatas)

    def add_file(self, path: str, chunk_size: int = 400, overlap: int = 50) -> None:
        try:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
        except OSError:
            return
        self.add(text, source=os.path.basename(path), chunk_size=chunk_size, overlap=overlap)

    def search(
        self,
        query: str,
        top_k: int = 5,
        source_filter: str = "",
    ) -> list[Chunk]:
        where = {"source": source_filter} if source_filter else None
        # Embed the query with the same Embedder using the query task, so it
        # matches how passages were indexed (chroma's embedding_function uses
        # the passage task by default).
        q_vec = self.embedder.embed([query], task="retrieval.query")
        results = self._coll.query(
            query_embeddings=q_vec,
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]
        out: list[Chunk] = []
        for d, m, dist in zip(docs, metas, dists):
            # chroma returns cosine distance; similarity = 1 - distance.
            sim = 1.0 - float(dist)
            out.append(
                Chunk(
                    text=d,
                    vector=[],
                    source=(m or {}).get("source", ""),
                    metadata={"score": sim},
                )
            )
        return out

    def count(self) -> int:
        return self._coll.count()

    def persist(self) -> None:
        """chromadb persists automatically; kept for API symmetry."""
        self._client.persist()



"""Lightweight RAG: deterministic embeddings + cosine search.

Uses a hashing-based bag-of-words embedding so it works fully offline with no
external model dependency (a deliberate simplification vs Chroma-backed RAG).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class Chunk:
    text: str
    vector: list[float]


_STOP = set("the a an and or of to in on for is are be with as at by from".split())


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9一-鿿]+", text.lower()) if w not in _STOP]


def embed(text: str, vocab: dict[str, int]) -> list[float]:
    vec = [0.0] * len(vocab)
    for tok in tokenize(text):
        if tok in vocab:
            vec[vocab[tok]] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def chunk_text(text: str, size: int = 400, overlap: int = 50) -> list[str]:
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
    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.chunks: list[Chunk] = []

    def add(self, text: str) -> None:
        for ch in chunk_text(text):
            for tok in tokenize(ch):
                if tok not in self.vocab:
                    self.vocab[tok] = len(self.vocab)
            self.chunks.append(Chunk(text=ch, vector=embed(ch, self.vocab)))
        # Re-embed existing chunks when vocab grows.
        for c in self.chunks:
            c.vector = embed(c.text, self.vocab)

    def search(self, query: str, top_k: int = 3) -> list[str]:
        if not self.chunks:
            return []
        qvec = embed(query, self.vocab)
        scored = sorted(self.chunks, key=lambda c: cosine(qvec, c.vector), reverse=True)
        return [c.text for c in scored[:top_k]]


def build_index(path: str) -> VectorStore:
    store = VectorStore()
    try:
        with open(path, "r", encoding="utf-8") as f:
            store.add(f.read())
    except OSError:
        pass
    return store

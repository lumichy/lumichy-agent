"""Memory subsystem for Atlas.

- SessionMemory: rolling transcript with token budgeting.
- LongTermMemory: file-backed key/value store with tag retrieval.
- ContextOptimizer: trims the session to fit a token budget before an LLM call.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from ..types import Message


def _approx_tokens(text: str) -> int:
    # Rough heuristic: ~4 chars per token for English/code, ~1.5 for CJK.
    cjk = len(re.findall(r"[\u3000-\u9fff]", text))
    other = len(text) - cjk
    return cjk * 1 + other // 4 + 1


@dataclass
class SessionMemory:
    """Bounded transcript with token-aware eviction of oldest turns.

    When ``session_id`` is set the transcript is persisted to disk under
    ``<store_dir>/<session_id>.json`` so a previous session can be resumed by
    passing the same id to a new :class:`Agent`.
    """

    buffer: deque[Message] = field(default_factory=deque)
    max_tokens: int = 12000
    session_id: Optional[str] = None
    store_dir: str = ".sessions"

    def add(self, message: Message) -> None:
        self.buffer.append(message)
        self._evict()

    def _evict(self) -> None:
        total = sum(_approx_tokens(m.text()) for m in self.buffer)
        while total > self.max_tokens and len(self.buffer) > 1:
            dropped = self.buffer.popleft()
            total -= _approx_tokens(dropped.text())

    def messages(self) -> list[Message]:
        return list(self.buffer)

    def clear(self) -> None:
        self.buffer.clear()

    # ---- persistence ---------------------------------------------------

    @property
    def _path(self) -> str:
        return os.path.join(self.store_dir, f"{self.session_id}.json")

    def save(self) -> None:
        """Persist the transcript to disk (no-op without a ``session_id``)."""
        if not self.session_id:
            return
        os.makedirs(self.store_dir, exist_ok=True)
        payload = {
            "session_id": self.session_id,
            "messages": [m.to_dict() for m in self.buffer],
        }
        with open(self._path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def load(self) -> bool:
        """Load a previously saved transcript. Returns True if restored."""
        if not self.session_id or not os.path.exists(self._path):
            return False
        with open(self._path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        self.buffer = deque(Message.from_dict(m) for m in payload.get("messages", []))
        return True

    @classmethod
    def load_or_create(
        cls,
        session_id: Optional[str] = None,
        store_dir: str = ".sessions",
        max_tokens: int = 12000,
    ) -> "SessionMemory":
        """Return a session, restoring its transcript if ``session_id`` exists."""
        if session_id is None:
            session_id = uuid.uuid4().hex[:12]
        mem = cls(session_id=session_id, store_dir=store_dir, max_tokens=max_tokens)
        mem.load()
        return mem


class LongTermMemory:
    """File-backed store. Each entry: key -> (value, tags).

    Retrieval is semantic when an ``embed`` is supplied. ``embed`` accepts
    either a plain ``Callable[[str], list[float]]`` (for a single text) or an
    :class:`~lumichy_agent.embeddings.Embedder` instance (preferred — lets the
    same provider power RAG too). Without one, it falls back to a lightweight
    offline keyword/overlap scorer so it still works fully offline.
    """

    def __init__(self, path: str = ".atlas_memory.json", embed: Optional[Any] = None):
        self.path = path
        # Normalise to a single-text embedding function regardless of input type.
        if embed is not None and not callable(embed):
            # Assume it's an Embedder-like instance.
            from ..embeddings import as_single_embed_fn

            self.embed: Optional[Callable[[str], list[float]]] = as_single_embed_fn(embed)
        else:
            self.embed = embed
        self._data: dict[str, dict[str, Any]] = {}
        self.load()

    def load(self) -> None:
        if os.path.exists(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    self._data = json.load(f)
            except Exception:  # noqa: BLE001
                self._data = {}

    def save(self) -> None:
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False, indent=2)

    def add(self, key: str, value: str, tags: Optional[list[str]] = None) -> None:
        entry: dict[str, Any] = {"value": value, "tags": ",".join(tags or [])}
        if self.embed is not None:
            try:
                entry["vec"] = self.embed(f"{key}. {value}")
            except Exception:  # noqa: BLE001
                entry["vec"] = None
        self._data[key] = entry
        self.save()

    def by_tag(self, tag: str) -> list[tuple[str, str, list[str]]]:
        out = []
        for k, v in self._data.items():
            t = [x for x in v["tags"].split(",") if x]
            if tag in t:
                out.append((k, v["value"], t))
        return out

    def forget(self, key: str) -> bool:
        """Remove an entry by key. Returns True if something was removed."""
        if key in self._data:
            del self._data[key]
            self.save()
            return True
        return False

    def search(self, query: str, tag: str = "") -> list[tuple[str, str, list[str]]]:
        q = query.lower()
        out = []
        for k, v in self._data.items():
            t = [x for x in v["tags"].split(",") if x]
            if tag and tag not in t:
                continue
            hay = (k + " " + v["value"]).lower()
            if q in hay:
                out.append((k, v["value"], t))
        return out

    def recall(self, query: str, top_k: int = 5, tag: str = "") -> list[tuple[str, str, list[str]]]:
        """Return the ``top_k`` most relevant memories for ``query``.

        Uses cosine similarity when embeddings are available, otherwise a
        token-overlap score. Skips entries that share no overlap with the query.
        """
        q = query.lower().strip()
        results: list[tuple[float, str, str, list[str]]] = []
        q_tokens = set(re.findall(r"[a-z0-9]+", q))

        # Embedding-based scoring when possible.
        q_vec = None
        if self.embed is not None and q:
            try:
                q_vec = self.embed(query)
            except Exception:  # noqa: BLE001
                q_vec = None

        for k, v in self._data.items():
            t = [x for x in v["tags"].split(",") if x]
            if tag and tag not in t:
                continue
            score = 0.0
            if q_vec is not None and v.get("vec"):
                score = _cosine(q_vec, v["vec"])
            elif q_tokens:
                doc = (k + " " + v["value"]).lower()
                d_tokens = set(re.findall(r"[a-z0-9]+", doc))
                if q_tokens & d_tokens:
                    score = len(q_tokens & d_tokens) / (len(q_tokens | d_tokens) or 1)
            else:
                # Empty query -> return everything (used to list all memories).
                score = 1.0
            if score > 0:
                results.append((score, k, v["value"], t))

        results.sort(key=lambda x: x[0], reverse=True)
        return [(k, val, t) for _, k, val, t in results[:top_k]]

    def __len__(self) -> int:
        return len(self._data)


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class ContextOptimizer:
    """Decides which messages to keep for the next LLM call given a budget."""

    @staticmethod
    def optimize(messages: list[Message], budget_tokens: int = 10000) -> list[Message]:
        kept: list[Message] = []
        total = 0
        # Keep most recent first, then prepend essentials (system) at the end.
        system_msgs: list[Message] = []
        for m in reversed(messages):
            if m.role == "system":
                system_msgs.append(m)
                continue
            cost = _approx_tokens(m.text())
            if total + cost > budget_tokens and kept:
                break
            kept.append(m)
            total += cost
        kept.reverse()
        return system_msgs + kept


def make_memory_tools(mem: Optional[LongTermMemory]) -> list:
    """Build ``remember``/``recall``/``forget`` tool specs bound to ``mem``.

    When ``mem`` is None the tools become safe no-ops so the agent never crashes
    if long-term memory was not configured. Keys are auto-generated (UUID) for
    ``remember`` unless the caller supplies one.
    """
    from ..tools.registry import ToolSpec

    def _remember(value: str, tags: str = "", key: str = "") -> str:
        if mem is None:
            return "Long-term memory is disabled."
        k = key.strip() or uuid.uuid4().hex[:10]
        tag_list = [t.strip() for t in tags.split(",") if t.strip()]
        mem.add(k, value, tag_list or None)
        return f"Remembered as '{k}'" + (f" (tags: {tags})" if tags else "")

    def _recall(query: str, top_k: int = 5) -> str:
        if mem is None:
            return "Long-term memory is disabled."
        items = mem.recall(query, top_k=top_k)
        if not items:
            return "No relevant memories found."
        return "\n".join(f"- {k}: {v}" for k, v, _ in items)

    def _forget(key: str) -> str:
        if mem is None:
            return "Long-term memory is disabled."
        ok = mem.forget(key)
        return f"Forgot '{key}'." if ok else f"No memory with key '{key}'."

    specs = [
        ToolSpec(
            name="remember",
            description=(
                "Store a durable fact the user shared (preferences, context, "
                "decisions) so it is available in future sessions. Pass a short "
                "key to overwrite later, or leave blank to auto-generate one."
            ),
            func=_remember,
            parameters={
                "type": "object",
                "properties": {
                    "value": {"type": "string", "description": "the fact to remember"},
                    "tags": {"type": "string", "description": "comma-separated tags (optional)"},
                    "key": {"type": "string", "description": "optional explicit key (optional)"},
                },
                "required": ["value"],
            },
        ),
        ToolSpec(
            name="recall",
            description=(
                "Retrieve relevant long-term memories given a query. Use it "
                "before answering questions that may depend on previously "
                "stored facts."
            ),
            func=_recall,
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "what to look up"},
                    "top_k": {"type": "integer", "description": "max results (default 5)"},
                },
                "required": ["query"],
            },
        ),
        ToolSpec(
            name="forget",
            description="Delete a long-term memory by its key.",
            func=_forget,
            parameters={
                "type": "object",
                "properties": {"key": {"type": "string", "description": "key to remove"}},
                "required": ["key"],
            },
        ),
    ]
    return specs

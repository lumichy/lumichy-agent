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
from typing import Optional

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

    Unlike scratch_agents' vector DB, this uses keyword/tag retrieval which
    needs no external service and is fully offline.
    """

    def __init__(self, path: str = ".atlas_memory.json"):
        self.path = path
        self._data: dict[str, dict[str, str]] = {}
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
        self._data[key] = {"value": value, "tags": ",".join(tags or [])}
        self.save()

    def by_tag(self, tag: str) -> list[tuple[str, str, list[str]]]:
        out = []
        for k, v in self._data.items():
            t = [x for x in v["tags"].split(",") if x]
            if tag in t:
                out.append((k, v["value"], t))
        return out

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

    def __len__(self) -> int:
        return len(self._data)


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

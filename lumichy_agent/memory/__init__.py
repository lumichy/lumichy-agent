"""Memory subsystem for Atlas.

- SessionMemory: rolling transcript with token budgeting.
- LongTermMemory: file-backed key/value store with tag retrieval.
- ContextOptimizer: trims the session to fit a token budget before an LLM call.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from ..textsearch import tokenize
from ..types import ContentItem, ContentType, Message


def _approx_tokens(text: str) -> int:
    # Rough heuristic: ~4 chars per token for English/code, ~1.5 for CJK.
    cjk = len(re.findall(r"[\u3000-\u9fff]", text))
    other = len(text) - cjk
    return cjk * 1 + other // 4 + 1


# A single tool result longer than this (approx. tokens) is shortened in the
# request (head + tail kept). One huge listing or file dump would otherwise
# use up the whole history budget and push every earlier step out, and the
# model -- having forgotten what it already looked at -- repeats it.
MAX_TOOL_RESULT_TOKENS = 3000


def _clip_text(text: str, max_tokens: int) -> str:
    """Shorten ``text`` to about ``max_tokens``, keeping the head and the tail."""
    tokens = _approx_tokens(text)
    if tokens <= max_tokens:
        return text
    max_chars = max(1, int(len(text) * max_tokens / tokens))
    head, tail = max_chars * 2 // 3, max_chars // 3
    omitted = len(text) - head - tail
    return f"{text[:head]}\n... [{omitted} characters omitted] ...\n{text[len(text) - tail:]}"


def _clip_tool_results(m: Message, max_tokens: int) -> Message:
    """Return ``m`` with oversized tool outputs shortened (a copy; ``m`` is not modified)."""
    if m.role != "tool":
        return m
    clipped: list[ContentItem] = []
    changed = False
    for c in m.content:
        if c.type == ContentType.TOOL_RESULT:
            output = str((c.data or {}).get("output", ""))
            short = _clip_text(output, max_tokens)
            if short is not output:
                c = ContentItem(type=c.type, text=c.text, data={**c.data, "output": short})
                changed = True
        clipped.append(c)
    return Message(role=m.role, content=clipped, name=m.name) if changed else m


def _message_tokens(m: Message) -> int:
    """Approximate token cost of a message, including tool calls and results."""
    parts = [m.text()]
    for c in m.content:
        if c.type == ContentType.TOOL_RESULT:
            parts.append(str((c.data or {}).get("output", "")))
        elif c.type == ContentType.TOOL_CALL:
            data = c.data or {}
            parts.append(str(data.get("name", "")))
            parts.append(json.dumps(data.get("args", {}), ensure_ascii=False, default=str))
    return _approx_tokens("\n".join(p for p in parts if p))


@dataclass
class SessionMemory:
    """Bounded transcript with token-aware eviction of oldest turns.

    When ``session_id`` is set the transcript is persisted to disk under
    ``<store_dir>/<session_id>.json`` so a previous session can be resumed by
    passing the same id to a new :class:`Agent`.
    """

    buffer: deque[Message] = field(default_factory=deque)
    # Counts tool calls and results too; same size as the default request budget.
    max_tokens: int = 32000
    session_id: Optional[str] = None
    store_dir: str = ".sessions"

    def add(self, message: Message) -> None:
        # Store tool outputs as short as they are sent to the model anyway.
        self.buffer.append(_clip_tool_results(message, MAX_TOOL_RESULT_TOKENS))
        self._evict()

    def _evict(self) -> None:
        total = sum(_message_tokens(m) for m in self.buffer)
        while total > self.max_tokens and len(self.buffer) > 1:
            total -= _message_tokens(self.buffer.popleft())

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
        self.buffer = deque()
        for m in payload.get("messages", []):
            self.add(Message.from_dict(m))
        return True

    @classmethod
    def load_or_create(
        cls,
        session_id: Optional[str] = None,
        store_dir: str = ".sessions",
        max_tokens: int = 32000,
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
        self._user_stores: dict[str, "LongTermMemory"] = {}
        self.load()

    def for_user(self, user: str) -> "LongTermMemory":
        """Return a separate store for ``user``, in a file next to this one."""
        if user not in self._user_stores:
            # Hashed: a name may hold path characters, and "Bob" and "bob" would
            # be the same file on Windows.
            digest = hashlib.sha256(user.encode("utf-8")).hexdigest()[:16]
            # Kept, because two instances would overwrite each other's changes.
            self._user_stores[user] = LongTermMemory(f"{self.path}.{digest}.memory.json", embed=self.embed)
        return self._user_stores[user]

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
        q_tokens = set(tokenize(q))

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
            elif q:
                d_tokens = set(tokenize(k + " " + v["value"]))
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
    def optimize(
        messages: list[Message],
        budget_tokens: int = 10000,
        max_tool_result_tokens: int = MAX_TOOL_RESULT_TOKENS,
    ) -> list[Message]:
        """Keep the most recent messages that fit in ``budget_tokens``.

        Two invariants the OpenAI / Anthropic APIs enforce are preserved:

        - an assistant message carrying tool calls and the tool messages that
          answer it are kept or dropped together (a ``tool`` message without
          its preceding ``tool_calls`` -- or vice versa -- is rejected with 400);
        - the kept history never starts with a ``tool`` message.

        The latest user message (the current task) is always kept, even when
        the tool loop that follows it exceeds the budget.

        Tool outputs longer than ``max_tool_result_tokens`` are shortened (head
        and tail kept) in the returned copy, so one huge listing cannot push
        every earlier step out of the window. The input list is not modified.

        Tool calls and tool results count toward the budget too; previously
        only plain text did, so arbitrarily large tool outputs were never
        trimmed.
        """
        # System messages are always kept, in their original order. Collect
        # them up front: the trimming below stops early, and the system
        # prompt usually sits at the very start, so it would otherwise be
        # dropped exactly when the history gets long.
        system_msgs = [m for m in messages if m.role == "system"]

        # Split the rest into units that must be kept or dropped as a whole:
        # an assistant message together with the tool messages that follow
        # it, or any other single message. Tool messages with no preceding
        # assistant are orphans (already-broken history) and are never kept.
        units: list[list[Message]] = []
        for m in messages:
            if m.role == "system":
                continue
            m = _clip_tool_results(m, max_tool_result_tokens)
            if m.role == "tool" and units and units[-1][0].role == "assistant":
                units[-1].append(m)
            else:
                units.append([m])

        # Take whole units from the newest backwards while they fit. The
        # newest unit is always taken, even when it alone exceeds the budget.
        kept: list[Message] = []
        total = 0
        for unit in reversed(units):
            cost = sum(_message_tokens(m) for m in unit)
            if kept and total + cost > budget_tokens:
                break
            kept[:0] = unit
            total += cost
        # Never start with orphaned tool results.
        while kept and kept[0].role == "tool":
            kept.pop(0)
        # Always keep the latest user message: it is the task the agent is
        # working on. During a long tool loop the results pile up after it and
        # would otherwise push it out, leaving the model without its goal
        # (it then keeps calling tools until max_iterations). Re-inserting it
        # in front is still a valid sequence: everything kept after it starts
        # with an assistant message whose tool results are kept with it.
        latest_user = next((m for m in reversed(messages) if m.role == "user"), None)
        if latest_user is not None and not any(m is latest_user for m in kept):
            kept.insert(0, latest_user)
        return system_msgs + kept


def make_memory_tools(mem: Optional[LongTermMemory]) -> list:
    """Build ``remember``/``recall``/``forget`` tool specs bound to ``mem``.

    When ``mem`` is None the tools become safe no-ops so the agent never crashes
    if long-term memory was not configured. Keys are auto-generated (UUID) for
    ``remember`` unless the caller supplies one.

    The tool registry is global, so the store of the agent that makes the call
    (``ctx.metadata["long_term"]``) takes precedence over ``mem``.
    """
    from ..tools.registry import ToolSpec

    def _store(ctx) -> Optional[LongTermMemory]:
        return ctx.metadata.get("long_term", mem) if ctx is not None else mem

    def _remember(value: str, tags: str = "", key: str = "", ctx=None) -> str:
        mem = _store(ctx)
        if mem is None:
            return "Long-term memory is disabled."
        k = key.strip() or uuid.uuid4().hex[:10]
        tag_list = [t.strip() for t in tags.split(",") if t.strip()]
        mem.add(k, value, tag_list or None)
        return f"Remembered as '{k}'" + (f" (tags: {tags})" if tags else "")

    def _recall(query: str, top_k: int = 5, ctx=None) -> str:
        mem = _store(ctx)
        if mem is None:
            return "Long-term memory is disabled."
        items = mem.recall(query, top_k=top_k)
        if not items:
            return "No relevant memories found."
        return "\n".join(f"- {k}: {v}" for k, v, _ in items)

    def _forget(key: str, ctx=None) -> str:
        mem = _store(ctx)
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

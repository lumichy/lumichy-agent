"""Core data types for the Atlas agent runtime."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional

Role = str  # "user" | "assistant" | "tool" | "system"


class ContentType(str, Enum):
    TEXT = "text"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    IMAGE = "image"


@dataclass
class ContentItem:
    type: ContentType
    text: str = ""
    data: Optional[dict[str, Any]] = None

    @classmethod
    def text_item(cls, text: str) -> "ContentItem":
        return cls(type=ContentType.TEXT, text=text)

    @classmethod
    def tool_call(cls, name: str, args: dict[str, Any], call_id: str) -> "ContentItem":
        return cls(type=ContentType.TOOL_CALL, data={"name": name, "args": args, "call_id": call_id})

    @classmethod
    def tool_result(cls, call_id: str, output: str, is_error: bool = False) -> "ContentItem":
        return cls(type=ContentType.TOOL_RESULT, data={"call_id": call_id, "output": output, "is_error": is_error})


@dataclass
class Message:
    role: Role
    content: list[ContentItem] = field(default_factory=list)
    name: Optional[str] = None

    def text(self) -> str:
        return "\n".join(c.text for c in self.content if c.type == ContentType.TEXT)

    def add(self, item: ContentItem) -> "Message":
        self.content.append(item)
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "name": self.name,
            "content": [_content_to_dict(c) for c in self.content],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Message":
        return cls(
            role=data["role"],
            name=data.get("name"),
            content=[_content_from_dict(c) for c in data.get("content", [])],
        )


def _content_to_dict(c: ContentItem) -> dict[str, Any]:
    if c.type == ContentType.TEXT:
        return {"type": c.type.value, "text": c.text}
    return {"type": c.type.value, "data": c.data}


def _content_from_dict(d: dict[str, Any]) -> ContentItem:
    ctype = ContentType(d["type"])
    if ctype == ContentType.TEXT:
        return ContentItem(type=ctype, text=d.get("text", ""))
    return ContentItem(type=ctype, text=d.get("text", ""), data=d.get("data"))


@dataclass
class ToolCall:
    call_id: str
    name: str
    args: dict[str, Any]
    # Set when the model's arguments were unusable; the call must not be executed.
    args_error: Optional[str] = None

    def to_content(self) -> ContentItem:
        item = ContentItem.tool_call(self.name, self.args, self.call_id)
        if self.args_error:
            item.data["args_error"] = self.args_error
        return item


@dataclass
class ToolResult:
    call_id: str
    output: str
    is_error: bool = False

    def to_content(self) -> ContentItem:
        return ContentItem.tool_result(self.call_id, self.output, self.is_error)


@dataclass
class AgentEvent:
    """Emitted by the runtime so callers can observe/stream execution."""
    kind: str  # "think" | "tool_call" | "tool_result" | "plan" | "reflect" | "final" | "error"
    data: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


AgentEventHandler = Callable[[AgentEvent], None]
EventHandler = AgentEventHandler


@dataclass
class AgentResult:
    output: str
    messages: list[Message]
    tool_calls: int = 0
    tokens_used: int = 0
    events: list[AgentEvent] = field(default_factory=list)
    trace_id: Optional[str] = None
    trace: Optional[Any] = None  # AgentTrace (avoid import cycle)

    def to_dict(self) -> dict[str, Any]:
        return {
            "output": self.output,
            "tool_calls": self.tool_calls,
            "tokens_used": self.tokens_used,
            "trace_id": self.trace_id,
        }


def serialize_messages(messages: list[Message]) -> str:
    """Compact human-readable dump for logging."""
    lines = []
    for m in messages:
        parts = []
        for c in m.content:
            if c.type == ContentType.TEXT:
                parts.append(c.text)
            elif c.type == ContentType.TOOL_CALL:
                parts.append(f"[call {c.data['name']}({json.dumps(c.data['args'], ensure_ascii=False)})]")
            elif c.type == ContentType.TOOL_RESULT:
                parts.append(f"[result {c.data.get('output', '')}]")
        lines.append(f"{m.role}: {' '.join(parts)}")
    return "\n".join(lines)

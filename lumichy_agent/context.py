"""Execution context shared across the agent runtime and tools."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Optional

from .types import AgentEvent, AgentEventHandler, Message, ToolCall, ToolResult


@dataclass
class ExecutionContext:
    """Carries conversation state, working directory, and runtime hooks.

    Unlike scratch_agents which keeps tool-confirmation state inline, Atlas
    separates approvals into a callback so the runtime stays deterministic.
    """
    messages: list[Message] = field(default_factory=list)
    cwd: str = field(default_factory=os.getcwd)
    metadata: dict[str, Any] = field(default_factory=dict)
    max_iterations: int = 25
    event_handlers: list[AgentEventHandler] = field(default_factory=list)
    approved_prefixes: set[str] = field(default_factory=set)
    rejected_ids: set[str] = field(default_factory=set)
    _events: list[AgentEvent] = field(default_factory=list)

    def emit(self, kind: str, **data: Any) -> None:
        ev = AgentEvent(kind=kind, data=data)
        self._events.append(ev)
        for h in self.event_handlers:
            h(ev)

    def events(self) -> list[AgentEvent]:
        return list(self._events)

    def add_message(self, message: Message) -> None:
        self.messages.append(message)

    def is_approved(self, call: ToolCall) -> bool:
        return any(call.name.startswith(p) for p in self.approved_prefixes)

    def is_rejected(self, call: ToolCall) -> bool:
        return call.call_id in self.rejected_ids

    def approve(self, prefix: str) -> None:
        self.approved_prefixes.add(prefix)

    def deny(self, call_id: str) -> None:
        self.rejected_ids.add(call_id)


@dataclass
class PendingToolCall:
    call: ToolCall
    context: ExecutionContext
    _decision: Optional[bool] = None

    def approve(self) -> None:
        self._decision = True

    def reject(self) -> None:
        self._decision = False

    def decided(self) -> bool:
        return self._decision is not None

    def was_approved(self) -> bool:
        return self._decision is True


def default_approval_callback(pending: PendingToolCall) -> None:
    """Safe-by-default: auto-approve read-only tools, ask for the rest."""
    read_only = {"read_file", "search", "calculator", "web_search", "list_directory"}
    if pending.call.name in read_only:
        pending.approve()

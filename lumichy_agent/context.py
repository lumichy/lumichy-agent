"""Execution context shared across the agent runtime and tools."""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

from .trace import AgentTrace
from .types import AgentEvent, AgentEventHandler, Message, ToolCall, ToolResult


@dataclass
class ExecutionContext:
    """Carries conversation state, working directory, and runtime hooks.

    Unlike scratch_agents which keeps tool-confirmation state inline, Atlas
    separates approvals into a callback so the runtime stays deterministic.

    Tracing: ``trace`` (an :class:`AgentTrace`) is created lazily when trace is
    enabled. ``trace_id`` / ``parent_trace_id`` are used to correlate this run
    with others in a hierarchy (e.g. a parent delegating to a child agent).
    """
    messages: list[Message] = field(default_factory=list)
    cwd: str = field(default_factory=os.getcwd)
    metadata: dict[str, Any] = field(default_factory=dict)
    # Max model turns (LLM calls with tools) per run; then the agent is asked to wrap up.
    max_iterations: int = 25
    event_handlers: list[AgentEventHandler] = field(default_factory=list)
    approved_prefixes: set[str] = field(default_factory=set)
    rejected_ids: set[str] = field(default_factory=set)
    _events: list[AgentEvent] = field(default_factory=list)
    # --- tracing ---
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    parent_trace_id: Optional[str] = None
    trace_enabled: bool = False
    trace: Optional[AgentTrace] = field(default=None, repr=False)

    def ensure_trace(self, agent_name: Optional[str] = None) -> Optional[AgentTrace]:
        """Create the :class:`AgentTrace` if tracing is enabled and return it.

        Returns None when tracing is disabled (callers should guard on that).
        """
        if not self.trace_enabled:
            return None
        if self.trace is None:
            self.trace = AgentTrace(
                trace_id=self.trace_id,
                parent_trace_id=self.parent_trace_id,
                agent_name=agent_name,
            )
        return self.trace

    def emit(self, kind: str, **data: Any) -> None:
        ev = AgentEvent(kind=kind, data=data)
        self._events.append(ev)
        # Mirror runtime transitions into the trace when enabled. Map the event's
        # ``data`` onto the trace's input/output fields so the audit log retains
        # the full detail (prompts, tool args, tool results), not just a name.
        if self.trace_enabled and self.trace is not None:
            trace_ev = self._to_trace_event(kind, data)
            if trace_ev is not None:
                self.trace.record(**trace_ev)
        for h in self.event_handlers:
            h(ev)

    def _to_trace_event(self, kind: str, data: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Map an emitted runtime event onto trace.record() keyword arguments.

        ``tool_call`` and ``tool_result`` share a ``span_id`` (the tool call id)
        so the begin/end of each tool invocation is correlated in the trace.
        """
        if kind == "tool_call":
            return {
                "kind": "tool_call",
                "span_id": data.get("span_id") or data.get("name") or "",
                "name": data.get("name"),
                "input": data.get("args"),
            }
        if kind == "tool_result":
            return {
                "kind": "tool_result",
                "span_id": data.get("span_id") or data.get("name") or "",
                "name": data.get("name"),
                "output": data.get("output"),
                "error": str(data.get("error")) if data.get("error") else None,
            }
        # user/system/plan/think/reflect/final: keep the payload as output (or
        # input for prompts) so the full text is preserved for audit.
        if kind in ("user", "system", "plan"):
            return {
                "kind": kind,
                "span_id": data.get("span_id") or "",
                "name": data.get("name"),
                "input": data.get("prompt") or data.get("plan"),
            }
        if kind in ("think", "reflect", "final", "error"):
            return {
                "kind": kind,
                "span_id": data.get("span_id") or "",
                "name": data.get("name"),
                "output": data.get("text") or data.get("output") or data.get("decision"),
            }
        return {
            "kind": kind,
            "span_id": data.get("span_id") or "",
            "name": data.get("name"),
            "input": data.get("args"),
            "output": data.get("output"),
        }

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
    """Decide nothing, so the built-in console prompt asks the user.

    Only calls that need approval get here. Do not approve by tool name:
    ``read_file`` is harmless in the working directory but not for ``.env``.
    """

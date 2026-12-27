"""Hierarchical multi-agent orchestration.

A parent :class:`Agent` can be handed a list of child agents (``sub_agents``).
Each child is a fully independent :class:`Agent` with its own context, memory,
MCP servers, and code-execution backend. The parent decides which child should
handle a task based on each child's ``description``.

Execution model:

* **LLM-driven via delegate tools** — the parent's LLM sees one
  ``delegate_to_<name>`` tool per child and calls them. When the LLM emits
  several delegate calls in a single turn, the runtime runs them in parallel
  (``execution_mode="parallel"`` / ``"auto"`` on the async path) or one after
  another (``execution_mode="sequential"``).

Children are just :class:`Agent` instances, so nesting (children with their own
``sub_agents``) works out of the box; a depth limit prevents runaway recursion.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from .tools.registry import ToolSpec, register

if TYPE_CHECKING:
    from .agent import Agent


def agent_name(agent: "Agent", index: int) -> str:
    """A stable, URL/identifier-safe name for a child agent.

    Prefers an explicit ``description``-derived short name; falls back to the
    agent's own ``name`` if set, otherwise ``child_{index}``.
    """
    name = getattr(agent, "name", "") or ""
    if not name:
        name = f"child_{index}"
    # Keep it identifier-safe for use in tool names.
    safe = "".join(c if c.isalnum() or c == "_" else "_" for c in name)
    return safe or f"child_{index}"


def delegate_tool_name(agent: "Agent", index: int) -> str:
    return f"delegate_to_{agent_name(agent, index)}"


def child_description(agent: "Agent", index: int) -> str:
    """Return a human-readable description for a child agent's delegate tool."""
    desc = getattr(agent, "description", "") or ""
    if not desc:
        desc = f"A delegated sub-agent (child {index})."
    return desc


def _build_delegate_spec(parent: "Agent", child: "Agent", tool_name: str, desc: str) -> ToolSpec:
    """Create a single ``delegate_to_<name>`` tool bound to one child agent.

    The tool is implemented as an async function so that multiple delegates can
    be awaited concurrently by the runtime's parallel execution path.
    """

    async def _delegate(task: str, ctx=None) -> str:
        caller = ctx if ctx is not None else parent.ctx
        # In a conversation made by Agent.new_conversation() use its own copy of
        # the child; the original would mix the histories of all conversations.
        target = caller.metadata.get("delegates", {}).get(tool_name, child)
        try:
            # Link the child's trace to the parent when tracing is enabled, so
            # delegated runs are auditable as a hierarchy. The child reuses its
            # own context (independent), but inherits parent_trace_id.
            if getattr(caller, "trace_enabled", False):
                target.ctx.trace_enabled = True
                target.ctx.parent_trace_id = caller.trace_id
                target.ctx.trace = None  # recreate with the linked parent
                target.ctx.ensure_trace(agent_name=target.name or target.description or "child")
            # Children are fully independent; give the sub-task to the child's
            # own runtime. ``arun`` is used so the call is awaitable here.
            result = await target.arun(task)
            return result.output
        except Exception as e:  # noqa: BLE001
            return f"Delegation to {tool_name} failed: {e}"

    # Async functions need a callable return type that ``ToolSpec.call_async``
    # can await; ``_delegate`` returns a str directly.
    spec = ToolSpec(
        name=tool_name,
        description=(
            f"{desc} Delegate this task to the {tool_name} sub-agent and return "
            "its final answer. Use it for work better isolated to this specialist."
        ),
        func=_delegate,
        parameters={
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "The task to delegate to this sub-agent.",
                }
            },
            "required": ["task"],
        },
    )
    return spec


def register_delegate_tools(parent: "Agent") -> None:
    """Register one ``delegate_to_<name>`` tool per child on ``parent``.

    Uses the child's ``description`` so the parent's LLM can pick the right
    specialist. Idempotent: re-registering the same tool name overwrites the
    previous spec in the shared registry.
    """
    children: Sequence["Agent"] = getattr(parent, "sub_agents", []) or []
    for i, child in enumerate(children):
        tool_name = delegate_tool_name(child, i)
        desc = child_description(child, i)
        register(_build_delegate_spec(parent, child, tool_name, desc))

"""Agent-to-agent transfer tool.

Creates a tool that hands a sub-task to another registered agent, enabling
multi-agent collaboration (equivalent to scratch_agents' transfer/agent_tool
but wired through the registry so it appears as a normal tool to the LLM).
"""

from __future__ import annotations

from typing import Callable

from .tools.registry import ToolSpec, register


def create_transfer_tool(agent_name: str, runner: Callable[[str], str], description: str = "") -> ToolSpec:
    """Build a tool that dispatches `task` to another agent and returns its answer."""

    def _run(task: str) -> str:
        try:
            return runner(task)
        except Exception as e:  # noqa: BLE001
            return f"Transfer to {agent_name} failed: {e}"

    spec = ToolSpec(
        name=f"transfer_to_{agent_name}",
        description=description or f"Delegate a sub-task to the {agent_name} agent.",
        func=_run,
        parameters={
            "type": "object",
            "properties": {"task": {"type": "string", "description": "The sub-task to delegate"}},
            "required": ["task"],
        },
    )
    register(spec)
    return spec

"""Hierarchical multi-agent orchestration example.

Shows a parent agent that is given a list of independent child agents and
delegates tasks to the right specialist based on each child's description.

Run with the LLM deciding (auto):
    python examples/orchestrator_usage.py

Force sequential delegation:
    python examples/orchestrator_usage.py sequential

Force parallel execution of the tools in each turn:
    python examples/orchestrator_usage.py parallel
"""

from __future__ import annotations

import os
import sys

from dotenv import load_dotenv

from lumichy_agent import Agent, ExecutionContext, build_provider


def main(mode: str = "auto") -> None:
    load_dotenv()
    provider = build_provider(os.environ.get("DEFAULT_PROVIDER", "openai"))
    # AUTO_APPROVE=1 skips the interactive dangerous-tool prompt (non-interactive
    # runs). When unset we deliberately omit approval_callback so the Agent uses
    # its default (the interactive prompt); passing None would override it.
    approval = None
    if os.environ.get("AUTO_APPROVE") == "1":
        approval = lambda pending: pending.approve()  # noqa: E731
    agent_kwargs: dict = {}
    if approval is not None:
        agent_kwargs["approval_callback"] = approval

    # Independent child agents. Each has its own context; they could also carry
    # their own memory, MCP config, or code-execution backend.
    researcher = Agent(
        provider,
        context=ExecutionContext(),
        name="researcher",
        description="Good at web research and gathering the latest information. Returns facts as bullet points.",
        system_prompt="You are a researcher. Return concise bullet-point facts.",
        **agent_kwargs,
    )
    coder = Agent(
        provider,
        context=ExecutionContext(),
        name="coder",
        description="Good at implementing Python code and fixing bugs. Returns code with an explanation.",
        system_prompt=(
            "You are a Python programmer. Write correct, runnable code with a "
            "brief explanation."
        ),
        code_execution="e2b",
        **agent_kwargs,
    )

    # Parent orchestrator that routes tasks to the right child.
    parent = Agent(
        provider,
        context=ExecutionContext(),
        name="orchestrator",
        description="Coordinates tasks by delegating to the most suitable sub-agent.",
        sub_agents=[researcher, coder],
        orchestrator=True,
        execution_mode=mode,
        system_prompt=(
            "You are an orchestrator. Delegate each part of the user's request to "
            "the most suitable sub-agent via delegate_to_* tools, then summarize "
            "the combined results. If the request has multiple independent parts, "
            "call several delegate tools in the same turn."
        ),
        **agent_kwargs,
        verbose=True,
    )

    print(f"\n=== Orchestrator (execution_mode={mode!r}) ===")
    result = parent.run(
        "Research the latest trends among AI startups in Japan (summarize in 100 "
        "characters) and also show me code that implements quicksort."
    )
    print("\n=== Final Answer ===")
    print(result.output)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "parallel"
    if mode not in ("auto", "sequential", "parallel"):
        print("mode must be one of: auto, sequential, parallel")
        sys.exit(1)
    main(mode)

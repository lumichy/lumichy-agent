"""Example: using the tracing feature.

When an Agent is created with ``trace=True``, the entire run's state transitions
and tool calls are recorded into an ``AgentTrace``. An audit-ready JSON can be
obtained from ``result.trace``.

Run:
    python examples/trace_usage.py
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

from lumichy_agent import Agent, ExecutionContext, build_provider


def main() -> None:
    load_dotenv()
    provider = build_provider(os.environ.get("DEFAULT_PROVIDER", "openai"))

    # trace=True records the run history for auditing.
    agent = Agent(
        provider,
        context=ExecutionContext(),
        system_prompt="You are a helpful assistant. Answer concisely.",
        trace=True,   # enable tracing
        verbose=True,
    )

    import asyncio
    result = asyncio.run(agent.arun("Compute the sum of 1 to 10 in Python and just tell me the result."))

    print("\n=== Result ===")
    print(result.output)

    print("\n=== Trace info ===")
    trace = result.trace
    if trace is not None:
        print(f"trace_id      : {trace.trace_id}")
        print(f"parent_trace_id: {trace.parent_trace_id}")
        print(f"agent_name    : {trace.agent_name}")
        print(f"event_count   : {len(trace.events)}")
        print("\n--- events (kind / name / duration_ms) ---")
        for ev in trace.events:
            dur = f"{ev.duration_ms:.1f}ms" if ev.duration_ms else "-"
            print(f"  {ev.kind:<12} {ev.name or '':<20} {dur}")

    # Save to a JSON file for auditing.
    save_path = os.path.join(os.path.dirname(__file__), "trace_output.json")
    if trace is not None:
        trace.save(save_path)
        print(f"\nTrace saved to: {save_path}")


if __name__ == "__main__":
    main()

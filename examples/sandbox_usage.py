"""Example: sandboxed code execution (local backend, two-tier design).

This demonstrates proposal #1 from the sandbox analysis: a local-first sandbox
that plugs into lumichy-agent's existing safety model. ``execute_python`` and
``bash`` are registered as ``dangerous=True``, so they pass through the same
approval flow (built-in prompt / approval_callback) and PreToolUse hooks as any
other risky tool -- no separate permission system to maintain.

Run a local sandbox (default, no external dependency):
    python examples/sandbox_usage.py

Switch to E2B (requires `pip install e2b-code-interpreter` and the E2B_API_KEY
environment variable, e.g. in a .env file):
    python -c "import examples.sandbox_usage as m; m.main('e2b')"
"""

from __future__ import annotations

import os

from lumichy_agent import Agent, ExecutionContext, build_provider


def main(backend: str = "local") -> None:
    provider = build_provider(os.environ.get("DEFAULT_PROVIDER", "openai"))
    # code_execution selects the sandbox backend: "local" or "e2b".
    # The tools are dangerous, so the agent will ask for approval before running
    # any code (answer 'y' at the prompt to allow it). Set AUTO_APPROVE=1 to
    # skip the interactive prompt (e.g. for non-interactive runs).
    kwargs: dict = {
        "provider": provider,
        "context": ExecutionContext(),
        "code_execution": backend,
        "system_prompt": (
            "You are lumichy-agent. You can run code via the execute_python and "
            "bash tools inside a sandbox. Use them to compute answers. If a tool "
            "call is denied, report that it was blocked and never claim it ran."
        ),
        "verbose": True,
        "use_planning": True,
    }
    if os.environ.get("AUTO_APPROVE") == "1":
        kwargs["approval_callback"] = lambda pending: pending.approve()
    agent = Agent(**kwargs)
    # For E2B, the API key is read from the E2B_API_KEY env var (or a .env file)
    # -- never passed into the Agent constructor.
    print(f"\n=== Running agent with code_execution={backend!r} ===")
    result = agent.run(
        "Write a sort algorithm in Python and save it. Then prepare sample data, "
        "run the sort algorithm, and show the result."
    )
    print("\n=== Result ===")
    print(result.output)


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(__file__), ".."))
    import sys

    backend = sys.argv[1] if len(sys.argv) > 1 else "e2b"
    main(backend)

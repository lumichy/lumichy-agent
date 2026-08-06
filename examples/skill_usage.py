"""Example: skill system via Agent(skills_dir=...) (library usage).

How it works now
----------------
- At init, the Agent loads the *catalog* (name + description + triggers) of every
  skill under ``skills_dir``. Skill bodies stay unloaded.
- During ``run()``, the Agent asks the LLM which skills apply to the user query
  and discloses only those skills' bodies into the system prompt (Progressive
  Disclosure). If the LLM picks nothing, a trigger fallback still fires.

So you no longer build the prompt yourself -- just pass ``skills_dir``.

Run:
    pip install -e . requests
    export DEFAULT_MODEL=...   # optional, falls back to env/config
    python examples/skill_usage.py
"""

from __future__ import annotations

import os

from lumichy_agent import (
    Agent,
    ExecutionContext,
    build_provider,
)


def main() -> None:
    provider = build_provider("openai")

    # 1) Point the Agent at a skills directory. The catalog is loaded now;
    #    relevant skill bodies are disclosed at run() time.
    skills_dir = os.path.join(os.path.dirname(__file__), "..", "skills")
    agent = Agent(
        provider,
        context=ExecutionContext(),
        skills_dir=skills_dir,
        verbose=True,
    )
    print(f"[skills] catalog loaded: {len(agent.skills or [])} skill(s)")

    # 2) The agent resolves which skill(s) apply to THIS message on its own.
    message = "Summarize the README for me, please (tldr)."
    result = agent.run(message)
    print(f"\nAnswer: {result.output}\n")
    print(f"(tool calls: {result.tool_calls}, tokens: {result.tokens_used})")


def main_no_match() -> None:
    """When no skill matches, nothing is disclosed (graceful degradation)."""
    provider = build_provider("openai")
    agent = Agent(
        provider,
        context=ExecutionContext(),
        skills_dir=os.path.join(os.path.dirname(__file__), "..", "skills"),
        verbose=False,
    )
    result = agent.run("What is 2 + 2?")
    print(f"\n[no-match] Answer: {result.output}")


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(__file__), ".."))
    main()
    main_no_match()

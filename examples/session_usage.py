"""Session management example for lumichy-agent.

Demonstrates resuming a previous conversation by passing the same
``session_id`` to a new :class:`Agent`. Each run persists its transcript to
``.sessions/<session_id>.json`` and replays it on the next run, so the agent
"remembers" earlier turns without you re-sending them.

Run the first turn, then the second (same session_id) to see the resume:

    .venv/Scripts/python examples/session_usage.py

To start a fresh conversation, change SESSION_ID or omit it (an id is auto
generated and printed). Use ``--session <id>`` with the CLI to do the same.
"""

import asyncio
import os

from dotenv import load_dotenv

from lumichy_agent import Agent, ExecutionContext, build_provider
from lumichy_agent import tools  # noqa: F401  ensure registry import

load_dotenv()  # load DEFAULT_PROVIDER / OPENAI_API_KEY / DEFAULT_BASE_URL from .env

# A fixed id so the two turns below share one conversation. Change it (or set
# to None) to start a brand-new session.
SESSION_ID = "demo-session"

SESSION_DIR = os.path.join(os.getcwd(), ".sessions")


async def main() -> None:
    provider = build_provider("openai")

    print("=" * 60)
    print("TURN 1: first message in the session")
    print("=" * 60)
    agent1 = Agent(
        provider,
        context=ExecutionContext(),
        session_id=SESSION_ID,
        session_store_dir=SESSION_DIR,
        verbose=True,
    )
    print(f"[session_id: {agent1.session_id}]")
    r1 = await agent1.arun("My name is Lumichy and I like hiking.")
    print(f"\nAnswer: {r1.output}\n")

    print("=" * 60)
    print("TURN 2: resume the SAME session (no need to repeat context)")
    print("=" * 60)
    agent2 = Agent(
        provider,
        context=ExecutionContext(),
        session_id=SESSION_ID,
        session_store_dir=SESSION_DIR,
        verbose=True,
    )
    print(f"[session_id: {agent2.session_id}]")
    r2 = await agent2.arun("What is my name and what do I like to do?")
    print(f"\nAnswer: {r2.output}\n")

    # Sanity check: the resumed transcript should contain both user turns.
    user_turns = [m.text() for m in r2.messages if m.role == "user"]
    print(f"[resumed transcript has {len(user_turns)} user turns: "
          f"{'OK' if len(user_turns) >= 2 else 'FAIL'}]")


if __name__ == "__main__":
    asyncio.run(main())

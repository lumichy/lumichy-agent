"""Integrated session + long-term memory example for lumichy-agent.

Demonstrates combining SessionMemory (per-session transcript continuity) with
LongTermMemory (durable cross-session facts). The agent is given the
``remember`` / ``recall`` / ``forget`` tools and is expected to store a durable
fact on its own, then a *brand-new* agent (different process, same ids) recalls
it without the fact ever being re-stated.

    .venv/Scripts/python examples/memory_session_integration.py

Files written:
  .sessions/demo-integration.json   (session transcript)
  .atlas_memory.json                 (durable memories)
"""

import asyncio
import os

from dotenv import load_dotenv

from lumichy_agent import (
    Agent,
    ExecutionContext,
    LongTermMemory,
    build_provider,
)
from lumichy_agent import tools  # noqa: F401  ensure registry import

load_dotenv()  # load DEFAULT_PROVIDER / OPENAI_API_KEY / DEFAULT_BASE_URL from .env

SESSION_ID = "demo-integration"
SESSION_DIR = os.path.join(os.getcwd(), ".sessions")
MEM_PATH = os.path.join(os.getcwd(), ".atlas_memory.json")


async def main() -> None:
    provider = build_provider("openai")
    memory = LongTermMemory(path=MEM_PATH)

    print("=" * 60)
    print("TURN 1 (session + memory): share a durable preference")
    print("=" * 60)
    agent1 = Agent(
        provider,
        context=ExecutionContext(),
        long_term=memory,
        session_id=SESSION_ID,
        session_store_dir=SESSION_DIR,
        verbose=True,
    )
    print(f"[session_id: {agent1.session_id}]")
    r1 = await agent1.arun(
        "Remember this: my name is Lumichy and I prefer replies in Japanese."
    )
    print(f"\nAnswer: {r1.output}\n")

    print("=" * 60)
    print("TURN 2: resume SAME session, ask about the saved fact")
    print("=" * 60)
    memory2 = LongTermMemory(path=MEM_PATH)  # reloaded from disk
    agent2 = Agent(
        provider,
        context=ExecutionContext(),
        long_term=memory2,
        session_id=SESSION_ID,
        session_store_dir=SESSION_DIR,
        verbose=True,
    )
    print(f"[session_id: {agent2.session_id}]")
    r2 = await agent2.arun("What is my name? (use your memory if needed)")
    print(f"\nAnswer: {r2.output}\n")

    print(f"[session transcript entries: {len(agent2.session.messages())}]")
    print(f"[durable memories stored: {len(memory2)}]")


if __name__ == "__main__":
    asyncio.run(main())

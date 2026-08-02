"""Long-term memory example for lumichy-agent.

Shows the agent remembering a durable fact across separate runs/sessions and
later retrieving it with the ``recall`` tool.

    .venv/Scripts/python examples/long_term_memory_usage.py

The agent is equipped with ``remember`` / ``recall`` / ``forget`` tools (added
automatically whenever a ``LongTermMemory`` is passed to the Agent). Memories
survive process restarts because they are persisted to ``.atlas_memory.json``.
"""

import asyncio
import os

from dotenv import load_dotenv

from lumichy_agent import Agent, ExecutionContext, LongTermMemory, build_provider
from lumichy_agent import tools  # noqa: F401  ensure registry import

load_dotenv()  # load DEFAULT_PROVIDER / OPENAI_API_KEY / DEFAULT_BASE_URL from .env

MEM_PATH = os.path.join(os.getcwd(), ".atlas_memory.json")


async def main() -> None:
    provider = build_provider("openai")

    # Embedder is optional. When JINA_API_KEY is present, memories are embedded
    # for semantic (cosine) recall and the same provider can back RAG later.
    # Without it, recall falls back to offline keyword overlap and still works.
    embed = None
    try:
        from lumichy_agent import JinaEmbedder

        embed = JinaEmbedder()  # reads JINA_API_KEY from env
        print("[embedder] JinaEmbedder enabled — semantic recall active.")
    except Exception as e:  # noqa: BLE001
        print(f"[embedder] offline mode (no JINA_API_KEY): {e}")

    memory = LongTermMemory(path=MEM_PATH, embed=embed)

    print("=" * 60)
    print("STEP 1: user shares a durable preference -> agent remembers it")
    print("=" * 60)
    agent1 = Agent(
        provider,
        context=ExecutionContext(),
        long_term=memory,
        verbose=True,
    )
    r1 = await agent1.arun(
        "Please remember: I prefer responses in Japanese and I'm working on a "
        "MCP integration project."
    )
    print(f"\nAnswer: {r1.output}\n")

    print("=" * 60)
    print("STEP 2: brand-new agent, but SAME memory file -> can recall it")
    print("=" * 60)
    memory2 = LongTermMemory(path=MEM_PATH, embed=embed)  # reloaded from disk
    agent2 = Agent(
        provider,
        context=ExecutionContext(),
        long_term=memory2,
        verbose=True,
    )
    r2 = await agent2.arun("What language do I prefer and what project am I on?")
    print(f"\nAnswer: {r2.output}\n")

    print(f"[long-term memory persisted at: {MEM_PATH}]")
    print(f"[stored entries: {len(memory2)}]")

    # Demonstrate direct semantic recall against the stored memories.
    print("=" * 60)
    print("STEP 3: direct recall() over stored memories")
    print("=" * 60)
    for k, v, _ in memory2.recall("language preference and project", top_k=3):
        print(f"  - {k}: {v}")


if __name__ == "__main__":
    asyncio.run(main())



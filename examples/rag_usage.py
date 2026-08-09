"""Example: chromadb-backed RAG wired into the Agent.

Run:
    pip install -e ".[rag]" requests
    export JINA_API_KEY=...
    python examples/rag_usage.py

This builds (or reuses) a local chromadb index, then asks the Agent a question
that depends on the indexed document. The agent gets a ``rag_search`` tool and
the top chunks are also pre-injected into the system prompt.
"""

from __future__ import annotations

import asyncio
import os

from lumichy_agent import (
    Agent,
    ChromaStore,
    ExecutionContext,
    JinaEmbedder,
    build_provider,
    make_rag_tools,
)


DOC = """
Atlas is a from-scratch autonomous agent framework written in Python.
It separates thinking, acting, and observing into an explicit state machine.
Long-term memory stores durable facts and preferences as key/value entries.
The RAG subsystem indexes local documents with chromadb and retrieves the most
relevant passages for a query using cosine similarity over embedding vectors.
"""


async def main() -> None:
    provider = build_provider("openai")
    embedder = JinaEmbedder()  # reads JINA_API_KEY

    # Reuse an existing index if present, otherwise build a fresh one.
    index_dir = os.path.join(os.getcwd(), ".rag_index")
    store = ChromaStore(embedder=embedder, persist_directory=index_dir)
    # if store.count() == 0:
    #     store.add(DOC, source="atlas_overview.txt")
    #     print(f"[indexed {store.count()} chunks at {index_dir}]")

    # The store can also be reused across runs / shared by multiple agents.
    agent = Agent(
        provider,
        context=ExecutionContext(),
        rag_store=store,            # rag_search tool is auto-registered
        verbose=True,
    )

    r = await agent.arun("What is the capital of the Atlas federation?")
    print(f"\nAnswer: {r.output}\n")
    print(f"(tool calls: {r.tool_calls})")


if __name__ == "__main__":
    asyncio.run(main())

"""Async usage example for lumichy-agent.

Demonstrates `Agent.arun()`, which uses the provider's native async client so
that concurrent LLM calls do not block the event loop. Tool execution is
offloaded to a worker thread transparently.

Run:
    .venv/Scripts/python examples/async_usage.py
"""

import asyncio

from dotenv import load_dotenv

from lumichy_agent import Agent, ExecutionContext, build_provider
from lumichy_agent import tools  # noqa: F401  ensure registry import

load_dotenv()  # load DEFAULT_PROVIDER / OPENAI_API_KEY / DEFAULT_BASE_URL from .env


async def main() -> None:
    provider = build_provider("openai")  # reads DEFAULT_PROVIDER / DEFAULT_BASE_URL from env
    agent = Agent(provider, context=ExecutionContext())

    # Run two independent agents concurrently on the event loop.
    results = await asyncio.gather(
        agent.arun("What is 7 * 6? Use the calculator tool."),
        agent.arun("List the files in the current directory."),
    )
    for i, r in enumerate(results, 1):
        print(f"--- result {i} ---")
        print(r.output)
        print(f"(tool calls: {r.tool_calls}, tokens: {r.tokens_used})\n")


if __name__ == "__main__":
    asyncio.run(main())

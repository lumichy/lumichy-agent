"""Async usage example for lumichy-agent.

Demonstrates `Agent.arun()`, which uses the provider's native async client so
that concurrent LLM calls do not block the event loop. Tool execution is
offloaded to a worker thread transparently.

The agent's internal flow (system prompt, user prompt, think, tool_call,
tool results, reflect, final) is logged by the agent itself when constructed
with `verbose=True` -- no external instrumentation needed.

Run:
    .venv/Scripts/python examples/async_usage_simple.py
"""

import asyncio

from dotenv import load_dotenv

from lumichy_agent import Agent, ExecutionContext, build_provider
from lumichy_agent import tools  # noqa: F401  ensure registry import

load_dotenv()  # load DEFAULT_PROVIDER / OPENAI_API_KEY / DEFAULT_BASE_URL from .env


async def main() -> None:
    provider = build_provider("openai")  # reads DEFAULT_PROVIDER / DEFAULT_BASE_URL from env
    # verbose=True makes the agent log every internal step (system / user /
    # think / tool_call / observe / reflect / final) via its own logger.
    agent = Agent(provider, context=ExecutionContext(), verbose=True)

    result = await agent.arun("If Eliud Kipchoge could maintain his marathon pace, how many thousand hours to reach the Moon?")
    print(result.output)
    print(f"\n[tool calls: {result.tool_calls}, tokens: {result.tokens_used}]")


if __name__ == "__main__":
    asyncio.run(main())

"""Sample: two agents communicating over the A2A protocol.

Agent A (server) is exposed as an A2A agent, and agent B (client) uses the A2A
client (and a remote tool) to send a task to agent A and get the result.

An in-process ASGI transport is used to verify behavior, so no real HTTP server
needs to be started. In production you launch agent A with `uvicorn`.

Run:
    python examples/a2a_two_agents.py
"""

from __future__ import annotations

import asyncio
import os
import secrets

from dotenv import load_dotenv

from lumichy_agent import Agent, ExecutionContext, build_provider
from lumichy_agent.a2a import build_a2a_app


async def main() -> None:
    load_dotenv()
    provider = build_provider(os.environ.get("DEFAULT_PROVIDER", "openai"))

    # ------------------------------------------------------------------
    # Agent A: the side exposed as an A2A server
    # ------------------------------------------------------------------
    agent_a = Agent(
        provider,
        context=ExecutionContext(),
        name="math-agent",
        description="An agent that is good at calculation. Handles formulas and arithmetic tasks.",
        system_prompt=(
            "You are a math agent. You answer arithmetic questions and explain "
            "the calculation. Respond concisely."
        ),
    )
    # Clients must send this key. Use your own secret from the environment.
    api_key = os.environ.get("A2A_API_KEY") or secrets.token_urlsafe(32)
    app = build_a2a_app(agent_a, base_url="http://localhost:8000/", api_keys=api_key)

    # ------------------------------------------------------------------
    # Agent B: the side that calls agent A as an A2A client
    # ------------------------------------------------------------------
    agent_b = Agent(
        provider,
        context=ExecutionContext(),
        name="planner-agent",
        description="Makes plans and delegates calculations to other agents when needed.",
        system_prompt=(
            "You are a planning agent. When the user needs a calculation, delegate "
            "it to the remote math agent via the remote_math-agent tool, then "
            "report the result."
        ),
        verbose=True,
    )

    # ------------------------------------------------------------------
    # Agent B registers agent A (math-agent) as a "remote" tool
    # ------------------------------------------------------------------
    # [Production] Assume agent A is already running in a separate process via
    # uvicorn, and agent B calls it by specifying only the URL:
    #
    #     # start server with: uvicorn "examples.a2a_server:app" --port 8000
    #     from lumichy_agent.remote import RemoteAgent
    #     remote = RemoteAgent(name="math-agent", url="http://localhost:8000/", api_key=...)
    #     await create_remote_tool_async(remote)
    #
    # In this case RemoteAgent fetches the Agent Card over real HTTP and reflects
    # its capability description in the tool description. No app or transport is
    # needed.
    #
    # [This demo] To verify behavior in-process without starting a real HTTP
    # server, we inject the same agent A's FastAPI app as a test-only transport.
    # In real remote usage the transport is not specified.
    import httpx
    from lumichy_agent import create_remote_tool_async
    from lumichy_agent.remote import RemoteAgent

    remote = RemoteAgent(
        name="math-agent",
        url="http://localhost:8000/",              # the URL used in production
        api_key=api_key,
        transport=httpx.ASGITransport(app=app),     # in-process substitute for testing
    )
    await create_remote_tool_async(remote)

    # ------------------------------------------------------------------
    # Run a task on agent B and let it communicate with agent A
    # ------------------------------------------------------------------
    print("\n=== Agent B communicates with agent A (math-agent) ===")
    # Use arun so the async tool (remote_math-agent) can be awaited within the
    # existing event loop.
    result = await agent_b.arun("Calculate 1234 × 5678 and tell me just the result.")
    print("\n=== Agent B final answer ===")
    print(result.output)


if __name__ == "__main__":
    asyncio.run(main())

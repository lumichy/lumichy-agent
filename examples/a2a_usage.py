"""Example: using the A2A (Agent2Agent) protocol.

Shows the full flow of exposing a local Agent as an A2A server and sending a
task to it from an A2A client. For a real run check, an in-process HTTP test
client (httpx + asgi) is used.

Run:
    python examples/a2a_usage.py
"""

from __future__ import annotations

import asyncio
import os
import secrets

from dotenv import load_dotenv

from lumichy_agent import Agent, ExecutionContext, build_provider
from lumichy_agent.a2a import A2AClient, build_a2a_app


async def main() -> None:
    load_dotenv()
    provider = build_provider(os.environ.get("DEFAULT_PROVIDER", "openai"))

    # --- 1. Server side: expose an Agent as an A2A agent ---
    server_agent = Agent(
        provider,
        context=ExecutionContext(),
        name="demo-agent",
        description="An agent for the A2A demo. Answers concisely.",
        system_prompt="You are a helpful assistant. Answer concisely.",
    )
    # Clients must send this key. Use your own secret from the environment.
    api_key = os.environ.get("A2A_API_KEY") or secrets.token_urlsafe(32)
    app = build_a2a_app(server_agent, base_url="http://localhost:8000/", api_keys=api_key)

    print("=== 1. Agent Card ===")
    card = server_agent.a2a_card if hasattr(server_agent, "a2a_card") else None
    # The Agent Card is published under /.well-known/agent.json on the server.
    print("A2A server published at http://localhost:8000/")
    print("Agent Card: /.well-known/agent.json")

    # --- 2. Client side: talk via the A2A client (in-process test) ---
    # In a real launch you would use `uvicorn`, but the demo uses the ASGI
    # transport directly.
    import httpx

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost:8000") as ac:
        # 2-a. Fetch the Agent Card
        r = await ac.get("/.well-known/agent.json", headers={"A2A-Version": "1.0"})
        print("\n=== 2. Fetch Agent Card ===")
        card_data = r.json()
        print(f"  name     : {card_data['name']}")
        print(f"  desc     : {card_data['description']}")
        print(f"  skills   : {len(card_data['skills'])}")
        for s in card_data["skills"][:5]:
            print(f"    - {s['name']}: {s['description'][:40]}")

        # 2-b. Send a task via the A2A client (A2AClient)
        print("\n=== 3. Send task via A2A client ===")
        # For the in-process test, swap the A2AClient's internal httpx to the
        # ASGI transport.
        client = A2AClient("http://localhost:8000/", api_key=api_key)
        await client._client.aclose()
        client._client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://localhost:8000/",
            timeout=60.0,
        )
        try:
            task = await client.send_message("What is the capital of Japan? Answer in one word.")
            print(f"  task id      : {task.id}")
            print(f"  task state   : {task.state.value}")
            print(f"  task history : {len(task.history or [])} messages")
            if task.history:
                last = task.history[-1]
                print(f"  final reply  : {last.as_text()}")
        finally:
            await client.close()


if __name__ == "__main__":
    asyncio.run(main())

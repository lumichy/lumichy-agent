"""A2A（Agent2Agent）プロトコルの使用例。

A2A サーバでローカルの Agent を公開し、A2A クライアントからタスクを
送信して結果を取得する一連の流れを示す。実動確認のため、in-process の
HTTP テストクライアント（httpx + asgi）を使う。

実行方法:
    python examples/a2a_usage.py
"""

from __future__ import annotations

import asyncio
import os

from dotenv import load_dotenv

from lumichy_agent import Agent, ExecutionContext, build_provider
from lumichy_agent.a2a import A2AClient, build_a2a_app


async def main() -> None:
    load_dotenv()
    provider = build_provider(os.environ.get("DEFAULT_PROVIDER", "openai"))

    # --- 1. サーバ側: Agent を A2A エージェントとして公開 ---
    server_agent = Agent(
        provider,
        context=ExecutionContext(),
        name="demo-agent",
        description="A2A デモ用のエージェント。簡潔に回答する。",
        system_prompt="You are a helpful assistant. Answer concisely.",
    )
    app = build_a2a_app(server_agent, base_url="http://localhost:8000/")

    print("=== 1. Agent Card ===")
    card = server_agent.a2a_card if hasattr(server_agent, "a2a_card") else None
    # Agent Card はサーバの / 配下 .well-known/agent.json で公開される
    print("A2Aサーバを http://localhost:8000/ で公開しました")
    print("Agent Card: /.well-known/agent.json")

    # --- 2. クライアント側: A2A クライアントで通信（in-process テスト）---
    # 実際の起動は `uvicorn` で行うが、デモでは ASGI トランスポートを直接使う。
    import httpx

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost:8000") as ac:
        # 2-a. Agent Card 取得
        r = await ac.get("/.well-known/agent.json", headers={"A2A-Version": "1.0"})
        print("\n=== 2. Agent Card 取得 ===")
        card_data = r.json()
        print(f"  名前     : {card_data['name']}")
        print(f"  説明     : {card_data['description']}")
        print(f"  スキル数 : {len(card_data['skills'])}")
        for s in card_data["skills"][:5]:
            print(f"    - {s['name']}: {s['description'][:40]}")

        # 2-b. A2A クライアント（A2AClient）でタスク送信
        print("\n=== 3. A2A クライアントでタスク送信 ===")
        # in-process テストのため、A2AClient 内部の httpx を ASGI トランスポートに差し替え
        client = A2AClient("http://localhost:8000/")
        await client._client.aclose()
        client._client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://localhost:8000/",
            timeout=60.0,
        )
        try:
            task = await client.send_message("日本の首都はどこ？1語で答えて。")
            print(f"  task id      : {task.id}")
            print(f"  task state   : {task.state.value}")
            print(f"  task 履歴    : {len(task.history or [])} メッセージ")
            if task.history:
                last = task.history[-1]
                print(f"  最終応答     : {last.as_text()}")
        finally:
            await client.close()


if __name__ == "__main__":
    asyncio.run(main())

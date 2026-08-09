"""2体のエージェントが A2A プロトコルで通信するサンプル。

エージェントA（サーバ）を A2A エージェントとして公開し、エージェントB
（クライアント）が A2A クライアント（および remote ツール）を使って
エージェントAにタスクを送信して結果を得る。

in-process の ASGI トランスポートで動作確認するため、実HTTPサーバの起動は
不要。実運用では `uvicorn` でエージェントAを起動する。

実行方法:
    python examples/a2a_two_agents.py
"""

from __future__ import annotations

import asyncio
import os

from dotenv import load_dotenv

from lumichy_agent import Agent, ExecutionContext, build_provider
from lumichy_agent.a2a import build_a2a_app


async def main() -> None:
    load_dotenv()
    provider = build_provider(os.environ.get("DEFAULT_PROVIDER", "openai"))

    # ------------------------------------------------------------------
    # エージェントA: A2A サーバとして公開する側
    # ------------------------------------------------------------------
    agent_a = Agent(
        provider,
        context=ExecutionContext(),
        name="math-agent",
        description="計算が得意なエージェント。数式や計算タスクを処理する。",
        system_prompt=(
            "You are a math agent. You answer arithmetic questions and explain "
            "the calculation. Respond concisely."
        ),
    )
    app = build_a2a_app(agent_a, base_url="http://localhost:8000/")

    # ------------------------------------------------------------------
    # エージェントB: A2A クライアントとしてエージェントAを呼ぶ側
    # ------------------------------------------------------------------
    agent_b = Agent(
        provider,
        context=ExecutionContext(),
        name="planner-agent",
        description="計画を立て、必要なら他エージェントに計算を依頼する。",
        system_prompt=(
            "You are a planning agent. When the user needs a calculation, delegate "
            "it to the remote math agent via the remote_math-agent tool, then "
            "report the result."
        ),
        verbose=True,
    )

    # ------------------------------------------------------------------
    # エージェントB がエージェントA（math-agent）を「remote」ツールとして登録
    # ------------------------------------------------------------------
    # 【実運用】エージェントAは別プロセスで uvicorn で起動済みとし、
    # エージェントBは URL だけを指定して呼び出す:
    #
    #     # uvicorn "examples.a2a_server:app" --port 8000  でサーバ起動
    #     from lumichy_agent.remote import RemoteAgent
    #     remote = RemoteAgent(name="math-agent", url="http://localhost:8000/")
    #     await create_remote_tool_async(remote)
    #
    # この場合、RemoteAgent は実HTTPで Agent Card を取得し、その能力説明を
    # ツール説明に反映する。app や transport は不要。
    #
    # 【このデモ】実HTTPサーバを立てずに in-process で動作確認するため、
    # 同じエージェントAの FastAPI アプリを、テスト専用の transport として
    # 注入する。実際のリモート利用では transport は指定しない。
    import httpx
    from lumichy_agent import create_remote_tool_async
    from lumichy_agent.remote import RemoteAgent

    remote = RemoteAgent(
        name="math-agent",
        url="http://localhost:8000/",              # 実運用で指定するURL
        transport=httpx.ASGITransport(app=app),     # テスト用の in-process 代替
    )
    await create_remote_tool_async(remote)

    # ------------------------------------------------------------------
    # エージェントBにタスクを実行させ、エージェントAと通信させる
    # ------------------------------------------------------------------
    print("\n=== エージェントB が エージェントA（math-agent）と通信 ===")
    # async ツール（remote_math-agent）を既存のイベントループ内で await できる
    # よう、エージェントBも非同期の arun を使う。
    result = await agent_b.arun("1234 × 5678 を計算して、結果だけ教えてください。")
    print("\n=== エージェントB の最終回答 ===")
    print(result.output)


if __name__ == "__main__":
    asyncio.run(main())

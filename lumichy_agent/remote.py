"""リモート A2A エージェントクライアント。

:class:`RemoteAgent` は :class:`~lumichy_agent.a2a.A2AClient` をラップし、
リモートの A2A エージェントへタスクを送信して結果を取得する。完全な
A2A プロトコル（JSON-RPC 2.0、Task ライフサイクル、Agent Card）に対応する。

非同期（:meth:`RemoteAgent.asend`）と同期（:meth:`RemoteAgent.send`）の
両方を提供する。同期版は内部で ``asyncio.run()`` を呼ぶ。
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Optional

from .a2a.client import A2AClient


@dataclass
class RemoteAgent:
    """リモート A2A エージェントへのクライアント。

    Attributes:
        name: エージェント名（ツール名などに使用）。
        url: エージェントのベースURL。
        api_key: オプションの認証トークン。
        timeout: タイムアウト秒数。
        transport: オプションの httpx transport。in-process テスト用に
            ``httpx.ASGITransport(app)`` を渡せる。
    """

    name: str
    url: str
    api_key: Optional[str] = None
    timeout: float = 60.0
    transport: Any = None  # httpx.BaseTransport（遅延import回避のため Any）

    def _client(self) -> A2AClient:
        return A2AClient(
            self.url,
            api_key=self.api_key,
            timeout=self.timeout,
            transport=self.transport,
        )

    async def get_card(self) -> dict[str, Any]:
        """リモートエージェントの Agent Card を取得する。"""
        async with self._client() as client:
            card = await client.get_agent_card()
            return card.to_dict()

    async def asend(self, task: str) -> str:
        """タスクを送信し、最終回答テキストを返す（非同期）。

        Args:
            task: 送信するユーザーメッセージ。

        Returns:
            エージェントの応答テキスト。エラー時はエラーメッセージ文字列。
        """
        try:
            async with self._client() as client:
                result = await client.send_message(task)
                if result.history:
                    # 最後の agent メッセージが応答
                    for msg in reversed(result.history):
                        if msg.role.value == "agent":
                            return msg.as_text()
                if result.status and result.status.message:
                    return result.status.message.as_text()
                return result.id
        except Exception as e:  # noqa: BLE001
            return f"Remote agent error: {e}"

    def send(self, task: str) -> str:
        """タスクを送信し、最終回答テキストを返す（同期版）。

        内部で ``asyncio.run()`` を使う。async コンテキスト内では
        :meth:`asend` を使うこと。
        """
        return asyncio.run(self.asend(task))


def _build_tool_description(remote: RemoteAgent, card: Optional[dict[str, Any]], description: str) -> str:
    """ツールの説明文を組み立てる。

    優先順位:
      1. Agent Card の情報（``description`` と ``skills``）を基にした説明
      2. 明示指定された ``description``
      3. 汎用のフォールバック説明

    Args:
        remote: リモートエージェント。
        card: 取得できた Agent Card（dict）。なければ None。
        description: 呼び出し元が明示指定した説明。
    """
    if card and card.get("description"):
        skills = card.get("skills") or []
        skill_desc = "、".join(s.get("name", "") for s in skills[:8]) if skills else "（スキル情報なし）"
        return (
            f"Call the remote A2A agent '{remote.name}'. "
            f"Agent Card の説明: {card['description']} スキル: {skill_desc} "
            "このエージェントの能力に合うタスクを委譲する。"
        )
    if description:
        return description
    return f"Call the remote A2A agent '{remote.name}' and return its answer."


async def create_remote_tool_async(remote: RemoteAgent, description: str = "") -> None:
    """リモート A2A エージェントを呼び出せるツールとして登録する（非同期版）。

    Agent Card を取得してリモートエージェントの能力をツール説明に組み込む。
    カード取得に失敗した場合は、明示指定された ``description``（あれば）を
    使う。Agent Card の情報を優先する。

    Args:
        remote: 呼び出し対象の :class:`RemoteAgent`。
        description: フォールバック用の明示説明（Agent Card より低優先）。
    """
    from .tools.registry import ToolSpec, register

    card: Optional[dict[str, Any]] = None
    try:
        card = await remote.get_card()
    except Exception:  # noqa: BLE001 - カード取得失敗は致命的ではない
        card = None

    async def _run(task: str) -> str:
        return await remote.asend(task)

    spec = ToolSpec(
        name=f"remote_{remote.name}",
        description=_build_tool_description(remote, card, description),
        func=_run,
        parameters={
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "The task to send to the remote agent."}
            },
            "required": ["task"],
        },
    )
    register(spec)


def create_remote_tool(remote: RemoteAgent, description: str = "") -> None:
    """リモート A2A エージェントを呼び出せるツールとして登録する（同期版）。

    Agent Card を取得してリモートエージェントの能力をツール説明に組み込む
    （Card 情報を優先）。非同期コンテキスト内では :func:`create_remote_tool_async`
    を使うこと。

    Args:
        remote: 呼び出し対象の :class:`RemoteAgent`。
        description: フォールバック用の明示説明（Agent Card より低優先）。
    """
    asyncio.run(create_remote_tool_async(remote, description))

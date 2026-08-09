"""A2A クライアント。

リモート A2A エージェントに対して JSON-RPC 2.0 でタスクを送り、結果を
受け取る。タスクの非同期ライフサイクル（submitted → working → completed/
failed/...）に対応し、SSE ストリーミングも扱える。

使い方:
    client = A2AClient("https://example.com/")
    card = await client.get_agent_card()          # Agent Card 取得
    task = await client.send_message("こんにちは") # ブロッキング送信
    print(task)
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any, Callable, Optional

import httpx

from .models import AgentCard, Message, Task, TaskState

logger = logging.getLogger(__name__)

A2A_VERSION = "1.0"


class A2AError(Exception):
    """A2A プロトコルエラー（JSON-RPC error のラッパー）。"""

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.data = data


class A2AClient:
    """A2A エージェントへのクライアント。

    Args:
        base_url: リモートエージェントのベースURL（Agent Card は
            ``/.well-known/agent.json`` にあることを前提）。
        api_key: オプションの認証トークン。
        timeout: 各HTTPリクエストのタイムアウト秒数。
        version: A2Aプロトコルバージョン（既定 1.0）。
        transport: オプションの httpx transport。in-process テストで
            ``httpx.ASGITransport(app)`` を渡すと実HTTP通信せずに検証できる。
    """

    def __init__(
        self,
        base_url: str,
        *,
        api_key: Optional[str] = None,
        timeout: float = 60.0,
        version: str = A2A_VERSION,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/") + "/"
        self.api_key = api_key
        self.timeout = timeout
        self.version = version
        kwargs: dict[str, Any] = {"timeout": timeout}
        if transport is not None:
            kwargs["transport"] = transport
        self._client = httpx.AsyncClient(**kwargs)

    async def close(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "A2AClient":
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        await self.close()

    # ------------------------------------------------------------------
    # 低レベル JSON-RPC
    # ------------------------------------------------------------------
    def _headers(self, extra: Optional[dict[str, str]] = None) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "A2A-Version": self.version}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            headers.update(extra)
        return headers

    async def _rpc(self, method: str, params: dict[str, Any]) -> Any:
        """JSON-RPC 2.0 リクエストを送信し、result を返す。

        エラー時は :class:`A2AError` を投げる。
        """
        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": uuid.uuid4().hex,
            "method": method,
            "params": params,
        }
        resp = await self._client.post(self.base_url, json=payload, headers=self._headers())
        resp.raise_for_status()
        body = resp.json()
        if "error" in body:
            err = body["error"]
            raise A2AError(code=err.get("code", -32603), message=err.get("message", "A2A error"), data=err.get("data"))
        return body.get("result")

    # ------------------------------------------------------------------
    # Agent Card
    # ------------------------------------------------------------------
    async def get_agent_card(self) -> AgentCard:
        """エージェントの Agent Card を取得する。"""
        from .agent_card import agent_card_from_dict

        url = self.base_url.rstrip("/") + "/.well-known/agent.json"
        resp = await self._client.get(url, headers=self._headers())
        resp.raise_for_status()
        return agent_card_from_dict(resp.json())

    # ------------------------------------------------------------------
    # タスク送信
    # ------------------------------------------------------------------
    async def send_message(
        self,
        task: str,
        *,
        task_id: Optional[str] = None,
        context_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        history_length: Optional[int] = None,
    ) -> Task:
        """メッセージを送信し、タスクが終端状態になるまで待つ（ブロッキング）。

        Args:
            task: 送信するユーザーメッセージ。
            task_id: 既存タスクへの追記用（省略時は新規）。
            context_id: コンテキストID（論理グループ）。
            metadata: カスタムメタデータ。
            history_length: 返す履歴メッセージ数。

        Returns:
            終端状態の :class:`Task`。
        """
        message = Message.user(task, contextId=context_id, taskId=task_id)
        params: dict[str, Any] = {"message": message.to_dict()}
        config: dict[str, Any] = {"acceptedOutputModes": ["text/plain"]}
        if history_length is not None:
            config["historyLength"] = history_length
        params["configuration"] = config
        if metadata:
            params["metadata"] = metadata

        result = await self._rpc("message/send", params)
        return Task.from_dict(result)

    async def send_streaming(
        self,
        task: str,
        *,
        on_message: Optional[Callable[[Message], None]] = None,
        on_status: Optional[Callable[[TaskState], None]] = None,
        task_id: Optional[str] = None,
        context_id: Optional[str] = None,
    ) -> Task:
        """SSE ストリーミングでメッセージを送信する。

        ストリームから ``message`` / ``task`` / ``statusUpdate`` イベントを
        逐次処理し、終端状態の :class:`Task` を返す。

        Args:
            task: 送信するユーザーメッセージ。
            on_message: 各エージェントメッセージを受け取るコールバック。
            on_status: 各状態遷移を受け取るコールバック。
            task_id: 既存タスクへの追記用。
            context_id: コンテキストID。
        """
        from .models import StreamResponse

        message = Message.user(task, contextId=context_id, taskId=task_id)
        params: dict[str, Any] = {"message": message.to_dict()}

        headers = self._headers({"Accept": "text/event-stream"})
        final_task: Optional[Task] = None
        async with self._client.stream(
            "POST", self.base_url + "message/send", json={**{"jsonrpc": "2.0", "id": uuid.uuid4().hex, "method": "message/send", "params": params}}, headers=headers
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = json.loads(line[len("data:"):].strip())
                event = StreamResponse.from_dict(data)
                if event.message and on_message:
                    on_message(event.message)
                elif event.statusUpdate and on_status:
                    on_status(event.statusUpdate.status.state)
                elif event.task:
                    final_task = event.task
                    if on_status:
                        on_status(event.task.state)
        if final_task is None:
            raise A2AError(code=-32603, message="No terminal task received from stream")
        return final_task

    # ------------------------------------------------------------------
    # タスク操作
    # ------------------------------------------------------------------
    async def get_task(self, task_id: str, *, history_length: Optional[int] = None) -> Task:
        """タスクの現在状態を取得する。"""
        params: dict[str, Any] = {"id": task_id}
        if history_length is not None:
            params["historyLength"] = history_length
        result = await self._rpc("tasks/get", params)
        return Task.from_dict(result)

    async def cancel_task(self, task_id: str, *, metadata: Optional[dict[str, Any]] = None) -> Task:
        """タスクをキャンセルする。"""
        params: dict[str, Any] = {"id": task_id}
        if metadata:
            params["metadata"] = metadata
        result = await self._rpc("tasks/cancel", params)
        return Task.from_dict(result)

    async def list_tasks(
        self,
        *,
        context_id: Optional[str] = None,
        status: Optional[str] = None,
        page_size: Optional[int] = None,
        page_token: Optional[str] = None,
    ) -> list[Task]:
        """タスクを一覧取得する。"""
        params: dict[str, Any] = {}
        if context_id:
            params["contextId"] = context_id
        if status:
            params["status"] = status
        if page_size:
            params["pageSize"] = page_size
        if page_token:
            params["pageToken"] = page_token
        result = await self._rpc("tasks/list", params)
        return [Task.from_dict(t) for t in result]

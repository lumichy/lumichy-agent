"""A2A サーバ。

:class:`~lumichy_agent.Agent` を A2A プロトコルのエージェントとして公開する
FastAPI アプリを提供する。クライアントは Agent Card を取得し、JSON-RPC で
タスクを送信できる。

使い方:
    from lumichy_agent import Agent, build_provider
    from lumichy_agent.a2a.server import build_a2a_app

    agent = Agent(build_provider("openai"))
    app = build_a2a_app(agent, base_url="http://localhost:8000/")
    # uvicorn "lumichy_agent.a2a.server:app" 等で起動
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, AsyncIterator, Optional

from .models import (
    Artifact,
    Message,
    StreamResponse,
    Task,
    TaskState,
    TaskStatus,
    TaskStatusUpdateEvent,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, StreamingResponse


def _require_fastapi() -> None:
    """FastAPI が利用可能かを確認し、必要なシンボルをモジュールグローバルに注入する。

    遅延インポートすることで、fastapi（a2a の optional dependency）なしでも
    パッケージ本体のインポートを可能にする。注入した名前をモジュールの
    ``globals()`` に登録するのは、``from __future__ import annotations`` により
    FastAPI がルート関数の文字列アノテーション（例: ``Request``）をモジュール
    グローバル経由で解決するため。ローカルスコープの import だけだと解決できず、
    パラメータが body/query として誤認識されて 422 になる。
    """
    try:
        from fastapi import FastAPI, Request
        from fastapi.responses import JSONResponse, StreamingResponse

        g = globals()
        g["FastAPI"] = FastAPI
        g["Request"] = Request
        g["JSONResponse"] = JSONResponse
        g["StreamingResponse"] = StreamingResponse
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "A2A server requires the 'fastapi' package. "
            "Install it with: pip install 'lumichy-agent[a2a]'"
        ) from e


class TaskStore:
    """メモリ内のタスクストア。タスクIDごとに状態と履歴を保持する。"""

    def __init__(self) -> None:
        self._tasks: dict[str, Task] = {}
        self._contexts: dict[str, list[Message]] = {}

    def create(self, *, context_id: Optional[str] = None) -> Task:
        task_id = uuid.uuid4().hex
        if context_id is None:
            context_id = uuid.uuid4().hex
        now = _now()
        task = Task(
            id=task_id,
            state=TaskState.SUBMITTED,
            contextId=context_id,
            status=TaskStatus(state=TaskState.SUBMITTED, timestamp=now),
            history=[],
        )
        self._tasks[task_id] = task
        return task

    def get(self, task_id: str) -> Optional[Task]:
        return self._tasks.get(task_id)

    def update_state(self, task_id: str, state: TaskState, message: Optional[Message] = None) -> Task:
        task = self._tasks[task_id]
        task.state = state
        task.status = TaskStatus(state=state, message=message, timestamp=_now())
        return task

    def add_message(self, task_id: str, message: Message) -> Task:
        task = self._tasks[task_id]
        if task.history is None:
            task.history = []
        task.history.append(message)
        return task

    def set_artifact(self, task_id: str, artifact: Artifact) -> Task:
        task = self._tasks[task_id]
        if task.artifacts is None:
            task.artifacts = []
        task.artifacts.append(artifact)
        return task


def _now() -> str:
    """ISO 8601 UTC タイムスタンプ。"""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class A2AServer:
    """1つの :class:`Agent` を A2A プロトコルで公開するロジック本体。

    タスクの受付・ライフサイクル管理・エージェント実行・SSE生成を担う。
    ``app`` プロパティ（FastAPI）を Web フレームワークとして利用する。
    """

    def __init__(
        self,
        agent: Any,
        *,
        base_url: str,
        version: str = "1.0",
        streaming: bool = True,
    ) -> None:
        self.agent = agent
        self.base_url = base_url.rstrip("/") + "/"
        self.version = version
        self.streaming = streaming
        self.store = TaskStore()
        self._subscribers: dict[str, list[asyncio.Queue]] = {}
        self._running_tasks: dict[str, asyncio.Task] = {}
        self.app = self._build_app()

    # ------------------------------------------------------------------
    # Agent Card
    # ------------------------------------------------------------------
    def _agent_card(self) -> dict[str, Any]:
        from .agent_card import build_agent_card_from_agent

        card = build_agent_card_from_agent(
            self.agent,
            base_url=self.base_url,
            version=self.version,
            streaming=self.streaming,
        )
        return card.to_dict()

    # ------------------------------------------------------------------
    # タスク実行
    # ------------------------------------------------------------------
    async def _run_agent_task(self, task_id: str, user_message: Message) -> None:
        """エージェントにタスクを渡し、完了まで状態を更新する。

        ``Agent.arun`` の結果（テキスト出力）を agent メッセージとして
        Task に記録し、ターミナル状態へ遷移させる。
        """
        try:
            self.store.update_state(task_id, TaskState.WORKING)
            self._publish_status(task_id, TaskState.WORKING)

            # エージェントに実行させる。ユーザーメッセージのテキストを渡す。
            prompt = user_message.as_text()
            result = await self.agent.arun(prompt)

            response_msg = Message.agent(result.output, contextId=self.store.get(task_id).contextId, taskId=task_id)
            self.store.add_message(task_id, response_msg)
            self.store.update_state(task_id, TaskState.COMPLETED, message=response_msg)
            self._publish(task_id, StreamResponse(task=Task.from_dict(self.store.get(task_id).to_dict())))
        except Exception as e:  # noqa: BLE001
            logger.exception("Agent task %s failed", task_id)
            error_msg = Message.agent(f"Error: {e}", taskId=task_id)
            self.store.update_state(task_id, TaskState.FAILED, message=error_msg)
            self._publish(task_id, StreamResponse(task=Task.from_dict(self.store.get(task_id).to_dict())))

    def _publish(self, task_id: str, response: StreamResponse) -> None:
        """ストリーム購読者にイベントを配信する。"""
        for q in self._subscribers.get(task_id, []):
            q.put_nowait(response)

    def _publish_status(self, task_id: str, state: TaskState) -> None:
        task = self.store.get(task_id)
        if task is None:
            return
        event = TaskStatusUpdateEvent(
            taskId=task_id, contextId=task.contextId or "", status=TaskStatus(state=state, timestamp=_now())
        )
        self._publish(task_id, StreamResponse(statusUpdate=event))

    # ------------------------------------------------------------------
    # JSON-RPC ハンドラ
    # ------------------------------------------------------------------
    async def _handle(self, method: str, params: dict[str, Any]) -> Any:
        """JSON-RPC メソッドをディスパッチする。"""
        if method == "message/send":
            return await self._handle_send(params)
        if method == "tasks/get":
            return self._handle_get(params)
        if method == "tasks/cancel":
            return await self._handle_cancel(params)
        if method == "tasks/list":
            return self._handle_list(params)
        raise A2AUnsupported(method)

    async def _handle_send(self, params: dict[str, Any]) -> dict[str, Any]:
        message_data = params["message"]
        user_message = Message.from_dict(message_data)
        task_id = params.get("taskId") or user_message.taskId
        context_id = params.get("contextId") or user_message.contextId

        if task_id and self.store.get(task_id):
            task = self.store.get(task_id)
        else:
            task = self.store.create(context_id=context_id)

        # クライアントから contextId が指定され、サーバが生成したものと異なる場合を吸収
        self.store.add_message(task.id, user_message)
        if task.state == TaskState.SUBMITTED:
            self.store.update_state(task.id, TaskState.WORKING)
            self._publish_status(task.id, TaskState.WORKING)

        # バックグラウンドでエージェントを実行
        runner = asyncio.create_task(self._run_agent_task(task.id, user_message))
        self._running_tasks[task.id] = runner

        # returnImmediately なら即座に submitted を返す。既定は完了を待つ。
        config = params.get("configuration") or {}
        if config.get("returnImmediately"):
            return self.store.get(task.id).to_dict()

        await runner
        return self.store.get(task.id).to_dict()

    async def _handle_send_stream(self, params: dict[str, Any]) -> AsyncIterator[str]:
        """SSE ストリームを生成する（SendStreamingMessage 相当）。"""
        message_data = params["message"]
        user_message = Message.from_dict(message_data)
        task_id = params.get("taskId") or user_message.taskId
        context_id = params.get("contextId") or user_message.contextId

        if task_id and self.store.get(task_id):
            task = self.store.get(task_id)
        else:
            task = self.store.create(context_id=context_id)

        self.store.add_message(task.id, user_message)
        self.store.update_state(task.id, TaskState.WORKING)

        # 購読者キューを登録
        queue: asyncio.Queue = asyncio.Queue()
        self._subscribers.setdefault(task.id, []).append(queue)

        # 初期状態を送信
        yield self._sse(StreamResponse(task=Task.from_dict(self.store.get(task.id).to_dict())))

        runner = asyncio.create_task(self._run_agent_task(task.id, user_message))
        self._running_tasks[task.id] = runner

        try:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=0.5)
                    yield self._sse(event)
                    if self.store.get(task.id).is_terminal:
                        break
                except asyncio.TimeoutError:
                    if self.store.get(task.id).is_terminal:
                        break
        finally:
            self._subscribers.setdefault(task.id, []).remove(queue)

    def _sse(self, response: StreamResponse) -> str:
        return f"data: {json.dumps(response.to_dict(), ensure_ascii=False)}\n\n"

    def _handle_get(self, params: dict[str, Any]) -> dict[str, Any]:
        task = self.store.get(params["id"])
        if task is None:
            raise A2ANotFound(params["id"])
        return task.to_dict()

    async def _handle_cancel(self, params: dict[str, Any]) -> dict[str, Any]:
        task_id = params["id"]
        task = self.store.get(task_id)
        if task is None:
            raise A2ANotFound(task_id)
        if task.is_terminal:
            raise A2ANotCancelable(task_id)
        # 実行中タスクをキャンセル
        runner = self._running_tasks.pop(task_id, None)
        if runner:
            runner.cancel()
        self.store.update_state(task_id, TaskState.CANCELED)
        self._publish_status(task_id, TaskState.CANCELED)
        return self.store.get(task_id).to_dict()

    def _handle_list(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        context_id = params.get("contextId")
        status = params.get("status")
        tasks = self.store._tasks.values()
        if context_id:
            tasks = [t for t in tasks if t.contextId == context_id]
        if status:
            tasks = [t for t in tasks if t.state.value == status]
        return [t.to_dict() for t in tasks]

    # ------------------------------------------------------------------
    # FastAPI アプリ
    # ------------------------------------------------------------------
    def _build_app(self) -> Any:
        # `_require_fastapi()` が FastAPI / Request / JSONResponse /
        # StreamingResponse をモジュールグローバルに注入済み。
        _require_fastapi()

        app = FastAPI(title=f"A2A: {getattr(self.agent, 'name', 'agent')}")

        @app.get("/.well-known/agent.json")
        async def agent_card() -> dict[str, Any]:
            return self._agent_card()

        @app.post("/")
        async def rpc_endpoint(http_request: Request) -> JSONResponse:
            body = await http_request.json()
            method = body.get("method", "")
            params = body.get("params", {})
            try:
                result = await self._handle(method, params)
                return JSONResponse({"jsonrpc": "2.0", "id": body.get("id"), "result": result})
            except A2ANotFound as e:
                return JSONResponse({"jsonrpc": "2.0", "id": body.get("id"), "error": {"code": -32001, "message": str(e)}}, status_code=404)
            except A2ANotCancelable as e:
                return JSONResponse({"jsonrpc": "2.0", "id": body.get("id"), "error": {"code": -32002, "message": str(e)}}, status_code=400)
            except A2AUnsupported as e:
                return JSONResponse({"jsonrpc": "2.0", "id": body.get("id"), "error": {"code": -32601, "message": str(e)}}, status_code=400)
            except Exception as e:  # noqa: BLE001
                logger.exception("RPC error")
                return JSONResponse({"jsonrpc": "2.0", "id": body.get("id"), "error": {"code": -32603, "message": str(e)}}, status_code=500)

        @app.post("/message/send")
        async def message_send(http_request: Request) -> StreamingResponse:
            body = await http_request.json()
            params = body.get("params", {})
            return StreamingResponse(self._handle_send_stream(params), media_type="text/event-stream")

        return app


class A2ANotFound(Exception):
    """タスクが見つからないエラー（-32001）。"""


class A2ANotCancelable(Exception):
    """タスクをキャンセルできないエラー（-32002）。"""


class A2AUnsupported(Exception):
    """未対応メソッドエラー（-32601）。"""


def build_a2a_app(agent: Any, *, base_url: str, version: str = "1.0", streaming: bool = True) -> Any:
    """:class:`~lumichy_agent.Agent` を A2A サーバとして公開する FastAPI アプリを作る。

    Args:
        agent: 公開する Agent インスタンス。
        base_url: このサーバのベースURL。
        version: A2Aプロトコルバージョン。
        streaming: SSEストリーミング対応か。

    Returns:
        FastAPI アプリ。uvicorn で起動する。
    """
    server = A2AServer(agent, base_url=base_url, version=version, streaming=streaming)
    return server.app

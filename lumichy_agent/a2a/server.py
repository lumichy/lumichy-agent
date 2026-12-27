"""A2A サーバ。

:class:`~lumichy_agent.Agent` を A2A プロトコルのエージェントとして公開する
FastAPI アプリを提供する。クライアントは Agent Card を取得し、JSON-RPC で
タスクを送信できる。

使い方:
    from lumichy_agent import Agent, build_provider
    from lumichy_agent.a2a.server import build_a2a_app

    agent = Agent(build_provider("openai"))
    app = build_a2a_app(agent, base_url="http://localhost:8000/", api_keys=os.environ["A2A_API_KEY"])
    # uvicorn "my_module:app" 等で起動
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, AsyncIterator, Optional, Union

from ..memory import SessionMemory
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
    from fastapi import FastAPI, HTTPException, Request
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
        from fastapi import FastAPI, HTTPException, Request
        from fastapi.responses import JSONResponse, StreamingResponse

        g = globals()
        g["FastAPI"] = FastAPI
        g["HTTPException"] = HTTPException
        g["Request"] = Request
        g["JSONResponse"] = JSONResponse
        g["StreamingResponse"] = StreamingResponse
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "A2A server requires the 'fastapi' package. "
            "Install it with: pip install 'lumichy-agent[a2a]'"
        ) from e


class TaskStore:
    """メモリ内のタスクストア。タスクIDごとに状態・履歴・所有者を保持する。"""

    def __init__(self) -> None:
        self._tasks: dict[str, Task] = {}
        self._owners: dict[str, str] = {}

    def create(self, *, user: str, context_id: Optional[str] = None) -> Task:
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
        self._owners[task_id] = user
        return task

    def get(self, task_id: str) -> Optional[Task]:
        return self._tasks.get(task_id)

    def get_owned(self, task_id: str, user: str) -> Task:
        """``user`` のタスクを返す。他人のタスクは、存在しない場合と同じエラーにする。"""
        task = self._tasks.get(task_id)
        if task is None or self._owners[task_id] != user:
            raise A2ANotFound(f"Task not found: {task_id}")
        return task

    def owned(self, user: str) -> list[Task]:
        return [t for t in self._tasks.values() if self._owners[t.id] == user]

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


class _Conversation:
    """1つの会話（利用者 + contextId）の履歴と、同時実行を防ぐロック。"""

    def __init__(self, session: SessionMemory) -> None:
        self.session = session
        self.lock = asyncio.Lock()


# メモリに残す会話数の上限。Agent がセッションをファイルに保存する設定なら、
# 追い出された会話も次のメッセージでファイルから復元される。
_MAX_CONVERSATIONS = 1000


def _check_api_keys(api_keys: Union[str, dict[str, str], None]) -> dict[str, str]:
    """``api_keys`` を {利用者名: 鍵} に揃える。空の鍵や重複した鍵はエラーにする。"""
    keys = {"default": api_keys} if isinstance(api_keys, str) else dict(api_keys or {})
    for user, key in keys.items():
        if not user or not isinstance(key, str) or not key.strip():
            raise ValueError(f"A2A API key for user {user!r} is empty")
        keys[user] = key.strip()  # 環境変数やファイルから読むと改行が付いていることがある
    if len(set(keys.values())) != len(keys):
        raise ValueError("each A2A user needs a different API key")
    return keys


def _uses_mcp(agent: Any) -> bool:
    return bool(agent.mcp_config) or any(_uses_mcp(c) for c in agent.sub_agents)


class A2AServer:
    """1つの :class:`Agent` を A2A プロトコルで公開するロジック本体。

    渡された ``agent`` は設定のひな形として使い、実行のたびに
    ``Agent.new_conversation`` で会話専用のコピーを作る。会話は認証された
    利用者と contextId の組で区別し、履歴は ``_Conversation`` が持つ。

    タスクの受付・ライフサイクル管理・エージェント実行・SSE生成を担う。
    ``app`` プロパティ（FastAPI）を Web フレームワークとして利用する。
    """

    def __init__(
        self,
        agent: Any,
        *,
        base_url: str,
        api_keys: Union[str, dict[str, str], None] = None,
        allow_unauthenticated: bool = False,
        version: str = "1.0",
        streaming: bool = True,
    ) -> None:
        self._api_keys = _check_api_keys(api_keys)
        if not self._api_keys and not allow_unauthenticated:
            raise ValueError(
                "The A2A server needs api_keys: anyone who can reach it could run the agent's tools. "
                "Pass api_keys, or allow_unauthenticated=True if access is restricted in another way."
            )
        # 利用者を名前で区別するときだけ、長期メモリも利用者ごとに分ける。
        self._separate_memory = isinstance(api_keys, dict)
        self.agent = agent
        self.base_url = base_url.rstrip("/") + "/"
        self.version = version
        self.streaming = streaming
        self.store = TaskStore()
        self._subscribers: dict[str, list[asyncio.Queue]] = {}
        self._running_tasks: dict[str, asyncio.Task] = {}
        self._conversations: OrderedDict[str, _Conversation] = OrderedDict()
        # MCP ツールは共有のレジストリに登録され、実行が終わると切断される。
        # 並行して実行すると、他の会話が使っている接続を切ってしまう。
        self._mcp_lock = asyncio.Lock() if _uses_mcp(agent) else None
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
            bearer_auth=bool(self._api_keys),
        )
        return card.to_dict()

    # ------------------------------------------------------------------
    # 認証と会話の分離
    # ------------------------------------------------------------------
    def _authenticate(self, request: Request) -> str:
        """リクエストの利用者名を返す。鍵が正しくなければ 401 にする。"""
        if not self._api_keys:
            return ""
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        given = token.strip().encode("utf-8")
        found = None
        # 応答時間から鍵を推測されないよう、一致しても最後まで比較する。
        for user, key in self._api_keys.items():
            if hmac.compare_digest(given, key.encode("utf-8")):
                found = user
        if scheme.lower() != "bearer" or found is None:
            raise HTTPException(401, "Invalid or missing API key", headers={"WWW-Authenticate": "Bearer"})
        return found

    def _conversation(self, user: str, context_id: str) -> tuple[str, _Conversation]:
        """利用者と contextId に対応する会話を返す（なければ作る）。

        contextId はクライアントが自由に決められるため、利用者名と合わせて
        ハッシュにする。他人の contextId を指定しても別の会話になり、
        セッションのファイル名に使っても安全。
        """
        raw = json.dumps([user, context_id]).encode("utf-8")
        key = "a2a-" + hashlib.sha256(raw).hexdigest()[:32]
        conv = self._conversations.get(key)
        if conv is None:
            saved = self.agent.session
            if saved is not None and saved.session_id:
                session = SessionMemory.load_or_create(key, saved.store_dir, saved.max_tokens)
            else:
                session = SessionMemory()  # session_id がないのでファイルには保存されない
            conv = self._conversations[key] = _Conversation(session)
            if len(self._conversations) > _MAX_CONVERSATIONS:
                idle = next((k for k, c in self._conversations.items() if c is not conv and not c.lock.locked()), None)
                if idle is not None:
                    del self._conversations[idle]
        self._conversations.move_to_end(key)
        return key, conv

    # ------------------------------------------------------------------
    # タスク実行
    # ------------------------------------------------------------------
    async def _run_agent_task(self, task_id: str, user_message: Message) -> None:
        """エージェントにタスクを渡し、完了まで状態を更新する。

        ``Agent.arun`` の結果（テキスト出力）を agent メッセージとして
        Task に記録し、ターミナル状態へ遷移させる。同じ会話のタスクは
        1つずつ順に実行する。
        """
        try:
            self.store.update_state(task_id, TaskState.WORKING)
            self._publish_status(task_id, TaskState.WORKING)

            task = self.store.get(task_id)
            user = self.store._owners[task_id]
            key, conv = self._conversation(user, task.contextId)
            async with conv.lock:
                if self._mcp_lock is None:
                    output = await self._run_turn(key, conv, user, user_message.as_text())
                else:
                    async with self._mcp_lock:
                        output = await self._run_turn(key, conv, user, user_message.as_text())

            response_msg = Message.agent(output, contextId=task.contextId, taskId=task_id)
            self.store.add_message(task_id, response_msg)
            self.store.update_state(task_id, TaskState.COMPLETED, message=response_msg)
            self._publish(task_id, StreamResponse(task=Task.from_dict(self.store.get(task_id).to_dict())))
        except Exception as e:  # noqa: BLE001
            logger.exception("Agent task %s failed", task_id)
            error_msg = Message.agent(f"Error: {e}", taskId=task_id)
            self.store.update_state(task_id, TaskState.FAILED, message=error_msg)
            self._publish(task_id, StreamResponse(task=Task.from_dict(self.store.get(task_id).to_dict())))

    async def _run_turn(self, key: str, conv: _Conversation, user: str, prompt: str) -> str:
        """会話専用の Agent で1ターン実行する。それまでの履歴は session から入る。"""
        agent = self.agent.new_conversation(
            session=conv.session, session_id=key, user=user if self._separate_memory else ""
        )
        try:
            return (await agent.arun(prompt)).output
        except BaseException as e:  # キャンセル (CancelledError) も含む
            # 結果のないツール呼び出しが履歴に残ると、次のターンが API に拒否される。
            agent.close_interrupted_turn("the task was canceled" if isinstance(e, asyncio.CancelledError) else str(e))
            raise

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
    async def _handle(self, method: str, params: dict[str, Any], user: str) -> Any:
        """JSON-RPC メソッドをディスパッチする。"""
        if method == "message/send":
            return await self._handle_send(params, user)
        if method == "tasks/get":
            return self._handle_get(params, user)
        if method == "tasks/cancel":
            return await self._handle_cancel(params, user)
        if method == "tasks/list":
            return self._handle_list(params, user)
        raise A2AUnsupported(method)

    def _accept(self, params: dict[str, Any], user: str) -> tuple[Task, Message]:
        """受信メッセージを、新しいタスクか利用者自身の既存タスクに記録する。"""
        user_message = Message.from_dict(params["message"])
        task_id = params.get("taskId") or user_message.taskId
        context_id = params.get("contextId") or user_message.contextId

        if task_id:
            task = self.store.get_owned(task_id, user)
            if task_id in self._running_tasks:
                raise A2ABusy(f"Task {task_id} is still running")
        else:
            task = self.store.create(user=user, context_id=context_id)
        self.store.add_message(task.id, user_message)
        self.store.update_state(task.id, TaskState.WORKING)
        return task, user_message

    def _start(self, task_id: str, user_message: Message) -> asyncio.Task:
        """エージェントをバックグラウンドで実行する。"""
        runner = asyncio.create_task(self._run_agent_task(task_id, user_message))
        self._running_tasks[task_id] = runner

        def _finished(done: asyncio.Task) -> None:
            if self._running_tasks.get(task_id) is done:
                del self._running_tasks[task_id]

        runner.add_done_callback(_finished)
        return runner

    async def _handle_send(self, params: dict[str, Any], user: str) -> dict[str, Any]:
        task, user_message = self._accept(params, user)
        runner = self._start(task.id, user_message)

        # returnImmediately なら即座に working を返す。既定は完了を待つ。
        config = params.get("configuration") or {}
        if not config.get("returnImmediately"):
            # await runner だと、tasks/cancel されたときにこのリクエストまで中断される。
            await asyncio.wait({runner})
        return self.store.get(task.id).to_dict()

    async def _stream(self, task: Task, user_message: Message) -> AsyncIterator[str]:
        """SSE ストリームを生成する（SendStreamingMessage 相当）。"""
        # 購読者キューを登録
        queue: asyncio.Queue = asyncio.Queue()
        self._subscribers.setdefault(task.id, []).append(queue)

        # 初期状態を送信
        yield self._sse(StreamResponse(task=Task.from_dict(self.store.get(task.id).to_dict())))

        self._start(task.id, user_message)

        try:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=0.5)
                    yield self._sse(event)
                    # store の状態で判断すると、キューに残った最終結果を送る前に終わることがある。
                    status = event.task.status if event.task else event.statusUpdate.status
                    if status.state.is_terminal:
                        break
                except asyncio.TimeoutError:
                    if queue.empty() and self.store.get(task.id).is_terminal:
                        break
        finally:
            self._subscribers.setdefault(task.id, []).remove(queue)

    def _sse(self, response: StreamResponse) -> str:
        return f"data: {json.dumps(response.to_dict(), ensure_ascii=False)}\n\n"

    def _handle_get(self, params: dict[str, Any], user: str) -> dict[str, Any]:
        return self.store.get_owned(params["id"], user).to_dict()

    async def _handle_cancel(self, params: dict[str, Any], user: str) -> dict[str, Any]:
        task_id = params["id"]
        task = self.store.get_owned(task_id, user)
        if task.is_terminal:
            raise A2ANotCancelable(task_id)
        # 実行中タスクをキャンセル
        runner = self._running_tasks.pop(task_id, None)
        if runner:
            runner.cancel()
        self.store.update_state(task_id, TaskState.CANCELED)
        self._publish_status(task_id, TaskState.CANCELED)
        return self.store.get(task_id).to_dict()

    def _handle_list(self, params: dict[str, Any], user: str) -> list[dict[str, Any]]:
        context_id = params.get("contextId")
        status = params.get("status")
        tasks = self.store.owned(user)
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
            user = self._authenticate(http_request)
            body = await http_request.json()
            method = body.get("method", "")
            params = body.get("params", {})
            try:
                result = await self._handle(method, params, user)
                return JSONResponse({"jsonrpc": "2.0", "id": body.get("id"), "result": result})
            except Exception as e:  # noqa: BLE001
                return self._error_response(body.get("id"), e)

        @app.post("/message/send", response_model=None)
        async def message_send(http_request: Request) -> Union[StreamingResponse, JSONResponse]:
            user = self._authenticate(http_request)
            body = await http_request.json()
            try:
                # ストリームを始めた後ではエラーを返せないので、受付は先に済ませる。
                task, user_message = self._accept(body.get("params", {}), user)
            except Exception as e:  # noqa: BLE001
                return self._error_response(body.get("id"), e)
            return StreamingResponse(self._stream(task, user_message), media_type="text/event-stream")

        return app

    @staticmethod
    def _error_response(request_id: Any, e: Exception) -> JSONResponse:
        for kind, code, status in (
            (A2ANotFound, -32001, 404),
            (A2ANotCancelable, -32002, 400),
            (A2ABusy, -32004, 409),
            (A2AUnsupported, -32601, 400),
        ):
            if isinstance(e, kind):
                break
        else:
            logger.error("RPC error", exc_info=e)
            code, status = -32603, 500
        error = {"code": code, "message": str(e)}
        return JSONResponse({"jsonrpc": "2.0", "id": request_id, "error": error}, status_code=status)


class A2ANotFound(Exception):
    """タスクが見つからないエラー（-32001）。"""


class A2ANotCancelable(Exception):
    """タスクをキャンセルできないエラー（-32002）。"""


class A2ABusy(Exception):
    """実行中のタスクにメッセージを追加しようとしたエラー（-32004）。"""


class A2AUnsupported(Exception):
    """未対応メソッドエラー（-32601）。"""


def build_a2a_app(
    agent: Any,
    *,
    base_url: str,
    api_keys: Union[str, dict[str, str], None] = None,
    allow_unauthenticated: bool = False,
    version: str = "1.0",
    streaming: bool = True,
) -> Any:
    """:class:`~lumichy_agent.Agent` を A2A サーバとして公開する FastAPI アプリを作る。

    Args:
        agent: 公開する Agent インスタンス。設定のひな形として使い、会話は
            contextId ごとに分けて実行する。
        base_url: このサーバのベースURL。
        api_keys: クライアントが ``Authorization: Bearer <鍵>`` で送る鍵。
            文字列なら全員で1つの鍵を使う。``{"alice": "...", "bob": "..."}`` なら
            利用者を区別し、会話・タスク・長期メモリが互いに見えなくなる。
        allow_unauthenticated: 鍵なしで公開する。別の手段でアクセスを制限して
            いる場合だけ使う。
        version: A2Aプロトコルバージョン。
        streaming: SSEストリーミング対応か。

    Returns:
        FastAPI アプリ。uvicorn で起動する。
    """
    server = A2AServer(
        agent,
        base_url=base_url,
        api_keys=api_keys,
        allow_unauthenticated=allow_unauthenticated,
        version=version,
        streaming=streaming,
    )
    return server.app

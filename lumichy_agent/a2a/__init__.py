"""A2A（Agent2Agent）プロトコル v1.0.0 サポート。

クライアント（:class:`A2AClient`）とサーバ（:func:`build_a2a_app`）の両方を
提供する。クライアントはリモート A2A エージェントへタスクを送信し、
サーバはローカルの :class:`~lumichy_agent.Agent` を A2A エージェントとして
公開する。
"""

from __future__ import annotations

from .client import A2AError, A2AClient
from .models import (
    AgentCapabilities,
    AgentCard,
    AgentSkill,
    Artifact,
    Message,
    Part,
    Role,
    StreamResponse,
    Task,
    TaskArtifactUpdateEvent,
    TaskState,
    TaskStatus,
    TaskStatusUpdateEvent,
)
from .server import A2AServer, build_a2a_app

__all__ = [
    # client
    "A2AClient",
    "A2AError",
    # server
    "A2AServer",
    "build_a2a_app",
    # models
    "AgentCapabilities",
    "AgentCard",
    "AgentSkill",
    "Artifact",
    "Message",
    "Part",
    "Role",
    "StreamResponse",
    "Task",
    "TaskArtifactUpdateEvent",
    "TaskState",
    "TaskStatus",
    "TaskStatusUpdateEvent",
]

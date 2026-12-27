"""A2A（Agent2Agent）プロトコル v1.0.0 のデータ型定義。

JSON フィールドは camelCase、enum は SCREAMING_SNAKE_CASE でシリアライズする
（A2A v1.0.0 仕様）。dataclass から ``to_dict()`` でJSON化し、
``from_dict()`` で復元する。

参考: https://a2a-protocol.org/latest/specification/
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


# ---------------------------------------------------------------------------
# 列挙型
# ---------------------------------------------------------------------------
class Role(str, Enum):
    """メッセージ送信者の役割。"""

    USER = "user"
    AGENT = "agent"


class TaskState(str, Enum):
    """Task のライフサイクル状態。

    ターミナル（終端）状態: completed / failed / canceled / rejected
    インタラプト（中断）状態: input-required / auth-required
    """

    UNSPECIFIED = "unspecified"
    SUBMITTED = "submitted"
    WORKING = "working"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"
    REJECTED = "rejected"
    INPUT_REQUIRED = "input-required"
    AUTH_REQUIRED = "auth-required"

    @property
    def is_terminal(self) -> bool:
        """ターミナル（終端）状態かどうか。"""
        return self in (TaskState.COMPLETED, TaskState.FAILED, TaskState.CANCELED, TaskState.REJECTED)

    @property
    def is_interrupted(self) -> bool:
        """中断（ユーザー介入が必要）状態かどうか。"""
        return self in (TaskState.INPUT_REQUIRED, TaskState.AUTH_REQUIRED)


# ---------------------------------------------------------------------------
# Part
# ---------------------------------------------------------------------------
@dataclass
class Part:
    """メッセージの内容断片。

    text / raw / url / data の**いずれか1つ**だけを持つ。複数持つことはできない。
    """

    text: Optional[str] = None
    raw: Optional[str] = None  # base64 エンコードされたバイト列
    url: Optional[str] = None
    data: Any = None
    metadata: Optional[dict[str, Any]] = None
    filename: Optional[str] = None
    mediaType: Optional[str] = None

    @classmethod
    def text_part(cls, text: str, **kwargs: Any) -> "Part":
        """テキスト Part を作る。"""
        return cls(text=text, **kwargs)

    @classmethod
    def raw_part(cls, data: bytes, media_type: str, **kwargs: Any) -> "Part":
        """バイナリ Part（base64）を作る。"""
        import base64

        return cls(raw=base64.b64encode(data).decode("ascii"), mediaType=media_type, **kwargs)

    @classmethod
    def url_part(cls, url: str, **kwargs: Any) -> "Part":
        """URL Part を作る。"""
        return cls(url=url, **kwargs)

    @classmethod
    def data_part(cls, data: Any, **kwargs: Any) -> "Part":
        """構造化データ Part を作る。"""
        return cls(data=data, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {}
        if self.text is not None:
            d["text"] = self.text
        elif self.raw is not None:
            d["raw"] = self.raw
        elif self.url is not None:
            d["url"] = self.url
        elif self.data is not None:
            d["data"] = self.data
        if self.metadata:
            d["metadata"] = self.metadata
        if self.filename:
            d["filename"] = self.filename
        if self.mediaType:
            d["mediaType"] = self.mediaType
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Part":
        return cls(
            text=d.get("text"),
            raw=d.get("raw"),
            url=d.get("url"),
            data=d.get("data"),
            metadata=d.get("metadata"),
            filename=d.get("filename"),
            mediaType=d.get("mediaType"),
        )

    def as_text(self) -> str:
        """Part をプレーンテキストに変換する（クライアント表示・処理用）。"""
        if self.text is not None:
            return self.text
        if self.url:
            return self.url
        if self.data is not None:
            return str(self.data)
        if self.raw is not None:
            return f"[raw binary part, mediaType={self.mediaType or 'unknown'}]"
        return ""


# ---------------------------------------------------------------------------
# Message
# ---------------------------------------------------------------------------
@dataclass
class Message:
    """A2A メッセージ。1つの送信者の発言を表す。"""

    messageId: str
    role: Role
    parts: list[Part]
    contextId: Optional[str] = None
    taskId: Optional[str] = None
    metadata: Optional[dict[str, Any]] = None
    extensions: Optional[list[str]] = None
    referenceTaskIds: Optional[list[str]] = None

    @classmethod
    def user(cls, text: str, *, message_id: Optional[str] = None, **kwargs: Any) -> "Message":
        """ユーザー送信メッセージを作る。"""
        return cls(
            messageId=message_id or uuid.uuid4().hex,
            role=Role.USER,
            parts=[Part.text_part(text)],
            **kwargs,
        )

    @classmethod
    def agent(cls, text: str, *, message_id: Optional[str] = None, **kwargs: Any) -> "Message":
        """エージェント応答メッセージを作る。"""
        return cls(
            messageId=message_id or uuid.uuid4().hex,
            role=Role.AGENT,
            parts=[Part.text_part(text)],
            **kwargs,
        )

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "messageId": self.messageId,
            "role": self.role.value,
            "parts": [p.to_dict() for p in self.parts],
        }
        if self.contextId:
            d["contextId"] = self.contextId
        if self.taskId:
            d["taskId"] = self.taskId
        if self.metadata:
            d["metadata"] = self.metadata
        if self.extensions:
            d["extensions"] = self.extensions
        if self.referenceTaskIds:
            d["referenceTaskIds"] = self.referenceTaskIds
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Message":
        return cls(
            messageId=d.get("messageId", uuid.uuid4().hex),
            role=Role(d.get("role", "agent")),
            parts=[Part.from_dict(p) for p in d.get("parts", [])],
            contextId=d.get("contextId"),
            taskId=d.get("taskId"),
            metadata=d.get("metadata"),
            extensions=d.get("extensions"),
            referenceTaskIds=d.get("referenceTaskIds"),
        )

    def as_text(self) -> str:
        """メッセージの全 Part をテキストに結合する。"""
        return "\n".join(p.as_text() for p in self.parts)


# ---------------------------------------------------------------------------
# Task
# ---------------------------------------------------------------------------
@dataclass
class TaskStatus:
    """Task の状態スナップショット。"""

    state: TaskState
    message: Optional[Message] = None
    timestamp: Optional[str] = None  # ISO 8601 UTC

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"state": self.state.value}
        if self.message:
            d["message"] = self.message.to_dict()
        if self.timestamp:
            d["timestamp"] = self.timestamp
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TaskStatus":
        return cls(
            state=TaskState(d.get("state", "unspecified")),
            message=Message.from_dict(d["message"]) if d.get("message") else None,
            timestamp=d.get("timestamp"),
        )


@dataclass
class Artifact:
    """Task が生成した成果物。"""

    artifactId: str
    parts: list[Part]
    name: Optional[str] = None
    description: Optional[str] = None
    metadata: Optional[dict[str, Any]] = None
    extensions: Optional[list[str]] = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"artifactId": self.artifactId, "parts": [p.to_dict() for p in self.parts]}
        if self.name:
            d["name"] = self.name
        if self.description:
            d["description"] = self.description
        if self.metadata:
            d["metadata"] = self.metadata
        if self.extensions:
            d["extensions"] = self.extensions
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Artifact":
        return cls(
            artifactId=d.get("artifactId", uuid.uuid4().hex),
            parts=[Part.from_dict(p) for p in d.get("parts", [])],
            name=d.get("name"),
            description=d.get("description"),
            metadata=d.get("metadata"),
            extensions=d.get("extensions"),
        )

    def as_text(self) -> str:
        return "\n".join(p.as_text() for p in self.parts)


@dataclass
class Task:
    """A2A タスク。クライアントからのリクエスト単位。"""

    id: str
    state: TaskState
    contextId: Optional[str] = None
    status: Optional[TaskStatus] = None
    artifacts: Optional[list[Artifact]] = None
    history: Optional[list[Message]] = None
    metadata: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "status": (self.status or TaskStatus(state=self.state)).to_dict(),
        }
        if self.contextId:
            d["contextId"] = self.contextId
        if self.artifacts:
            d["artifacts"] = [a.to_dict() for a in self.artifacts]
        if self.history:
            d["history"] = [m.to_dict() for m in self.history]
        if self.metadata:
            d["metadata"] = self.metadata
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Task":
        status = TaskStatus.from_dict(d["status"]) if d.get("status") else TaskStatus(state=TaskState.UNSPECIFIED)
        return cls(
            id=d.get("id", uuid.uuid4().hex),
            state=status.state,
            contextId=d.get("contextId"),
            status=status,
            artifacts=[Artifact.from_dict(a) for a in d.get("artifacts", [])] or None,
            history=[Message.from_dict(m) for m in d.get("history", [])] or None,
            metadata=d.get("metadata"),
        )

    @property
    def is_terminal(self) -> bool:
        return self.state.is_terminal


# ---------------------------------------------------------------------------
# Agent Card
# ---------------------------------------------------------------------------
@dataclass
class AgentSkill:
    """エージェントのスキル（能力）記述。"""

    id: str
    name: str
    description: str
    tags: list[str] = field(default_factory=list)
    examples: Optional[list[str]] = None
    inputModes: Optional[list[str]] = None
    outputModes: Optional[list[str]] = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "tags": self.tags,
        }
        if self.examples:
            d["examples"] = self.examples
        if self.inputModes:
            d["inputModes"] = self.inputModes
        if self.outputModes:
            d["outputModes"] = self.outputModes
        return d


@dataclass
class AgentCapabilities:
    """エージェントのプロトコル能力。"""

    streaming: bool = True
    pushNotifications: bool = False
    extendedAgentCard: bool = False
    extensions: Optional[list[str]] = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "streaming": self.streaming,
            "pushNotifications": self.pushNotifications,
            "extendedAgentCard": self.extendedAgentCard,
        }
        if self.extensions:
            d["extensions"] = self.extensions
        return d


@dataclass
class AgentCard:
    """エージェントを外部から発見・呼び出すための自己記述（A2A Agent Card）。"""

    name: str
    description: str
    url: str
    version: str
    capabilities: AgentCapabilities
    defaultInputModes: list[str]
    defaultOutputModes: list[str]
    skills: list[AgentSkill]
    provider: Optional[dict[str, Any]] = None
    documentationUrl: Optional[str] = None
    iconUrl: Optional[str] = None
    securitySchemes: Optional[dict[str, Any]] = None
    security: Optional[list[dict[str, list[str]]]] = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "url": self.url,
            "version": self.version,
            "capabilities": self.capabilities.to_dict(),
            "defaultInputModes": self.defaultInputModes,
            "defaultOutputModes": self.defaultOutputModes,
            "skills": [s.to_dict() for s in self.skills],
        }
        if self.provider:
            d["provider"] = self.provider
        if self.documentationUrl:
            d["documentationUrl"] = self.documentationUrl
        if self.iconUrl:
            d["iconUrl"] = self.iconUrl
        if self.securitySchemes:
            d["securitySchemes"] = self.securitySchemes
        if self.security:
            d["security"] = self.security
        return d


# ---------------------------------------------------------------------------
# StreamResponse / 更新イベント（SSE 用）
# ---------------------------------------------------------------------------
@dataclass
class TaskStatusUpdateEvent:
    """Task の状態変化を通知するストリームイベント。"""

    taskId: str
    contextId: str
    status: TaskStatus

    def to_dict(self) -> dict[str, Any]:
        return {
            "taskId": self.taskId,
            "contextId": self.contextId,
            "status": self.status.to_dict(),
        }


@dataclass
class TaskArtifactUpdateEvent:
    """Task の成果物更新を通知するストリームイベント。"""

    taskId: str
    contextId: str
    artifact: Artifact
    append: bool = False
    lastChunk: bool = False

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "taskId": self.taskId,
            "contextId": self.contextId,
            "artifact": self.artifact.to_dict(),
        }
        if self.append:
            d["append"] = True
        if self.lastChunk:
            d["lastChunk"] = True
        return d


@dataclass
class StreamResponse:
    """SSE ストリームの1イベント。task / message / statusUpdate / artifactUpdate の1つ。"""

    task: Optional[Task] = None
    message: Optional[Message] = None
    statusUpdate: Optional[TaskStatusUpdateEvent] = None
    artifactUpdate: Optional[TaskArtifactUpdateEvent] = None

    def to_dict(self) -> dict[str, Any]:
        if self.task:
            return {"task": self.task.to_dict()}
        if self.message:
            return {"message": self.message.to_dict()}
        if self.statusUpdate:
            return {"statusUpdate": self.statusUpdate.to_dict()}
        if self.artifactUpdate:
            return {"artifactUpdate": self.artifactUpdate.to_dict()}
        return {}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StreamResponse":
        if "task" in d:
            return cls(task=Task.from_dict(d["task"]))
        if "message" in d:
            return cls(message=Message.from_dict(d["message"]))
        if "statusUpdate" in d:
            s = d["statusUpdate"]
            return cls(statusUpdate=TaskStatusUpdateEvent(
                taskId=s["taskId"], contextId=s["contextId"], status=TaskStatus.from_dict(s["status"])
            ))
        if "artifactUpdate" in d:
            a = d["artifactUpdate"]
            return cls(artifactUpdate=TaskArtifactUpdateEvent(
                taskId=a["taskId"], contextId=a["contextId"], artifact=Artifact.from_dict(a["artifact"])
            ))
        return cls()

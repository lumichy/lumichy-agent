"""Atlas Agent public API."""

from .a2a import (
    A2AClient,
    A2AError,
    A2AServer,
    AgentCard,
    Artifact,
    Message as A2AMessage,
    Part,
    Role,
    Task as A2ATask,
    TaskState,
    build_a2a_app,
)
from .agent import Agent
from .context import ExecutionContext, PendingToolCall
from .embeddings import JinaEmbedder, Embedder, make_embedder
from .hooks import HookRunner, HookDef, HookGroup, HookOutcome, make_hook_handler
from .llm import LlmProvider, build_provider
from .memory import LongTermMemory, SessionMemory
from .orchestration import agent_name, child_description, register_delegate_tools
from .planning import Plan, Task, create_plan
from .rag import ChromaStore, VectorStore, build_index, chunk_text, cosine
from .rag_tools import build_context, make_rag_tools
from .remote import RemoteAgent, create_remote_tool, create_remote_tool_async
from .skills import build_skills_prompt, catalog_prompt, discover_skills, load_skill_catalog, resolve_skills, select_skills
from .tools import registry
from .tools.builtins import *  # noqa: F401,F403  (register built-in tools)
from .tools.sandbox import execute_python, bash  # noqa: F401  (register sandbox tools)
from .trace import AgentTrace, TraceEvent
from .types import AgentEvent, AgentEventHandler, AgentResult, ContentItem, Message, ToolCall, ToolResult

__all__ = [
    "Agent",
    "ExecutionContext",
    "PendingToolCall",
    "LlmProvider",
    "build_provider",
    "LongTermMemory",
    "SessionMemory",
    "register_delegate_tools",
    "agent_name",
    "child_description",
    "VectorStore",
    "ChromaStore",
    "build_index",
    "chunk_text",
    "cosine",
    "build_context",
    "make_rag_tools",
    "discover_skills",
    "catalog_prompt",
    "select_skills",
    "build_skills_prompt",
    "load_skill_catalog",
    "resolve_skills",
    "JinaEmbedder",
    "Embedder",
    "make_embedder",
    "Plan",
    "Task",
    "create_plan",
    "A2AClient",
    "A2AError",
    "A2AServer",
    "AgentCard",
    "Artifact",
    "A2AMessage",
    "Part",
    "Role",
    "A2ATask",
    "TaskState",
    "build_a2a_app",
    "RemoteAgent",
    "create_remote_tool",
    "create_remote_tool_async",
    "registry",
    "AgentEvent",
    "AgentEventHandler",
    "AgentResult",
    "AgentTrace",
    "TraceEvent",
    "ContentItem",
    "Message",
    "ToolCall",
    "ToolResult",
    "HookRunner",
    "HookDef",
    "HookGroup",
    "HookOutcome",
    "make_hook_handler",
]

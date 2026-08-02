"""Atlas Agent public API."""

from .agent import Agent
from .context import ExecutionContext
from .embeddings import JinaEmbedder, Embedder, make_embedder
from .llm import LlmProvider, build_provider
from .memory import LongTermMemory, SessionMemory
from .planning import Plan, Task, create_plan
from .rag import VectorStore, build_index, chunk_text, cosine
from .tools import registry
from .tools.builtins import *  # noqa: F401,F403  (register built-in tools)
from .types import AgentResult, ContentItem, Message, ToolCall, ToolResult

__all__ = [
    "Agent",
    "ExecutionContext",
    "LlmProvider",
    "build_provider",
    "LongTermMemory",
    "SessionMemory",
    "VectorStore",
    "build_index",
    "chunk_text",
    "cosine",
    "JinaEmbedder",
    "Embedder",
    "make_embedder",
    "Plan",
    "Task",
    "create_plan",
    "registry",
    "AgentResult",
    "ContentItem",
    "Message",
    "ToolCall",
    "ToolResult",
]

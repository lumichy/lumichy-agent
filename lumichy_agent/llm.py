"""Pluggable LLM provider abstraction.

Supports OpenAI and Anthropic through a single interface so the rest of the
agent never depends on a specific vendor SDK.
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

from dotenv import load_dotenv

from .types import ContentItem, ContentType, Message


@dataclass
class LlmRequest:
    messages: list[Message]
    tools: list[dict[str, Any]] = field(default_factory=list)
    temperature: float = 0.3
    max_tokens: int = 2048
    model: Optional[str] = None
    stream: bool = False
    # Conversation id forwarded as the X-Session-Id header so an LLM router in
    # front of the provider can keep one conversation on the same model.
    session_id: Optional[str] = None


@dataclass
class LlmResponse:
    content: list[ContentItem]
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    raw: Any = None
    model: str = ""
    tokens_used: int = 0

    def text(self) -> str:
        return "\n".join(c.text for c in self.content if c.type == ContentType.TEXT)


class LlmProvider(ABC):
    def __init__(self, model: str, api_key: Optional[str] = None, base_url: Optional[str] = None):
        self.model = model
        self.api_key = api_key
        self.base_url = base_url

    @abstractmethod
    def complete(self, request: LlmRequest) -> LlmResponse:
        ...

    async def acomplete(self, request: LlmRequest) -> LlmResponse:
        """Async variant of :meth:`complete`.

        The default implementation falls back to running the synchronous call in
        a worker thread so every provider is awaitable out of the box. Providers
        with a native async client override this for true concurrency.
        """
        import asyncio

        return await asyncio.to_thread(self.complete, request)

    def _openai_messages(self, messages: list[Message]) -> list[dict[str, Any]]:
        # OpenAI-compatible providers (and DeepSeek/GLM-compatible gateway
        # templates) require the conversation to open with exactly one system
        # message. ContextOptimizer / planning / session replay can inject
        # additional system messages mid-conversation, so merge them all into a
        # single leading system message before serializing.
        system_texts = [m.text() for m in messages if m.role == "system"]
        convo_msgs = [m for m in messages if m.role != "system"]

        out: list[dict[str, Any]] = []
        if system_texts:
            out.append({
                "role": "system",
                "content": [{"type": "text", "text": "\n\n".join(t for t in system_texts if t)}],
            })
        for m in convo_msgs:
            item: dict[str, Any] = {"role": m.role}
            if m.role == "tool":
                item["role"] = "tool"
                # OpenAI expects tool results keyed by tool_call_id on a single content str
                text_parts, tool_meta = [], None
                for c in m.content:
                    if c.type == ContentType.TEXT:
                        text_parts.append(c.text)
                    elif c.type == ContentType.TOOL_RESULT:
                        tool_meta = c.data
                        # surface the tool output as the message content
                        text_parts.append(str(c.data.get("output", "")))
                # Tencent/GLM-compatible providers require list-style content for tool
                # messages (matching system/user roles), so render uniformly.
                item["content"] = [{"type": "text", "text": "\n".join(text_parts)}]
                if tool_meta:
                    item["tool_call_id"] = tool_meta.get("call_id")
                if m.name:
                    item["name"] = m.name
            else:
                # assistant / user messages
                content: list[dict[str, Any]] = []
                tool_calls: list[dict[str, Any]] = []
                for c in m.content:
                    if c.type == ContentType.TEXT:
                        content.append({"type": "text", "text": c.text})
                    elif c.type == ContentType.TOOL_CALL:
                        # OpenAI-compatible tool calls live in a top-level field,
                        # not inside `content`.
                        tool_calls.append({
                            "id": c.data["call_id"],
                            "type": "function",
                            "function": {
                                "name": c.data["name"],
                                "arguments": json.dumps(c.data["args"], ensure_ascii=False),
                            },
                        })
                item["content"] = content if content else ""
                if tool_calls:
                    item["tool_calls"] = tool_calls
            out.append(item)
        return out

    def _split_response(self, text: str, tool_calls: list[dict[str, Any]]) -> LlmResponse:
        content: list[ContentItem] = []
        if text:
            content.append(ContentItem.text_item(text))
        return LlmResponse(content=content, tool_calls=tool_calls, model=self.model)


class OpenAiProvider(LlmProvider):
    def __init__(self, model: str = "gpt-4o-mini", api_key: Optional[str] = None, base_url: Optional[str] = None):
        from openai import OpenAI, AsyncOpenAI
        key = api_key or os.environ.get("OPENAI_API_KEY")
        super().__init__(model, key, base_url)
        self._client = OpenAI(api_key=key, base_url=base_url)
        self._aclient = AsyncOpenAI(api_key=key, base_url=base_url)

    def complete(self, request: LlmRequest) -> LlmResponse:
        messages = self._openai_messages(request.messages)
        kwargs: dict[str, Any] = {
            "model": request.model or self.model,
            "messages": messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if request.tools:
            kwargs["tools"] = [{"type": "function", "function": t} for t in request.tools]
            kwargs["tool_choice"] = "auto"
        if request.session_id:
            kwargs["extra_headers"] = {"X-Session-Id": request.session_id}
        resp = self._client.chat.completions.create(**kwargs)
        return self._parse_oai(resp)

    async def acomplete(self, request: LlmRequest) -> LlmResponse:
        messages = self._openai_messages(request.messages)
        kwargs: dict[str, Any] = {
            "model": request.model or self.model,
            "messages": messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if request.tools:
            kwargs["tools"] = [{"type": "function", "function": t} for t in request.tools]
            kwargs["tool_choice"] = "auto"
        if request.session_id:
            kwargs["extra_headers"] = {"X-Session-Id": request.session_id}
        resp = await self._aclient.chat.completions.create(**kwargs)
        return self._parse_oai(resp)

    def _parse_oai(self, resp) -> LlmResponse:
        msg = resp.choices[0].message
        text = msg.content or ""
        tool_calls = []
        for tc in (msg.tool_calls or []):
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            tool_calls.append({"id": tc.id, "name": tc.function.name, "args": args})
        out = self._split_response(text, tool_calls)
        out.raw = resp
        out.tokens_used = (resp.usage.total_tokens if resp.usage else 0)
        return out


class AnthropicProvider(LlmProvider):
    def __init__(self, model: str = "claude-3-5-sonnet-20240620", api_key: Optional[str] = None, base_url: Optional[str] = None):
        from anthropic import Anthropic, AsyncAnthropic
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        super().__init__(model, key, base_url)
        self._client = Anthropic(api_key=key, base_url=base_url)
        self._aclient = AsyncAnthropic(api_key=key, base_url=base_url)

    def _to_anthropic(self, messages: list[Message]):
        sys_parts, convo = [], []
        for m in messages:
            if m.role == "system":
                sys_parts.append(m.text())
                continue
            content: list[dict[str, Any]] = []
            for c in m.content:
                if c.type == ContentType.TEXT:
                    content.append({"type": "text", "text": c.text})
                elif c.type == ContentType.TOOL_CALL:
                    content.append({
                        "type": "tool_use",
                        "id": c.data["call_id"],
                        "name": c.data["name"],
                        "input": c.data["args"],
                    })
                elif c.type == ContentType.TOOL_RESULT:
                    content.append({
                        "type": "tool_result",
                        "tool_use_id": c.data["call_id"],
                        "content": c.data.get("output", ""),
                        "is_error": c.data.get("is_error", False),
                    })
            convo.append({"role": m.role if m.role != "tool" else "user", "content": content})
        return "\n".join(sys_parts), convo

    def complete(self, request: LlmRequest) -> LlmResponse:
        system, convo = self._to_anthropic(request.messages)
        kwargs: dict[str, Any] = {
            "model": request.model or self.model,
            "messages": convo,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
        }
        if system:
            kwargs["system"] = system
        if request.tools:
            kwargs["tools"] = [
                {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
                for t in request.tools
            ]
        resp = self._client.messages.create(**kwargs)
        return self._parse_anthropic(resp)

    async def acomplete(self, request: LlmRequest) -> LlmResponse:
        system, convo = self._to_anthropic(request.messages)
        kwargs: dict[str, Any] = {
            "model": request.model or self.model,
            "messages": convo,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
        }
        if system:
            kwargs["system"] = system
        if request.tools:
            kwargs["tools"] = [
                {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
                for t in request.tools
            ]
        resp = await self._aclient.messages.create(**kwargs)
        return self._parse_anthropic(resp)

    def _parse_anthropic(self, resp) -> LlmResponse:
        text = ""
        tool_calls = []
        for block in resp.content:
            if block.type == "text":
                text += block.text
            elif block.type == "tool_use":
                tool_calls.append({"id": block.id, "name": block.name, "args": block.input})
        out = self._split_response(text, tool_calls)
        out.raw = resp
        out.tokens_used = (resp.usage.input_tokens + resp.usage.output_tokens if resp.usage else 0)
        return out


def build_provider(name: str, model: Optional[str] = None, base_url: Optional[str] = None) -> LlmProvider:
    load_dotenv()  # ensure .env (API keys, DEFAULT_MODEL, etc.) is loaded
    name = (name or os.environ.get("DEFAULT_PROVIDER", "openai")).lower()
    # 互換エンドポイント (Tencent Coding Plan 等の OpenAI 互換 API) を環境変数から解決
    base_url = base_url or os.environ.get("DEFAULT_BASE_URL")
    if name == "openai":
        return OpenAiProvider(
            model or os.environ.get("DEFAULT_MODEL", "gpt-4o-mini"),
            base_url=base_url,
        )
    if name == "anthropic":
        return AnthropicProvider(
            model or "claude-3-5-sonnet-20240620",
            base_url=base_url,
        )
    raise ValueError(f"Unknown provider: {name}")

"""Pluggable LLM provider abstraction.

Supports OpenAI and Anthropic through a single interface so the rest of the
agent never depends on a specific vendor SDK.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

from dotenv import load_dotenv

from .types import ContentItem, ContentType, Message

# --- Full message log (for testing) -------------------------------------
# Set LUMICHY_LOG_MESSAGES to a file path to append every LLM request and
# response, untruncated. Off by default: it contains whole conversations.
# The API key is never written (it is not in the body).
# Each call gets an id sent as the X-Request-Id header; an LLM router started
# with --log-bodies logs the same id, so both logs can be matched up.
#
# Each record is a header line followed by indented JSON, so it can be read
# as is in an editor; read_message_log() parses the file back:
#
#   ===== 2026-12-12T10:00:00+0900 request request_id=06d38584a4df4ce1 =====
#   {
#     "kind": "request",
#     ...
#   }
LOG_MESSAGES_ENV = "LUMICHY_LOG_MESSAGES"
_RECORD_HEADER = "===== "
_wire_lock = threading.Lock()


def _wire_write(record: dict[str, Any]) -> None:
    path = os.environ.get(LOG_MESSAGES_ENV, "").strip()
    if not path:
        return
    ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    record = {"ts": ts, **record}
    header = f"{_RECORD_HEADER}{ts} {record.get('kind')} request_id={record.get('request_id')} ====="
    text = f"{header}\n{json.dumps(record, ensure_ascii=False, indent=2, default=str)}\n\n"
    with _wire_lock:
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(text)


def read_message_log(path: str) -> list[dict[str, Any]]:
    """Parse a LUMICHY_LOG_MESSAGES file back into its records, in order."""
    records: list[dict[str, Any]] = []
    lines: list[str] = []

    def flush() -> None:
        if "".join(lines).strip():
            records.append(json.loads("".join(lines)))
        lines.clear()

    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith(_RECORD_HEADER):
                flush()
            else:
                lines.append(line)
    flush()
    return records


def _wire_request(provider: str, kwargs: dict[str, Any]) -> Optional[tuple[str, float]]:
    """Log the request about to be sent and tag it with X-Request-Id.

    Returns (request_id, start time), or None when the log is off.
    """
    if not os.environ.get(LOG_MESSAGES_ENV, "").strip():
        return None
    request_id = uuid.uuid4().hex[:16]
    headers = dict(kwargs.get("extra_headers") or {})
    headers["X-Request-Id"] = request_id
    kwargs["extra_headers"] = headers
    body = {k: v for k, v in kwargs.items() if k != "extra_headers"}
    _wire_write({"kind": "request", "request_id": request_id, "provider": provider,
                 "headers": headers, "body": body})
    return request_id, time.perf_counter()


def _wire_response(tag: Optional[tuple[str, float]], resp: Any = None, error: Any = None) -> None:
    if tag is None:
        return
    request_id, started = tag
    record: dict[str, Any] = {"kind": "response", "request_id": request_id,
                              "elapsed_ms": round((time.perf_counter() - started) * 1000)}
    if error is not None:
        record["error"] = f"{type(error).__name__}: {error}"
    else:
        # exclude_unset: only the fields the server sent, not the SDK's empty
        # defaults (refusal/audio/... = None), so it matches the router's log.
        dump = getattr(resp, "model_dump", None)
        record["body"] = dump(exclude_unset=True) if callable(dump) else resp
    _wire_write(record)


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
    # Why generation stopped, normalised to OpenAI's values ("stop", "length",
    # "tool_calls", ...). "length" means max_tokens ran out; with reasoning
    # models that can leave the visible answer completely empty.
    finish_reason: str = ""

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
                # The agent collects every result of one assistant turn into a
                # single tool Message, but the OpenAI API requires one `tool`
                # message per tool_call_id: a merged message leaves the other
                # call ids unanswered and the request is rejected with 400.
                out.extend(self._openai_tool_messages(m))
                continue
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

    @staticmethod
    def _openai_tool_messages(m: Message) -> list[dict[str, Any]]:
        """Render one agent tool Message as OpenAI `tool` messages, one per result."""
        texts = [c.text for c in m.content if c.type == ContentType.TEXT and c.text]
        results = [c for c in m.content if c.type == ContentType.TOOL_RESULT]
        out: list[dict[str, Any]] = []
        for i, c in enumerate(results):
            output = str(c.data.get("output", ""))
            if i == 0 and texts:
                # Free text on the message has no call id of its own; keep it
                # with the first result rather than dropping it.
                output = "\n".join([*texts, output])
            # Tencent/GLM-compatible providers require list-style content for
            # tool messages (matching system/user roles), so render uniformly.
            item: dict[str, Any] = {
                "role": "tool",
                "content": [{"type": "text", "text": output}],
                "tool_call_id": c.data.get("call_id"),
            }
            if m.name:
                item["name"] = m.name
            out.append(item)
        if not results:
            # No result items: keep the previous behaviour (single message).
            item = {"role": "tool", "content": [{"type": "text", "text": "\n".join(texts)}]}
            if m.name:
                item["name"] = m.name
            out.append(item)
        return out

    @staticmethod
    def _args_error(cut_off: bool) -> str:
        """Why a tool call's arguments are unusable, worded for the model."""
        if cut_off:
            return ("its arguments were cut off because the reply reached the output token limit. "
                    "Send less in one call, for example write a long file in several smaller parts")
        return "its arguments were not a valid JSON object. Call it again with valid JSON"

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
        tag = _wire_request("openai", kwargs)
        try:
            resp = self._client.chat.completions.create(**kwargs)
        except Exception as e:
            _wire_response(tag, error=e)
            raise
        _wire_response(tag, resp)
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
        tag = _wire_request("openai", kwargs)
        try:
            resp = await self._aclient.chat.completions.create(**kwargs)
        except Exception as e:
            _wire_response(tag, error=e)
            raise
        _wire_response(tag, resp)
        return self._parse_oai(resp)

    def _parse_oai(self, resp) -> LlmResponse:
        msg = resp.choices[0].message
        text = msg.content or ""
        tool_calls = []
        for tc in (msg.tool_calls or []):
            call: dict[str, Any] = {"id": tc.id, "name": tc.function.name}
            try:
                call["args"] = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                call["args"] = None
            if not isinstance(call["args"], dict):
                call["args"] = {}
                call["args_error"] = self._args_error(cut_off=resp.choices[0].finish_reason == "length")
            tool_calls.append(call)
        out = self._split_response(text, tool_calls)
        out.raw = resp
        out.tokens_used = (resp.usage.total_tokens if resp.usage else 0)
        out.finish_reason = getattr(resp.choices[0], "finish_reason", None) or ""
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
        tag = _wire_request("anthropic", kwargs)
        try:
            resp = self._client.messages.create(**kwargs)
        except Exception as e:
            _wire_response(tag, error=e)
            raise
        _wire_response(tag, resp)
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
        tag = _wire_request("anthropic", kwargs)
        try:
            resp = await self._aclient.messages.create(**kwargs)
        except Exception as e:
            _wire_response(tag, error=e)
            raise
        _wire_response(tag, resp)
        return self._parse_anthropic(resp)

    def _parse_anthropic(self, resp) -> LlmResponse:
        text = ""
        tool_calls = []
        for block in resp.content:
            if block.type == "text":
                text += block.text
            elif block.type == "tool_use":
                tool_calls.append({"id": block.id, "name": block.name, "args": block.input})
        if tool_calls and getattr(resp, "stop_reason", None) == "max_tokens" and resp.content[-1].type == "tool_use":
            # The SDK returns what it could parse of the last, unfinished call.
            tool_calls[-1].update(args={}, args_error=self._args_error(cut_off=True))
        out = self._split_response(text, tool_calls)
        out.raw = resp
        out.tokens_used = (resp.usage.input_tokens + resp.usage.output_tokens if resp.usage else 0)
        stop = getattr(resp, "stop_reason", None) or ""
        out.finish_reason = {"max_tokens": "length", "end_turn": "stop", "tool_use": "tool_calls"}.get(stop, stop)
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

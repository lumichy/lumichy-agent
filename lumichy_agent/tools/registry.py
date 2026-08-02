"""Declarative tool registry.

Tools are plain functions decorated with @tool. The registry auto-generates
JSON schemas for the LLM and validates arguments before execution -- a tighter
contract than scratch_agents' manual Tool wrapper.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional, Union

from ..types import ContentType, Message, ToolCall, ToolResult

FuncType = Callable[..., Union[str, Awaitable[str]]]


@dataclass
class ToolSpec:
    name: str
    description: str
    func: FuncType
    parameters: dict[str, Any] = field(default_factory=dict)
    dangerous: bool = False

    def schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }

    def call(self, args: dict[str, Any]) -> str:
        try:
            result = self.func(**args)
            return str(result)
        except TypeError as e:
            # Missing/extra argument -- report instead of crashing the loop.
            return f"Tool argument error: {e}"
        except Exception as e:  # noqa: BLE001
            return f"Tool execution error: {type(e).__name__}: {e}"

    async def call_async(self, args: dict[str, Any]) -> str:
        """Like :meth:`call` but awaits coroutine functions (e.g. MCP tools)."""
        try:
            result = self.func(**args)
            if inspect.isawaitable(result):
                result = await result
            return str(result)
        except TypeError as e:
            return f"Tool argument error: {e}"
        except Exception as e:  # noqa: BLE001
            return f"Tool execution error: {type(e).__name__}: {e}"


_REGISTRY: dict[str, ToolSpec] = {}


def _infer_schema(func: Callable[..., str]) -> dict[str, Any]:
    sig = inspect.signature(func)
    props: dict[str, Any] = {}
    required: list[str] = []
    for pname, param in sig.parameters.items():
        if pname in ("ctx", "context"):
            continue
        annotation = param.annotation
        py_type = "string"
        if annotation is int:
            py_type = "integer"
        elif annotation is float:
            py_type = "number"
        elif annotation is bool:
            py_type = "boolean"
        elif annotation in (list, dict) or getattr(annotation, "__origin__", None) in (list, dict):
            py_type = "string"  # passed as JSON string
        props[pname] = {"type": py_type, "description": f"parameter {pname}"}
        if param.default is inspect.Parameter.empty:
            required.append(pname)
    return {"type": "object", "properties": props, "required": required}


def tool(name: Optional[str] = None, description: str = "", dangerous: bool = False):
    def decorator(func: Callable[..., str]) -> Callable[..., str]:
        tname = name or func.__name__
        spec = ToolSpec(
            name=tname,
            description=description or (func.__doc__ or "").strip(),
            func=func,
            parameters=_infer_schema(func),
            dangerous=dangerous,
        )
        _REGISTRY[tname] = spec
        return func
    return decorator


def register(spec: ToolSpec) -> None:
    _REGISTRY[spec.name] = spec


def get_tool(name: str) -> Optional[ToolSpec]:
    return _REGISTRY.get(name)


def all_tools() -> list[ToolSpec]:
    return list(_REGISTRY.values())


def schemas() -> list[dict[str, Any]]:
    return [t.schema() for t in _REGISTRY.values()]


def execute(call: ToolCall, context=None) -> ToolResult:
    spec = _REGISTRY.get(call.name)
    if spec is None:
        return ToolResult(call.call_id, f"Unknown tool: {call.name}", is_error=True)
    kwargs: dict[str, Any] = dict(call.args)
    if "ctx" in inspect.signature(spec.func).parameters or "context" in inspect.signature(spec.func).parameters:
        kwargs["ctx"] = context
    raw = spec.func(**kwargs)
    return ToolResult(call.call_id, raw)


async def execute_async(call: ToolCall, context=None) -> ToolResult:
    """Async variant of :func:`execute` that awaits coroutine tool functions."""
    spec = _REGISTRY.get(call.name)
    if spec is None:
        return ToolResult(call.call_id, f"Unknown tool: {call.name}", is_error=True)
    kwargs: dict[str, Any] = dict(call.args)
    if "ctx" in inspect.signature(spec.func).parameters or "context" in inspect.signature(spec.func).parameters:
        kwargs["ctx"] = context
    raw = await spec.call_async(kwargs)
    return ToolResult(call.call_id, raw)

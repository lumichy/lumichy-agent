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
    # When set and it returns False, the tool is not offered to the model.
    enabled: Optional[Callable[[], bool]] = None
    # For tools that are only sometimes dangerous: called with (args, ctx) and
    # returns True when this particular call needs approval.
    needs_approval: Optional[Callable[[dict[str, Any], Any], bool]] = None

    def requires_approval(self, args: dict[str, Any], ctx: Any = None) -> bool:
        return self.dangerous or (self.needs_approval is not None and self.needs_approval(args, ctx))

    def schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }

    def call(self, args: dict[str, Any]) -> str:
        try:
            result = self.func(**args)
            if inspect.isawaitable(result):
                # Coroutine tool functions (e.g. MCP tools, delegate_to_*)
                # can't run on the sync path; drive a fresh event loop so
                # synchronous ``Agent.run`` can invoke them too.
                import asyncio

                result = asyncio.run(result)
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


def _docstring_param_descriptions(doc: str) -> dict[str, str]:
    """Parse parameter descriptions from a Google- or NumPy-style docstring.

    Recognises ``Args:``/``Arguments:`` (Google) and ``Parameters:``
    (NumPy) sections and maps each ``name: description`` / ``name`` line to a
    {name: description} dict. Multi-line descriptions are joined. Returns an
    empty dict when the docstring has no such section.
    """
    if not doc:
        return {}
    lines = doc.splitlines()
    section_names = {"args:", "arguments:", "parameters:"}
    in_section = False
    param_descs: dict[str, str] = {}
    current_name: Optional[str] = None
    current_desc: list[str] = []
    for raw in lines:
        stripped = raw.strip()
        low = stripped.lower()
        if low in section_names:
            in_section = True
            continue
        if not in_section:
            # End a section on a new non-indented heading (e.g. Returns:, Raises:).
            if stripped and not stripped[0].isspace() and ":" in stripped and len(stripped) < 40:
                if current_name:
                    param_descs[current_name] = " ".join(current_desc).strip()
                    current_name, current_desc = None, []
                in_section = False
            continue
        if not stripped:
            continue
        # A parameter line is an indented "name: description" (Google) or a
        # bare indented "name" (NumPy). A continuation line (a sentence with no
        # leading parameter name) is appended to the current parameter's
        # description instead of starting a new one.
        indent = len(raw) - len(raw.lstrip())
        param_name = ""
        if indent > 0:
            head, sep, _ = stripped.partition(":")
            if sep and " " not in head.strip():
                # Google style: "name: description" (no space inside the name).
                param_name = head.strip().split("(")[0].strip()
            elif not sep and not any(ch in stripped for ch in (" ", "e.g.", "(")):
                # NumPy style: bare "name" on its own indented line.
                param_name = stripped.strip()
        is_param_line = bool(param_name) and not low.startswith(
            ("returns:", "raises:", "yields:", "examples:")
        )
        if is_param_line:
            # Flush the previous parameter's accumulated description.
            if current_name:
                param_descs[current_name] = " ".join(current_desc).strip()
            _, _, desc_part = stripped.partition(":")
            current_name = param_name
            current_desc = [desc_part.strip()] if desc_part.strip() else []
        elif current_name and indent > 0:
            # Continuation line of the current parameter's description.
            current_desc.append(stripped)
    if current_name:
        param_descs[current_name] = " ".join(current_desc).strip()
    return {k: v for k, v in param_descs.items() if v}


def _infer_schema(func: Callable[..., str]) -> dict[str, Any]:
    sig = inspect.signature(func)
    docs = _docstring_param_descriptions(func.__doc__ or "")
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
        description = docs.get(pname) or f"parameter {pname}"
        props[pname] = {"type": py_type, "description": description}
        if param.default is inspect.Parameter.empty:
            required.append(pname)
    return {"type": "object", "properties": props, "required": required}


def tool(
    name: Optional[str] = None,
    description: str = "",
    dangerous: bool = False,
    enabled: Optional[Callable[[], bool]] = None,
    needs_approval: Optional[Callable[[dict[str, Any], Any], bool]] = None,
):
    def decorator(func: Callable[..., str]) -> Callable[..., str]:
        tname = name or func.__name__
        spec = ToolSpec(
            name=tname,
            description=description or (func.__doc__ or "").strip(),
            func=func,
            parameters=_infer_schema(func),
            dangerous=dangerous,
            enabled=enabled,
            needs_approval=needs_approval,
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
    return [t.schema() for t in _REGISTRY.values() if t.enabled is None or t.enabled()]


# Longest tool output kept in the conversation. The request sent to the model is
# shortened much further (see ContextOptimizer); this keeps one runaway result
# from filling memory and the session file.
MAX_OUTPUT_CHARS = 100_000


def _limit_output(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    head, tail = MAX_OUTPUT_CHARS * 2 // 3, MAX_OUTPUT_CHARS // 3
    return f"{text[:head]}\n... [{len(text) - head - tail} characters omitted] ...\n{text[-tail:]}"


def execute(call: ToolCall, context=None) -> ToolResult:
    spec = _REGISTRY.get(call.name)
    if spec is None:
        return ToolResult(call.call_id, f"Unknown tool: {call.name}", is_error=True)
    kwargs: dict[str, Any] = dict(call.args)
    if "ctx" in inspect.signature(spec.func).parameters or "context" in inspect.signature(spec.func).parameters:
        kwargs["ctx"] = context
    # spec.call() catches missing/extra-argument TypeErrors and execution
    # exceptions, returning an error string instead of crashing the loop when
    # the LLM emits a malformed or incomplete tool call (e.g. write_file({})).
    raw = spec.call(kwargs)
    return ToolResult(call.call_id, _limit_output(raw))


async def execute_async(call: ToolCall, context=None) -> ToolResult:
    """Async variant of :func:`execute` that awaits coroutine tool functions."""
    spec = _REGISTRY.get(call.name)
    if spec is None:
        return ToolResult(call.call_id, f"Unknown tool: {call.name}", is_error=True)
    kwargs: dict[str, Any] = dict(call.args)
    if "ctx" in inspect.signature(spec.func).parameters or "context" in inspect.signature(spec.func).parameters:
        kwargs["ctx"] = context
    raw = await spec.call_async(kwargs)
    return ToolResult(call.call_id, _limit_output(raw))

"""MCP (Model Context Protocol) integration.

This lets an :class:`Agent` call tools exposed by an external MCP server
(typically over stdio). The MCP Python SDK is async-only, so MCP tools are
invoked through the agent's async path (``Agent.arun``).

Minimal usage::

    from lumichy_agent.mcp import connect_mcp

    async with connect_mcp(
        command="uv", args=["run", "my_mcp_server", "stdio"]
    ) as server:
        server.register_tools()          # adds each MCP tool to the global registry
        agent = Agent(provider, verbose=True)
        result = await agent.arun("...")  # may call MCP tools
"""

from __future__ import annotations

import json
from typing import Any, Optional

from .tools.registry import register, schemas  # noqa: F401  (re-exported for convenience)
from .tools.registry import ToolSpec

try:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    _HAS_MCP = True
except ImportError:  # pragma: no cover - optional dependency
    _HAS_MCP = False


def _require_mcp() -> None:
    if not _HAS_MCP:
        raise RuntimeError(
            "The 'mcp' package is required for MCP support. "
            "Install it with: pip install 'lumichy-agent[mcp]'"
        )


def _json_type(js_type: str) -> str:
    """Map a JSON Schema type name to a simple OpenAI-style type string."""
    return js_type if js_type in ("string", "integer", "number", "boolean", "object", "array") else "string"


def _parse_mcp_result(result: Any) -> str:
    """Extract a string from an MCP ``CallToolResult``."""
    # mcp CallToolResult: result.content is a list of content blocks.
    parts: list[str] = []
    for block in getattr(result, "content", []) or []:
        text = getattr(block, "text", None)
        if text is not None:
            parts.append(text)
        else:
            parts.append(str(block))
    if parts:
        return "\n".join(parts)
    structured = getattr(result, "structured_content", None)
    if structured is not None:
        return json.dumps(structured, ensure_ascii=False)
    return str(result)


class MCPServer:
    """A thin async wrapper around an MCP stdio server.

    Use it as an async context manager. On enter it connects, initializes the
    session, and caches the tool list. Call :meth:`register_tools` to publish
    every MCP tool into the global tool registry so the agent can use them.
    """

    def __init__(
        self,
        command: str,
        args: Optional[list[str]] = None,
        env: Optional[dict[str, str]] = None,
        auto_approve: Optional[list[str]] = None,
    ):
        _require_mcp()
        # Tools that run without asking the user ("*" = all of this server's).
        # Every other tool needs approval: it can do anything the server can.
        self._auto_approve = set(auto_approve or [])
        self._params = StdioServerParameters(command=command, args=args or [], env=env)
        self._session: Optional["ClientSession"] = None
        self._stack: Any = None
        self._tool_specs: list[ToolSpec] = []

    async def __aenter__(self) -> "MCPServer":
        from contextlib import AsyncExitStack

        self._stack = AsyncExitStack()
        read, write = await self._stack.enter_async_context(stdio_client(self._params))
        self._session = await self._stack.enter_async_context(ClientSession(read, write))
        await self._session.initialize()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._stack is not None:
            await self._stack.aclose()
        self._session = None
        self._stack = None

    @property
    def session(self) -> "ClientSession":
        if self._session is None:
            raise RuntimeError("MCPServer is not connected. Use 'async with connect_mcp(...) as server:'.")
        return self._session

    async def list_tools(self) -> list[dict[str, Any]]:
        """Return the raw MCP tool definitions from the server."""
        resp = await self.session.list_tools()
        return [t.model_dump() for t in resp.tools]

    def _make_spec(self, tool: Any) -> ToolSpec:
        """Build a :class:`ToolSpec` whose ``func`` is an async MCP call."""
        name = tool.name
        description = tool.description or f"MCP tool '{name}'"

        # MCP tools already expose a JSON Schema in tool.input_schema
        # (this mcp version uses snake_case); fall back to inputSchema /
        # model_dump for compatibility with other versions.
        schema = (
            getattr(tool, "input_schema", None)
            or getattr(tool, "inputSchema", None)
            or {}
        )
        if not isinstance(schema, dict) and hasattr(tool, "model_dump"):
            schema = tool.model_dump().get("inputSchema") or {}
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        parameters = {
            "type": "object",
            "properties": {
                pname: {"type": _json_type(p.get("type", "string")), "description": p.get("description", f"parameter {pname}")}
                for pname, p in properties.items()
            },
            "required": list(required),
        }

        async def mcp_func(**kwargs: Any) -> str:
            result = await self.session.call_tool(name, arguments=kwargs)
            return _parse_mcp_result(result)

        mcp_func.__name__ = name
        return ToolSpec(name=name, description=description, func=mcp_func, parameters=parameters,
                        dangerous=not self._auto_approve & {name, "*"})

    def register_tools(self) -> list[str]:
        """Register all MCP tools into the global registry. Returns tool names."""
        if not self._tool_specs:
            # Sync fetch via the already-initialized session requires async;
            # callers should use ``await register_tools_async`` instead.
            raise RuntimeError("Call 'await server.register_tools_async()' to populate tools first.")
        names: list[str] = []
        for spec in self._tool_specs:
            register(spec)
            names.append(spec.name)
        return names

    async def register_tools_async(self) -> list[str]:
        """List tools from the server and register them. Returns tool names."""
        resp = await self.session.list_tools()
        self._tool_specs = [self._make_spec(t) for t in resp.tools]
        return self.register_tools()

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        result = await self.session.call_tool(name, arguments=arguments)
        return _parse_mcp_result(result)


def connect_mcp(command: str, args: Optional[list[str]] = None, env: Optional[dict[str, str]] = None) -> MCPServer:
    """Create an :class:`MCPServer` for use as an async context manager."""
    return MCPServer(command=command, args=args, env=env)


def _expand_env(value: Any) -> Any:
    """Expand ``$VAR`` / ``${VAR}`` references from the host environment."""
    import os
    import re

    if not isinstance(value, str):
        return value

    def _sub(m: "re.Match[str]") -> str:
        return os.environ.get(m.group(1), "")

    return re.sub(r"\$(\w+)|\$\{(\w+)\}", lambda m: os.environ.get(m.group(1) or m.group(2), ""), value)


def load_mcp_config(path: str = "mcp.json") -> dict[str, dict[str, Any]]:
    """Read an ``mcp.json`` MCP client configuration file.

    The expected format mirrors the standard MCP client config::

        {
          "mcpServers": {
            "weather": {"command": "python", "args": ["server.py"]},
            "github":  {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-github"],
                        "env": {"GITHUB_PERSONAL_ACCESS_TOKEN": "$GITHUB_PERSONAL_ACCESS_TOKEN"}},
            "files":   {"command": "uv", "args": ["run", "mcp-files"], "env": {"X": "1"}}
          }
        }

    Environment variables referenced as ``$VAR`` / ``${VAR}`` in ``command``,
    ``args`` and ``env`` values are expanded from the host environment, so you
    can keep secrets (tokens) out of the config file.

    MCP tools ask the user for approval before each call. To let harmless ones
    run without asking, list them per server: ``"autoApprove": ["get_weather"]``
    (``["*"]`` for all tools of that server).

    Returns the ``mcpServers`` mapping (server name -> launch options).
    """
    import os

    if not os.path.exists(path):
        raise FileNotFoundError(f"MCP config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    servers = data.get("mcpServers")
    if not isinstance(servers, dict):
        raise ValueError(f"'{path}' must contain an 'mcpServers' object.")

    # Expand environment-variable references so $VAR in args/env resolves.
    for opts in servers.values():
        opts["command"] = _expand_env(opts.get("command"))
        opts["args"] = [_expand_env(a) for a in opts.get("args", [])]
        env = opts.get("env")
        if isinstance(env, dict):
            opts["env"] = {k: _expand_env(v) for k, v in env.items()}
    return servers


class MCPConnectionManager:
    """Async context manager that connects to every server in an ``mcp.json``.

    On enter it launches and initializes all configured MCP servers; on exit it
    closes them. Use :meth:`register_all` to publish every server's tools into
    the global registry.
    """

    def __init__(self, path: str = "mcp.json"):
        self._path = path
        self._config = load_mcp_config(path)
        self._servers: list[MCPServer] = []
        for opts in self._config.values():
            self._servers.append(
                MCPServer(
                    command=opts["command"],
                    args=opts.get("args"),
                    env=opts.get("env"),
                    auto_approve=opts.get("autoApprove"),
                )
            )

    async def __aenter__(self) -> "MCPConnectionManager":
        for server in self._servers:
            await server.__aenter__()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        for server in self._servers:
            try:
                await server.__aexit__(exc_type, exc, tb)
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass

    async def register_all(self) -> list[str]:
        """Register tools from every connected server. Returns all tool names."""
        names: list[str] = []
        for server in self._servers:
            names.extend(await server.register_tools_async())
        return names


def connect_mcp_servers(path: str = "mcp.json") -> MCPConnectionManager:
    """Connect to all MCP servers defined in ``path`` (default ``mcp.json``).

    Usage::

        async with connect_mcp_servers("mcp.json") as mgr:
            await mgr.register_all()
            agent = Agent(provider, verbose=True)
            result = await agent.arun("...")
    """
    return MCPConnectionManager(path)

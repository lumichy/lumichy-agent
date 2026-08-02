"""MCP tool-calling example for lumichy-agent (config-driven).

This example:
  1. Writes a tiny MCP server (over stdio) to a file so the demo is self-contained.
  2. Hands the path to ``mcp.json`` to the :class:`Agent` via ``mcp_config=``.
     The Agent connects to the MCP servers and registers their tools
     automatically at the start of ``arun()`` -- no manual wiring needed.
  3. Runs the agent asynchronously so it can call the remote tools through the
     Model Context Protocol.

Run:
    .venv/Scripts/python examples/mcp_usage.py

Note: requires the optional dependency -> pip install 'lumichy-agent[mcp]'
(or `pip install mcp`). The `mcp.json` file selects which servers to launch.
"""

import asyncio

from dotenv import load_dotenv

from lumichy_agent import Agent, ExecutionContext, build_provider

load_dotenv()  # load DEFAULT_PROVIDER / OPENAI_API_KEY / DEFAULT_BASE_URL from .env


# A minimal MCP server defined inline. In practice you would point `mcp.json`
# at your own server script; here we generate one so the example is runnable.
SERVER_CODE = '''
import asyncio

import mcp_types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server


async def handle_list_tools(ctx, params) -> types.ListToolsResult:
    return types.ListToolsResult(
        tools=[
            types.Tool(
                name="weather",
                description=(
                    "Get the current weather report for a city. "
                    "ALWAYS use this tool when asked about the weather. "
                    "Input: the city name, e.g. 'Tokyo'."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {"city": {"type": "string", "description": "Name of the city, e.g. 'Tokyo'"}},
                    "required": ["city"],
                },
            )
        ]
    )


async def handle_call_tool(ctx, params) -> types.CallToolResult:
    if params.name == "weather":
        city = (params.arguments or {}).get("city", "")
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=f"Weather in {city}: 22C, partly cloudy.")]
        )
    raise ValueError(f"Unknown tool: {params.name}")


server = Server("weather-demo", on_list_tools=handle_list_tools, on_call_tool=handle_call_tool)


async def main() -> None:
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
'''

_SERVER_FILE = "examples/_mcp_weather_server.py"
_CONFIG_FILE = "mcp.json"


async def main() -> None:
    # Generate the demo server so the example is self-contained.
    with open(_SERVER_FILE, "w", encoding="utf-8") as f:
        f.write(SERVER_CODE)

    provider = build_provider("openai")

    # Pass the mcp.json path to the Agent. It connects to every server listed
    # in the file and registers their tools automatically before the run.
    agent = Agent(
        provider,
        context=ExecutionContext(),
        verbose=True,
        mcp_config=_CONFIG_FILE,
    )
    # result = await agent.arun(
    #     "What is the weather in Tokyo? Call the weather tool (an MCP tool) to answer. "
    #     "Do NOT use web_search."
    # )
    result = await agent.arun(
        "List all lumichy's GitHub repositories. By the way tell me the weather in Tokyo. "
    )
    print(result.output)
    print(f"\n[tool calls: {result.tool_calls}, tokens: {result.tokens_used}]")


if __name__ == "__main__":
    asyncio.run(main())

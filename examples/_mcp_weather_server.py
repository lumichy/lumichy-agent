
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

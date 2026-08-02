"""Tests for runtime primitives that don't require a live LLM.

We use a fake provider to exercise the Agent state machine end-to-end.
"""

from lumichy_agent.agent import Agent, State
from lumichy_agent.context import ExecutionContext
from lumichy_agent.llm import LlmProvider, LlmRequest, LlmResponse
from lumichy_agent.types import ContentItem, Message, ToolCall
from lumichy_agent.tools.registry import execute, execute_async, register, ToolSpec


class FakeProvider(LlmProvider):
    """Returns a final answer on the first call, no tools."""

    def __init__(self):
        super().__init__("fake")

    def complete(self, request: LlmRequest) -> LlmResponse:
        return LlmResponse(content=[ContentItem.text_item("Hello from fake.")])

    async def acomplete(self, request: LlmRequest) -> LlmResponse:
        return LlmResponse(content=[ContentItem.text_item("Hello from async fake.")])


def test_agent_runs_without_tools():
    agent = Agent(FakeProvider(), context=ExecutionContext())
    result = agent.run("hi")
    assert result.output == "Hello from fake."
    assert result.tool_calls == 0


async def test_agent_aruns_without_tools():
    agent = Agent(FakeProvider(), context=ExecutionContext())
    result = await agent.arun("hi")
    assert result.output == "Hello from async fake."
    assert result.tool_calls == 0


def test_state_enum():
    assert State.THINK.value == "think"
    assert State.FINAL.value == "final"


def test_custom_tool_registration():
    def greet(name: str) -> str:
        return f"hi {name}"

    spec = ToolSpec(name="greet", description="greet", func=greet,
                    parameters={"type": "object", "properties": {"name": {"type": "string"}},
                                "required": ["name"]})
    register(spec)
    from lumichy_agent.tools.registry import execute
    from lumichy_agent.types import ToolCall
    res = execute(ToolCall("g1", "greet", {"name": "lumichy"}), None)
    assert res.output == "hi lumichy"


def test_execute_async_with_coroutine_tool():
    """execute_async must await coroutine tool functions (e.g. MCP tools)."""
    async def a_greet(name: str) -> str:
        return f"hi {name}"

    spec = ToolSpec(name="a_greet", description="async greet", func=a_greet,
                    parameters={"type": "object", "properties": {"name": {"type": "string"}},
                                "required": ["name"]})
    register(spec)
    import asyncio
    res = asyncio.run(execute_async(ToolCall("g2", "a_greet", {"name": "mcp"}), None))
    assert res.output == "hi mcp"


def test_session_resume_sync(tmp_path):
    """A session_id lets a second Agent resume the prior transcript."""
    store = str(tmp_path / ".sessions")

    # First run: a session is created and persisted.
    a1 = Agent(FakeProvider(), context=ExecutionContext(), session_id="s1", session_store_dir=store)
    r1 = a1.run("first turn")
    assert a1.session_id == "s1"
    assert (tmp_path / ".sessions" / "s1.json").exists()

    # The persisted transcript must contain the first user message.
    assert any(m.role == "user" and "first turn" in m.text() for m in r1.messages)

    # Second run with the same id: prior history is replayed.
    a2 = Agent(FakeProvider(), context=ExecutionContext(), session_id="s1", session_store_dir=store)
    r2 = a2.run("second turn")
    # Both turns' user messages should appear in the resumed transcript.
    user_texts = [m.text() for m in r2.messages if m.role == "user"]
    assert "first turn" in user_texts
    assert "second turn" in user_texts


async def test_session_resume_async(tmp_path):
    """Async runs also persist and resume by session_id."""
    store = str(tmp_path / ".sessions")
    a1 = Agent(FakeProvider(), context=ExecutionContext(), session_id="as1", session_store_dir=store)
    await a1.arun("turn one")
    assert (tmp_path / ".sessions" / "as1.json").exists()

    a2 = Agent(FakeProvider(), context=ExecutionContext(), session_id="as1", session_store_dir=store)
    r2 = await a2.arun("turn two")
    user_texts = [m.text() for m in r2.messages if m.role == "user"]
    assert "turn one" in user_texts
    assert "turn two" in user_texts


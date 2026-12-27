"""Tests for the lumichy-agent tool registry and built-in tools.

These run without any LLM credentials.
"""

from lumichy_agent.tools.registry import execute, get_tool, schemas
from lumichy_agent.types import ToolCall
from lumichy_agent.rag import VectorStore
from lumichy_agent.memory import LongTermMemory, make_memory_tools


def test_calculator_evaluates():
    res = execute(ToolCall("c1", "calculator", {"expression": "2**10 + 7"}), None)
    assert res.output == "1031"
    assert not res.is_error


def test_registry_exposes_builtins():
    names = {s["name"] for s in schemas()}
    for expected in {"calculator", "read_file", "web_search"}:
        assert expected in names
    # Memory tools are not built in: an Agent with long-term memory registers them.
    assert {t.name for t in make_memory_tools(None)} == {"remember", "recall", "forget"}


def test_file_roundtrip(tmp_path):
    ctx = type("C", (), {"cwd": str(tmp_path)})()
    write = execute(ToolCall("w1", "write_file", {"path": "a.txt", "content": "hi"}), ctx)
    assert "Wrote" in write.output
    read = execute(ToolCall("r1", "read_file", {"path": "a.txt"}), ctx)
    assert read.output == "hi"


def test_rag_retrieval():
    store = VectorStore()
    store.add("lumichy-agent uses an event-driven runtime with a state machine.")
    hits = store.search("state machine runtime")
    assert hits and "event-driven" in hits[0].text


def test_long_term_memory(tmp_path):
    lt = LongTermMemory(path=str(tmp_path / "m.json"))
    lt.add("fact", "agents use tools", ["agent"])
    found = lt.search("agents")
    assert found and found[0][1] == "agents use tools"
    by_tag = lt.by_tag("agent")
    assert by_tag and by_tag[0][0] == "fact"


def test_unknown_tool_errors():
    res = execute(ToolCall("x1", "does_not_exist", {}), None)
    assert res.is_error

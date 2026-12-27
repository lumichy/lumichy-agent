"""Approval rules: what an agent may do without asking the user."""

import os
from types import SimpleNamespace

import pytest

from lumichy_agent.agent import Agent
from lumichy_agent.context import ExecutionContext
from lumichy_agent.llm import LlmProvider, LlmResponse
from lumichy_agent.tools.registry import get_tool
from lumichy_agent.types import ContentItem, ContentType, ToolCall


class Scripted(LlmProvider):
    """Makes the given tool calls in its first reply, then answers."""

    def __init__(self, *calls):
        super().__init__("fake")
        self.calls = [{"id": f"c{i}", **c} for i, c in enumerate(calls)]
        self.requests = []

    def complete(self, request):
        self.requests.append(request)
        calls, self.calls = self.calls, []
        return LlmResponse(content=[] if calls else [ContentItem.text_item("done")], tool_calls=calls)

    async def acomplete(self, request):
        return self.complete(request)


def _outputs(agent):
    return [c.data["output"] for m in agent.ctx.messages for c in m.content if c.type == ContentType.TOOL_RESULT]


@pytest.fixture
def work(tmp_path):
    """A working directory with a sibling folder outside of it."""
    (tmp_path / "work" / "src").mkdir(parents=True)
    (tmp_path / "work2").mkdir()
    (tmp_path / "work" / "src" / "a.txt").write_text("inside")
    (tmp_path / "work" / ".env").write_text("KEY=secret-1")
    (tmp_path / "work" / ".env.example").write_text("KEY=")
    (tmp_path / "work2" / "b.txt").write_text("outside")
    return tmp_path / "work"


@pytest.mark.parametrize("path, asks", [
    ("src/a.txt", False),
    ("src/../src/a.txt", False),
    (".env.example", False),
    ("../work2/b.txt", True),  # shares the prefix ".../work" with the working directory
    ("src/../../work2/b.txt", True),
    (".env", True),
    ("src/../.ENV", True),
    (".env.local", True),
    ("certs/server.key", True),
])
def test_paths_that_need_approval(work, path, asks):
    ctx = ExecutionContext(cwd=str(work))
    assert get_tool("read_file").requires_approval({"path": path}, ctx) is asks
    assert get_tool("read_file").requires_approval({"path": str(work / path)}, ctx) is asks


@pytest.mark.skipif(os.name != "nt", reason="Windows file name aliases")
@pytest.mark.parametrize("path", [".env::$DATA", ".env.", ".env ", "Z:/other-drive.txt"])
def test_windows_aliases_need_approval(work, path):
    assert get_tool("read_file").requires_approval({"path": path}, ExecutionContext(cwd=str(work)))


@pytest.mark.parametrize("answer, output", [("n", "denied"), ("y", "KEY=secret-1")])
def test_secret_file_is_read_only_after_the_user_agrees(work, monkeypatch, answer, output):
    prompts = []
    monkeypatch.setattr("builtins.input", lambda p="": prompts.append(p) or answer)
    agent = Agent(Scripted({"name": "read_file", "args": {"path": ".env"}},
                           {"name": "read_file", "args": {"path": "src/a.txt"}}),
                  context=ExecutionContext(cwd=str(work)))
    agent.run("x")
    assert len(prompts) == 1  # only the .env
    outputs = _outputs(agent)
    assert any(output in o for o in outputs) and "inside" in outputs
    assert any("secret-1" in o for o in outputs) is (answer == "y")


def test_unknown_tool_is_reported_without_asking(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda p="": pytest.fail("asked for approval"))
    agent = Agent(Scripted({"name": "no_such_tool", "args": {}}))
    agent.run("x")
    assert _outputs(agent) == ["Unknown tool: no_such_tool"]


def test_mcp_tools_need_approval_unless_listed():
    from lumichy_agent.mcp import MCPServer

    def spec(name, auto):
        server = MCPServer.__new__(MCPServer)
        server._auto_approve = set(auto)
        return server._make_spec(SimpleNamespace(name=name, description="", input_schema={}))

    assert spec("delete_repo", []).requires_approval({})
    assert spec("delete_repo", ["get_weather"]).requires_approval({})
    assert not spec("get_weather", ["get_weather"]).requires_approval({})
    assert not spec("anything", ["*"]).requires_approval({})


def test_mcp_config_passes_auto_approve(tmp_path):
    pytest.importorskip("mcp")
    from lumichy_agent.mcp import MCPConnectionManager

    config = tmp_path / "mcp.json"
    config.write_text('{"mcpServers": {"a": {"command": "x", "autoApprove": ["t"]}, "b": {"command": "y"}}}')
    assert [s._auto_approve for s in MCPConnectionManager(str(config))._servers] == [{"t"}, set()]


def test_approval_prompt_shows_everything(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda p="": "n")
    code = "\n".join(f"print({i})" for i in range(200)) + "\nimport shutil  # last line"
    agent = Agent(Scripted({"name": "write_file", "args": {"path": "日本語　名.py", "content": code}},
                           {"name": "write_file", "args": {"path": "x\x1b[2K\u202e.txt", "content": "a"}}))
    agent.run("x")
    out = capsys.readouterr().out
    assert "   | print(0)\n" in out and "   | import shutil  # last line\n" in out
    assert "path: 日本語　名.py" in out
    # Escape codes that could hide text are shown, not executed.
    assert "\x1b" not in out and "\u202e" not in out and "x\\x1b[2K\\u202e.txt" in out


@pytest.mark.parametrize("arguments, reason, hint", [
    ('{"path": "a.txt", "content": "long te', "length", "output token limit"),
    ('{"path": oops}', "tool_calls", "valid JSON"),
    ('["a.txt"]', "tool_calls", "valid JSON"),
])
def test_unusable_tool_arguments_are_not_executed(monkeypatch, arguments, reason, hint):
    from lumichy_agent.llm import OpenAiProvider

    monkeypatch.setattr("builtins.input", lambda p="": pytest.fail("asked for approval"))
    function = SimpleNamespace(name="write_file", arguments=arguments)
    message = SimpleNamespace(content="", tool_calls=[SimpleNamespace(id="c", function=function)])
    response = SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=reason)], usage=None)
    parsed = OpenAiProvider(api_key="x")._parse_oai(response).tool_calls
    agent = Agent(Scripted(*parsed))
    agent.run("x")
    (output,) = _outputs(agent)
    assert "NOT executed" in output and hint in output


def test_anthropic_tool_call_cut_off_by_max_tokens():
    from lumichy_agent.llm import AnthropicProvider

    def parse(stop_reason):
        blocks = [SimpleNamespace(type="tool_use", id=i, name="write_file", input={"path": "a"}) for i in "ab"]
        return AnthropicProvider(api_key="x")._parse_anthropic(
            SimpleNamespace(content=blocks, usage=None, stop_reason=stop_reason)).tool_calls

    assert ["args_error" in c for c in parse("max_tokens")] == [False, True]
    assert ["args_error" in c for c in parse("tool_use")] == [False, False]


def test_args_error_survives_a_saved_message():
    from lumichy_agent.types import Message

    message = Message("assistant", [ToolCall("c", "t", {}, args_error="bad").to_content()])
    assert Message.from_dict(message.to_dict()).content[0].data["args_error"] == "bad"

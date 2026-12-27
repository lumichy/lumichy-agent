"""File search, session size, offline text search, calculator, eval, skills."""

import os

import pytest

from lumichy_agent.agent import Agent
from lumichy_agent.context import ExecutionContext
from lumichy_agent.eval import EvalCase, evaluate
from lumichy_agent.llm import LlmProvider, LlmResponse
from lumichy_agent.memory import LongTermMemory, SessionMemory
from lumichy_agent.rag import VectorStore, chunk_text
from lumichy_agent.tools import builtins, registry
from lumichy_agent.tools.builtins import calculator, search_files
from lumichy_agent.types import ContentItem, Message, ToolCall


@pytest.fixture
def ctx(tmp_path):
    return ExecutionContext(cwd=str(tmp_path))


def _write(root, path, content):
    full = root / path
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))


def test_search_skips_generated_binary_and_secret_files(tmp_path, ctx):
    _write(tmp_path, "src/a.py", "x = 1\nneedle = 2\n")
    _write(tmp_path, "src/ps.log", "needle utf16".encode("utf-16"))
    _write(tmp_path, "node_modules/lib/index.js", "needle")
    _write(tmp_path, "src/.git/config", "needle")
    _write(tmp_path, "data.bin", b"\0\1needle")
    _write(tmp_path, ".env", "needle=secret")
    out = search_files("needle", ctx=ctx)
    assert out.splitlines() == [
        f"src{os.sep}a.py:2: needle = 2",
        f"src{os.sep}ps.log:1: needle utf16",
        "[not searched, may hold secrets: .env]",
    ]
    assert "index.js:1" in search_files("needle", "node_modules", ctx=ctx)  # named explicitly
    assert search_files("needle", "src/a.py", ctx=ctx).endswith("needle = 2")


def test_search_output_is_bounded(tmp_path, ctx):
    for i in range(5):
        _write(tmp_path, f"d{i}/f.txt", ("hit " + "x" * 10_000 + "\n") * 40)
    lines = search_files("hit", ctx=ctx).splitlines()
    assert len(lines) == 51 and "stopped at 50 matches" in lines[-1]
    assert max(map(len, lines)) < 400


def test_search_stops_after_the_time_limit(tmp_path, ctx, monkeypatch):
    _write(tmp_path, "a.txt", "hit")
    monkeypatch.setattr(builtins, "_SEARCH_MAX_SECONDS", -1.0)
    assert "results are incomplete" in search_files("hit", ctx=ctx)


def test_search_reports_bad_input(ctx):
    assert "invalid regular expression" in search_files("(", ctx=ctx)
    assert "no such file or directory" in search_files("x", "nope", ctx=ctx)


def test_huge_tool_output_is_cut_before_it_is_stored():
    registry.register(registry.ToolSpec("huge", "", lambda: "a" + "x" * 5_000_000 + "z"))
    try:
        out = registry.execute(ToolCall("c", "huge", {})).output
    finally:
        del registry._REGISTRY["huge"]
    assert len(out) < 101_000 and out[0] == "a" and out[-1] == "z" and "characters omitted" in out


def test_session_size_counts_tool_output(tmp_path):
    session = SessionMemory(session_id="s", store_dir=str(tmp_path))
    for i in range(60):
        session.add(Message("user", [ContentItem.text_item(f"question {i}")]))
        session.add(Message("assistant", [ContentItem.tool_call("t", {}, f"c{i}")]))
        session.add(Message("tool", [ContentItem.tool_result(f"c{i}", "x" * 100_000)]))
    session.save()
    assert os.path.getsize(tmp_path / "s.json") < 300_000
    assert any(m.text() == "question 59" for m in session.messages())


def test_old_oversized_session_shrinks_when_resumed(tmp_path):
    big = SessionMemory(session_id="s", store_dir=str(tmp_path))
    big.buffer.append(Message("user", [ContentItem.text_item("hi")]))
    big.buffer.append(Message("assistant", [ContentItem.tool_call("t", {}, "c")]))
    big.buffer.append(Message("tool", [ContentItem.tool_result("c", "x" * 3_000_000)]))
    big.save()
    resumed = SessionMemory.load_or_create("s", str(tmp_path))
    assert [m.role for m in resumed.messages()] == ["user", "assistant", "tool"]
    resumed.save()
    assert os.path.getsize(tmp_path / "s.json") < 50_000


def test_memory_recall_in_japanese(tmp_path):
    memory = LongTermMemory(path=str(tmp_path / "m.json"))
    memory.add("k1", "好きな果物はマンゴー")
    memory.add("k2", "会社は東京にあります")
    memory.add("k3", "uses Python daily")
    memory.add("k4", "猫を飼っている")

    def keys(query):
        return [k for k, _, _ in memory.recall(query)]

    assert keys("果物は何が好きですか？") == ["k1"]
    assert keys("マンゴー AI") == ["k1"]
    assert keys("ﾏﾝｺﾞｰ") == ["k1"]  # half-width katakana
    assert keys("猫") == ["k4"]
    assert keys("Ｐｙｔｈｏｎ") == ["k3"]
    assert keys("天気を教えてください") == []
    assert keys("？！") == []
    assert len(keys("")) == 4  # an empty query still lists everything


def test_offline_rag_with_kana():
    store = VectorStore()
    store.add("りんごはあかいくだものです", source="apple")
    store.add("バナナはきいろい", source="banana")
    assert store.search("バナナ", top_k=1)[0].source == "banana"
    assert store.search("りんご", top_k=1)[0].source == "apple"
    assert len(chunk_text("カタカナ" * 300)) > 1


@pytest.mark.parametrize("expression, result", [
    ("2**10 + sqrt(144)", "1036.0"), ("2^10", "1024"), ("-3 + 7 // 2", "0"), ("round(2 * pi, 2)", "6.28"),
    ("sum = 1", "Error: not a valid arithmetic expression"), ("1/0", "Error: division by zero"),
    ("9**9**9", "Error: the result is too large"), ("(2**9999)**9999", "Error: the result is too large"),
])
def test_calculator(expression, result):
    assert calculator(expression) == result


@pytest.mark.parametrize("expression", ["__import__('os')", "(1).__class__", "'a' * 9", "open('x')", "[1][0]", "True"])
def test_calculator_rejects_anything_but_arithmetic(expression):
    assert calculator(expression).startswith("Error: only numbers")


class Fixed(LlmProvider):
    def __init__(self, *replies):
        super().__init__("fake")
        self.replies = list(replies)
        self.requests = []

    def complete(self, request):
        self.requests.append(request)
        reply = self.replies.pop(0) if self.replies else "done"
        if isinstance(reply, dict):
            return LlmResponse(content=[], tool_calls=[reply])
        return LlmResponse(content=[ContentItem.text_item(reply)])

    async def acomplete(self, request):
        return self.complete(request)


@pytest.mark.parametrize("reply", [
    '{"score": 0.8, "rationale": "ok"}', '```json\n{"score": 0.8, "rationale": "ok"}\n```',
    'Here is my rating: {"score": 0.8, "rationale": "ok"}',
])
def test_eval_reads_the_score(reply):
    provider = Fixed(reply)
    result = evaluate(provider, EvalCase("q", criterion="brevity"), "a")
    assert (result.score, result.rationale) == (0.8, "ok")
    assert "on: brevity" in provider.requests[0].messages[0].text()


@pytest.mark.parametrize("use_async", [False, True])
async def test_skills_are_selected_once_per_message(tmp_path, use_async):
    _write(tmp_path, "skills/tea.md", "---\ndescription: Make tea.\ntriggers: [tea]\n---\nBoil water.")
    calc = [{"id": f"c{i}", "name": "calculator", "args": {"expression": "1"}} for i in range(3)]
    pick = '{"skills": ["tea"]}'
    provider = Fixed(pick, *calc, "answer 1", '{"skills": []}', "answer 2")
    agent = Agent(provider, skills_dir=str(tmp_path / "skills"))
    for text in ("first", "second"):
        result = await agent.arun(text) if use_async else agent.run(text)
    assert result.output == "answer 2"
    systems = [r.messages[0].text() for r in provider.requests]
    assert ["skill router" in s for s in systems] == [True, False, False, False, False, True, False]
    assert all("Boil water." in s for s in systems[1:5]) and "Boil water." not in systems[6]

"""Tests for runtime primitives that don't require a live LLM.

We use a fake provider to exercise the Agent state machine end-to-end.
"""

import pytest

from lumichy_agent.agent import Agent, State
from lumichy_agent.context import ExecutionContext
from lumichy_agent.llm import LlmProvider, LlmRequest, LlmResponse
from lumichy_agent.rag import chunk_text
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


class RecordingProvider(FakeProvider):
    """Remembers the requests it receives."""

    def __init__(self):
        super().__init__()
        self.requests: list[LlmRequest] = []

    def complete(self, request: LlmRequest) -> LlmResponse:
        self.requests.append(request)
        return super().complete(request)

    async def acomplete(self, request: LlmRequest) -> LlmResponse:
        self.requests.append(request)
        return await super().acomplete(request)


async def test_agent_forwards_session_id_to_provider(tmp_path):
    provider = RecordingProvider()
    agent = Agent(provider, context=ExecutionContext(), session_id="conv-1",
                  session_store_dir=str(tmp_path))
    agent.run("hi")
    await agent.arun("again")
    assert [r.session_id for r in provider.requests] == ["conv-1", "conv-1"]


class _FakeCompletions:
    def __init__(self):
        self.kwargs: dict = {}

    def _response(self):
        from types import SimpleNamespace

        msg = SimpleNamespace(content="ok", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None)

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self._response()


class _FakeAsyncCompletions(_FakeCompletions):
    async def create(self, **kwargs):  # type: ignore[override]
        self.kwargs = kwargs
        return self._response()


def _openai_provider_with_fakes():
    from types import SimpleNamespace

    from lumichy_agent.llm import OpenAiProvider

    provider = OpenAiProvider("m", api_key="test-key", base_url="http://127.0.0.1:1/v1")
    sync, async_ = _FakeCompletions(), _FakeAsyncCompletions()
    provider._client = SimpleNamespace(chat=SimpleNamespace(completions=sync))
    provider._aclient = SimpleNamespace(chat=SimpleNamespace(completions=async_))
    return provider, sync, async_


async def test_openai_provider_sends_session_header():
    provider, sync, async_ = _openai_provider_with_fakes()
    msgs = [Message(role="user", content=[ContentItem.text_item("hi")])]
    provider.complete(LlmRequest(messages=msgs, session_id="conv-1"))
    await provider.acomplete(LlmRequest(messages=msgs, session_id="conv-1"))
    assert sync.kwargs["extra_headers"] == {"X-Session-Id": "conv-1"}
    assert async_.kwargs["extra_headers"] == {"X-Session-Id": "conv-1"}


def test_openai_provider_omits_header_without_session():
    provider, sync, _ = _openai_provider_with_fakes()
    msgs = [Message(role="user", content=[ContentItem.text_item("hi")])]
    provider.complete(LlmRequest(messages=msgs))
    assert "extra_headers" not in sync.kwargs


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


def test_long_term_memory_recall_and_forget():
    """recall ranks by overlap; forget removes entries."""
    from lumichy_agent.memory import LongTermMemory
    import tempfile, os

    d = tempfile.mkdtemp()
    mem = LongTermMemory(path=os.path.join(d, "mem.json"))
    mem.add("hobby", "User enjoys hiking in the mountains", tags=["preferences"])
    mem.add("work", "User is a python developer building agents", tags=["job"])

    items = mem.recall("what does the user like to do outdoors")
    keys = [k for k, _, _ in items]
    assert "hobby" in keys
    # "hobby" should outrank "work" for an outdoors query.
    assert keys.index("hobby") < keys.index("work")

    assert mem.forget("hobby") is True
    assert mem.forget("hobby") is False  # already gone
    assert [k for k, _, _ in mem.recall("hiking")] == []


def test_agent_registers_memory_tools(tmp_path):
    """Agent with long_term auto-registers remember/recall/forget tools."""
    from lumichy_agent.memory import LongTermMemory
    from lumichy_agent.tools.registry import get_tool

    mem = LongTermMemory(path=str(tmp_path / "mem.json"))
    Agent(FakeProvider(), context=ExecutionContext(), long_term=mem)
    for name in ("remember", "recall", "forget"):
        assert get_tool(name) is not None


def test_long_term_memory_with_embedder(tmp_path):
    """A callable embed function enables cosine-based semantic recall."""
    from lumichy_agent.memory import LongTermMemory

    def fake_embed(text: str) -> list[float]:
        # Deterministic toy embedding: one-hot-ish on a fixed vocabulary.
        vocab = ["cat", "dog", "mountain", "python", "agent"]
        return [1.0 if w in text.lower() else 0.0 for w in vocab]

    mem = LongTermMemory(path=str(tmp_path / "mem.json"), embed=fake_embed)
    mem.add("pet", "I have a cat at home", tags=["home"])
    mem.add("job", "I write python agents for work", tags=["job"])

    items = mem.recall("tell me about your cat")
    keys = [k for k, _, _ in items]
    assert keys[0] == "pet"  # cosine matches the cat dimension


def test_embedder_adapter_normalises_to_single_text_fn(tmp_path):
    """An Embedder-like instance passed to LongTermMemory is adapted to a
    single-text callable, so the same provider can back memory and RAG."""
    from lumichy_agent.memory import LongTermMemory
    from lumichy_agent.embeddings import as_single_embed_fn

    class StubEmbedder:
        dim = 3

        def embed(self, texts, task="retrieval.passage"):
            return [[float(len(t)), 0.0, 0.0] for t in texts]

    emb = StubEmbedder()
    single = as_single_embed_fn(emb)
    assert single("abc") == [3.0, 0.0, 0.0]

    # LongTermMemory accepts the Embedder instance directly (not just a fn).
    mem = LongTermMemory(path=str(tmp_path / "mem.json"), embed=emb)
    mem.add("k", "hello world", tags=["x"])
    assert "vec" in mem._data["k"]  # embedding stored as a vector


def test_rag_vectorstore_with_embedder(tmp_path):
    """VectorStore uses an Embedder for passage/query embeddings."""
    from lumichy_agent.rag import VectorStore, build_index

    class StubEmbedder:
        dim = 2

        def embed(self, texts, task="retrieval.passage"):
            # passage vs query get deliberately different vectors to mirror
            # provider task routing.
            if task == "retrieval.query":
                return [[1.0, 0.0] for _ in texts]
            return [[0.0, 1.0] for _ in texts]

    store = VectorStore(embedder=StubEmbedder())
    store.add("Atlas is an autonomous agent framework")
    store.add("The weather is sunny today")
    hits = store.search("agent framework", top_k=1)
    assert "Atlas" in hits[0].text


def test_rag_offline_fallback():
    """Without an embedder, VectorStore still searches via bag-of-words."""
    from lumichy_agent.rag import VectorStore

    store = VectorStore()
    store.add("the cat sat on the mat")
    store.add("a dog ran in the park")
    hits = store.search("cat mat", top_k=1)
    assert "cat" in hits[0].text


def test_chunk_text_english_by_word():
    """English text is chunked by word with overlap."""
    text = "the cat sat on the mat and the dog ran in the park"
    chunks = chunk_text(text, size=4, overlap=1)
    assert len(chunks) > 1
    assert all(isinstance(c, str) and c for c in chunks)


def test_chunk_text_cjk_by_character():
    """CJK (Japanese/Chinese) text is chunked by character, not collapsed into
    a single chunk like the old space-based splitter would."""
    text = (
        "アトラスはゼロから作られた自律エージェントフレームワークです。"
        "長期記憶は重要な事実と好みを保持します。RAGはローカル文書を検索します。"
        "エージェントは計画と実行を繰り返しながらタスクを完了します。"
    )
    chunks = chunk_text(text, size=20, overlap=5)
    # Must split into multiple chunks (old code produced exactly one).
    assert len(chunks) > 1
    # Each chunk should be near the requested size and not exceed it by much.
    for c in chunks:
        assert len(c) <= 60  # allow sentence-boundary extension slack
    # Reconstructed text must preserve all characters (order-agnostic check).
    assert "".join(chunks)  # non-empty
    assert all(ch in text for ch in "".join(chunks))


def test_rag_source_filter():
    """VectorStore.search honours source_filter on Chunk.source."""
    from lumichy_agent.rag import VectorStore

    store = VectorStore()
    store.add("the cat sat on the mat", source="a.txt")
    store.add("a dog ran in the park", source="b.txt")
    hits = store.search("the animal", top_k=5, source_filter="b.txt")
    assert len(hits) == 1
    assert hits[0].source == "b.txt"


def test_make_rag_tools_registers_search():
    """make_rag_tools returns a callable rag_search tool bound to the store."""
    from lumichy_agent.rag import VectorStore
    from lumichy_agent.rag_tools import make_rag_tools, build_context

    store = VectorStore()
    store.add("the cat sat on the mat", source="a.txt")
    specs = make_rag_tools(store)
    assert any(s.name == "rag_search" for s in specs)

    # The tool returns matched passages (Chunk.text) as a formatted string.
    out = specs[0].func(query="cat", top_k=1)
    assert "cat" in out

    # build_context formats the same hits as a system-prompt block.
    ctx = build_context(store, "cat", top_k=1)
    assert "cat" in ctx and "source" in ctx


def test_agent_registers_rag_tool():
    """Agent with rag_store auto-registers the rag_search tool."""
    from lumichy_agent.rag import VectorStore
    from lumichy_agent.tools.registry import get_tool

    store = VectorStore()
    store.add("the cat sat on the mat", source="a.txt")
    Agent(FakeProvider(), context=ExecutionContext(), rag_store=store)
    assert get_tool("rag_search") is not None


def test_agent_injects_rag_context_into_system_prompt():
    """When rag_store is set, _system() prepends relevant chunks (no LLM call)."""
    from lumichy_agent.rag import VectorStore

    store = VectorStore()
    store.add("Atlas is an autonomous agent framework written in Python.", source="docs.txt")
    agent = Agent(FakeProvider(), context=ExecutionContext(), rag_store=store)
    # Inject a user message so the query is non-empty.
    agent.ctx.add_message(Message(role="user", content=[ContentItem.text_item("What is Atlas?")]))
    sys_msg = agent._system()
    assert "Atlas" in sys_msg.text()


def test_chroma_store_roundtrip():
    """ChromaStore indexes and retrieves via chromadb (skipped without chromadb)."""
    chromadb = __import__("importlib").util.find_spec("chromadb")
    if chromadb is None:
        import pytest

        pytest.skip("chromadb not installed")

    import tempfile
    from lumichy_agent.embeddings import JinaEmbedder
    from lumichy_agent.rag import ChromaStore

    try:
        emb = JinaEmbedder()
    except ValueError:
        import pytest

        pytest.skip("JINA_API_KEY not set")

    with tempfile.TemporaryDirectory() as d:
        store = ChromaStore(embedder=emb, persist_directory=d)
        store.add("Atlas is an autonomous agent framework.", source="a.txt")
        store.add("The weather is sunny today.", source="b.txt")
        hits = store.search("autonomous agent framework", top_k=1)
        assert "Atlas" in hits[0].text
        # Reopen and confirm persistence.
        store2 = ChromaStore(embedder=emb, persist_directory=d)
        assert store2.count() >= 1


# ---------------------------------------------------------------------------
# Skill selection (LLM-based, Progressive Disclosure)
# ---------------------------------------------------------------------------

def _make_skill_files(tmp_path):
    """Write two skill .md files and return the directory."""
    d = tmp_path / "skills"
    d.mkdir()
    (d / "summarize.md").write_text(
        "---\ndescription: Condense long text into a brief summary\ntriggers: [summarize, summary, tldr, condense]\n---\n"
        "Summarize the given text into 3 bullets. Preserve key facts.",
        encoding="utf-8",
    )
    (d / "web_research.md").write_text(
        "---\ndescription: Search the web for up-to-date information\ntriggers: [research, search web, find online, latest news]\n---\n"
        "Use web search to gather current sources before answering.",
        encoding="utf-8",
    )
    return str(d)


class _RouterProvider(FakeProvider):
    """Pretends to be the LLM skill router: returns a JSON skill selection."""

    def __init__(self, picked):
        super().__init__()
        self._picked = picked

    def complete(self, request: LlmRequest) -> LlmResponse:
        # Only the skill-selection call returns JSON; other calls are final text.
        full = "\n".join(m.text() for m in request.messages)
        if "skill router" in full:
            return LlmResponse(content=[ContentItem.text_item(
                '{"skills": ' + str(self._picked).replace("'", '"') + '}'
            )])
        return LlmResponse(content=[ContentItem.text_item("Hello from fake.")])


def test_discover_skills_parses_front_matter(tmp_path):
    """discover_skills reads name/description/triggers/body from markdown."""
    from lumichy_agent.skills import discover_skills

    d = _make_skill_files(tmp_path)
    skills = discover_skills(d)
    names = {s.name for s in skills}
    assert names == {"summarize", "web_research"}
    summ = next(s for s in skills if s.name == "summarize")
    assert "Condense" in summ.description
    assert "tldr" in summ.triggers
    assert "bullets" in summ.body


def test_select_skills_uses_llm_and_validates(tmp_path):
    """select_skills asks the LLM and validates names against the catalog."""
    from lumichy_agent.skills import discover_skills, select_skills

    d = _make_skill_files(tmp_path)
    skills = discover_skills(d)
    provider = _RouterProvider(["summarize"])
    picked = select_skills(provider, "please tldr this", skills)
    assert picked == ["summarize"]


def test_select_skills_drops_unknown_names(tmp_path):
    """The LLM cannot invent skills not in the catalog."""
    from lumichy_agent.skills import discover_skills, select_skills

    d = _make_skill_files(tmp_path)
    skills = discover_skills(d)
    provider = _RouterProvider(["summarize", "nonexistent"])
    picked = select_skills(provider, "anything", skills)
    assert picked == ["summarize"]


def test_build_skills_prompt_discloses_only_selected(tmp_path):
    """Progressive Disclosure: only selected skill bodies enter the prompt."""
    from lumichy_agent.skills import build_skills_prompt, discover_skills

    d = _make_skill_files(tmp_path)
    skills = discover_skills(d)
    provider = _RouterProvider(["summarize"])
    prompt = build_skills_prompt("please summarize", skills, provider=provider)
    assert "Summarize the given text" in prompt          # selected body shown
    assert "web search" not in prompt.lower()             # other body hidden


def test_build_skills_prompt_falls_back_to_triggers(tmp_path):
    """When the LLM selects nothing, the trigger heuristic still fires."""
    from lumichy_agent.skills import build_skills_prompt, discover_skills

    d = _make_skill_files(tmp_path)
    skills = discover_skills(d)
    # Router returns an empty list -> trigger fallback should match "tldr".
    provider = _RouterProvider([])
    prompt = build_skills_prompt("give me a tldr", skills, provider=provider)
    assert "Summarize the given text" in prompt


def test_build_skills_prompt_offline_no_provider(tmp_path):
    """Without a provider, only the trigger heuristic is used (fully offline)."""
    from lumichy_agent.skills import build_skills_prompt, discover_skills

    d = _make_skill_files(tmp_path)
    skills = discover_skills(d)
    prompt = build_skills_prompt("find the latest news online", skills, provider=None)
    assert "web search" in prompt.lower()

    # No trigger and no provider -> empty (no disclosure).
    none = build_skills_prompt("what is 2 + 2?", skills, provider=None)
    assert none == ""


def test_agent_injects_selected_skills_into_system_prompt(tmp_path):
    """End-to-end: Agent(skills_dir=) resolves & discloses skills at run time."""
    from lumichy_agent.skills import discover_skills

    d = _make_skill_files(tmp_path)
    skills = discover_skills(d)
    provider = _RouterProvider(["web_research"])
    # At init the catalog is loaded (bodies NOT yet in the system prompt).
    agent = Agent(provider, context=ExecutionContext(), skills_dir=d)
    assert agent.skills is not None
    assert {s.name for s in agent.skills} == {"summarize", "web_research"}

    # No user message yet -> catalog alone, no body disclosed.
    base = agent._system().text()
    assert "web search" not in base.lower()

    # After a query that matches web_research, its body is disclosed.
    agent.ctx.messages.append(Message(role="system", content=[ContentItem.text_item("ignored")]))
    agent.ctx.messages.append(Message(role="user", content=[ContentItem.text_item("research the topic")]))
    sys_msg = agent._system()
    assert "web search" in sys_msg.text().lower()
    assert "bullets" not in sys_msg.text().lower()  # summarize body not disclosed


def test_agent_skips_skills_when_dir_unset():
    """Without skills_dir, the Agent holds no catalog and discloses nothing."""
    provider = FakeProvider()
    agent = Agent(provider, context=ExecutionContext())
    assert agent.skills is None
    assert "Relevant skills" not in agent._system().text()


def test_load_skill_catalog_returns_none_without_dir():
    """load_skill_catalog returns None when no directory is provided."""
    from lumichy_agent.skills import load_skill_catalog

    assert load_skill_catalog(None) is None
    assert load_skill_catalog("") is None


def test_resolve_skills_discloses_only_selected(tmp_path):
    """resolve_skills picks via LLM and loads only the chosen bodies."""
    from lumichy_agent.skills import discover_skills, resolve_skills

    d = _make_skill_files(tmp_path)
    skills = discover_skills(d)
    provider = _RouterProvider(["summarize"])
    block = resolve_skills("please tldr this", skills, provider)
    assert "Summarize the given text" in block
    assert "web search" not in block.lower()


def test_resolve_skills_trigger_fallback_without_provider(tmp_path):
    """resolve_skills falls back to triggers when provider is None."""
    from lumichy_agent.skills import discover_skills, resolve_skills

    d = _make_skill_files(tmp_path)
    skills = discover_skills(d)
    block = resolve_skills("find the latest news online", skills, None)
    assert "web search" in block.lower()





# --- OpenAI message-contract regressions (found via LLM router integration) ---


def test_openai_messages_split_parallel_tool_results():
    """Each tool result must be its own `tool` message keyed by its call id.

    The agent stores all results of one turn in a single tool Message; sending
    it merged leaves the other call ids unanswered and OpenAI rejects it (400).
    """
    from lumichy_agent.llm import OpenAiProvider

    provider = OpenAiProvider("m", api_key="k", base_url="http://127.0.0.1:1/v1")
    assistant = Message(role="assistant", content=[
        ContentItem.tool_call("calculator", {"expression": "1+1"}, "call_a"),
        ContentItem.tool_call("calculator", {"expression": "2+1"}, "call_b"),
    ])
    results = Message(role="tool", content=[
        ContentItem.tool_result("call_a", "2"),
        ContentItem.tool_result("call_b", "3"),
    ])
    out = provider._openai_messages([Message(role="user", content=[ContentItem.text_item("go")]),
                                     assistant, results])
    tools = [m for m in out if m["role"] == "tool"]
    assert [(m["tool_call_id"], m["content"][0]["text"]) for m in tools] == [("call_a", "2"), ("call_b", "3")]
    assert [tc["id"] for tc in out[1]["tool_calls"]] == ["call_a", "call_b"]


def test_context_optimizer_never_orphans_tool_results():
    """Truncation keeps tool_calls and their results together and never starts with `tool`."""
    from lumichy_agent.memory import ContextOptimizer

    system = Message(role="system", content=[ContentItem.text_item("sys")])
    user = Message(role="user", content=[ContentItem.text_item("calc")])
    assistant = Message(role="assistant", content=[
        ContentItem.text_item("y" * 44000),
        ContentItem.tool_call("calculator", {"expression": "1"}, "call_z"),
    ])
    tool = Message(role="tool", content=[ContentItem.tool_result("call_z", "1")])
    kept = ContextOptimizer.optimize([system, user, assistant, tool], budget_tokens=10000)
    roles = [m.role for m in kept]
    assert roles[0] == "system"
    # the task (latest user message) is re-attached in front of the kept tool group
    assert roles[1:] == ["user", "assistant", "tool"]


def test_context_optimizer_counts_tool_output():
    """A huge tool result counts toward the budget, so older turns get trimmed."""
    from lumichy_agent.memory import ContextOptimizer

    old_user = Message(role="user", content=[ContentItem.text_item("old " * 100)])
    old_answer = Message(role="assistant", content=[ContentItem.text_item("old answer")])
    user = Message(role="user", content=[ContentItem.text_item("read the file")])
    assistant = Message(role="assistant", content=[ContentItem.tool_call("read_file", {"path": "a"}, "c1")])
    tool = Message(role="tool", content=[ContentItem.tool_result("c1", "x" * 40000)])
    kept = ContextOptimizer.optimize([old_user, old_answer, user, assistant, tool], budget_tokens=10000,
                                     max_tool_result_tokens=10**9)
    # the older turn is trimmed; the current task stays
    assert [m.text() or m.role for m in kept] == ["read the file", "assistant", "tool"]


def test_context_optimizer_keeps_system_order():
    from lumichy_agent.memory import ContextOptimizer

    s1 = Message(role="system", content=[ContentItem.text_item("first")])
    s2 = Message(role="system", content=[ContentItem.text_item("second")])
    u = Message(role="user", content=[ContentItem.text_item("hi")])
    kept = ContextOptimizer.optimize([s1, u, s2])
    assert [m.text() for m in kept] == ["first", "second", "hi"]


def test_agent_reused_with_session_does_not_duplicate_history(tmp_path):
    provider = RecordingProvider()
    agent = Agent(provider, context=ExecutionContext(), session_id="dup",
                  session_store_dir=str(tmp_path))
    agent.run("first")
    agent.run("second")
    users = [m.text() for m in provider.requests[-1].messages if m.role == "user"]
    assert users == ["first", "second"]


class _TruncatingProvider(FakeProvider):
    """Spends the whole budget 'reasoning' unless max_tokens is large enough."""

    def __init__(self, needed: int):
        super().__init__()
        self.needed = needed
        self.seen: list[int] = []

    def _reply(self, request: LlmRequest) -> LlmResponse:
        self.seen.append(request.max_tokens)
        if request.max_tokens < self.needed:
            return LlmResponse(content=[], finish_reason="length")
        return LlmResponse(content=[ContentItem.text_item("answer")], finish_reason="stop")

    def complete(self, request: LlmRequest) -> LlmResponse:
        return self._reply(request)

    async def acomplete(self, request: LlmRequest) -> LlmResponse:
        return self._reply(request)


async def test_agent_retries_once_when_reply_truncated_empty():
    provider = _TruncatingProvider(needed=8000)
    agent = Agent(provider, context=ExecutionContext(), max_tokens=2048)
    assert agent.run("q").output == "answer"
    assert provider.seen == [2048, 8192]
    provider.seen.clear()
    assert (await agent.arun("q2")).output == "answer"
    assert provider.seen == [2048, 8192]


def test_agent_max_tokens_from_env(monkeypatch):
    monkeypatch.setenv("DEFAULT_MAX_TOKENS", "6000")
    provider = RecordingProvider()
    Agent(provider, context=ExecutionContext()).run("hi")
    assert provider.requests[-1].max_tokens == 6000


def test_context_optimizer_keeps_system_prompt_when_truncating():
    from lumichy_agent.memory import ContextOptimizer

    system = Message(role="system", content=[ContentItem.text_item("sys")])
    old = Message(role="user", content=[ContentItem.text_item("o" * 44000)])
    new = Message(role="user", content=[ContentItem.text_item("latest")])
    kept = ContextOptimizer.optimize([system, old, new], budget_tokens=10000)
    assert [m.text() for m in kept] == ["sys", "latest"]


def test_context_optimizer_keeps_task_during_long_tool_loop():
    """Regression: a long tool loop must not push the user's request out of the window.

    Seen live: after a few file listings / reads the request ("/fix ...") was
    trimmed, the model lost its goal and kept calling tools until max_iterations.
    """
    from lumichy_agent.memory import ContextOptimizer

    system = Message(role="system", content=[ContentItem.text_item("sys")])
    task = Message(role="user", content=[ContentItem.text_item("/fix login input is not cleared")])
    history = [system, task]
    for i in range(4):
        history.append(Message(role="assistant", content=[
            ContentItem.tool_call("bash", {"command": f"cat file{i}"}, f"c{i}a"),
            ContentItem.tool_call("bash", {"command": f"ls dir{i}"}, f"c{i}b"),
        ]))
        history.append(Message(role="tool", content=[
            ContentItem.tool_result(f"c{i}a", "x" * 12000),
            ContentItem.tool_result(f"c{i}b", "y" * 4000),
        ]))
    kept = ContextOptimizer.optimize(history, budget_tokens=10000)
    roles = [m.role for m in kept]
    assert roles[:2] == ["system", "user"]
    assert kept[1] is task
    # what follows the task is whole assistant+tool groups, newest last
    assert roles[2:] and roles[2] == "assistant" and roles[-1] == "tool"
    assert len(kept) < len(history)  # older groups were trimmed


def test_context_optimizer_clips_huge_tool_output_instead_of_dropping_steps():
    """One huge tool output is shortened, so earlier steps of the loop survive."""
    from lumichy_agent.memory import ContextOptimizer

    task = Message(role="user", content=[ContentItem.text_item("investigate")])
    step1 = Message(role="assistant", content=[ContentItem.tool_call("list_directory", {"path": "."}, "s1")])
    out1 = Message(role="tool", content=[ContentItem.tool_result("s1", "a.py b.py")])
    step2 = Message(role="assistant", content=[ContentItem.tool_call("search_files", {"q": "login"}, "s2")])
    huge = "HEAD" + "z" * 200000 + "TAIL"
    out2 = Message(role="tool", content=[ContentItem.tool_result("s2", huge)])
    history = [task, step1, out1, step2, out2]
    kept = ContextOptimizer.optimize(history, budget_tokens=10000)
    assert [m.role for m in kept] == ["user", "assistant", "tool", "assistant", "tool"]
    clipped = kept[-1].content[0].data["output"]
    assert clipped.startswith("HEAD") and clipped.endswith("TAIL")
    assert "characters omitted" in clipped and len(clipped) < 20000
    # the agent's own history is untouched
    assert out2.content[0].data["output"] == huge


class _AlwaysToolProvider(FakeProvider):
    """Keeps asking for a tool until it is offered none, then answers."""

    def __init__(self):
        super().__init__()
        self.requests: list[LlmRequest] = []

    def _reply(self, request: LlmRequest) -> LlmResponse:
        self.requests.append(request)
        if not request.tools:
            return LlmResponse(content=[ContentItem.text_item("summary of findings")], finish_reason="stop")
        call_id = f"c{len(self.requests)}"
        return LlmResponse(content=[], tool_calls=[{"id": call_id, "name": "calculator", "args": {"expression": "1+1"}}],
                           finish_reason="tool_calls")

    def complete(self, request: LlmRequest) -> LlmResponse:
        return self._reply(request)

    async def acomplete(self, request: LlmRequest) -> LlmResponse:
        return self._reply(request)


async def test_agent_wraps_up_when_step_limit_is_reached():
    """At max_iterations the agent asks once more without tools instead of returning raw tool output."""
    from lumichy_agent import tools  # noqa: F401  registers calculator

    for run in ("sync", "async"):
        provider = _AlwaysToolProvider()
        ctx = ExecutionContext()
        ctx.max_iterations = 6
        agent = Agent(provider, context=ctx, dangerously_skip_permissions=True)
        result = agent.run("loop forever") if run == "sync" else await agent.arun("loop forever")
        assert result.output == "summary of findings", run
        final = provider.requests[-1]
        assert final.tools == []
        # A user turn: as a trailing system note DeepSeek answered with raw tool-call markup.
        assert final.messages[-1].role == "user"
        assert "step limit" in final.messages[-1].text()
        assert result.messages[-1].role == "assistant"
        # The wrap-up note is not stored in the agent's history.
        assert not any(m.role == "user" and "step limit" in m.text() for m in result.messages)
        # max_iterations counts model turns: 6 turns with tools, then the wrap-up.
        assert len(provider.requests) == 7, run
        assert result.tool_calls == 6, run


class _MarkupWrapUpProvider(_AlwaysToolProvider):
    """Answers the wrap-up with DeepSeek's raw DSML tool-call markup `bad_answers` times."""

    DSML = '<｜｜DSML｜｜ calls>\n<｜｜DSML｜｜ invoke name="read_file">\n</｜｜DSML｜｜ invoke>'

    def __init__(self, bad_answers: int):
        super().__init__()
        self.bad_answers = bad_answers

    def _reply(self, request: LlmRequest) -> LlmResponse:
        if not request.tools and self.bad_answers > 0:
            self.requests.append(request)
            self.bad_answers -= 1
            return LlmResponse(content=[ContentItem.text_item(self.DSML)], finish_reason="stop")
        return super()._reply(request)


async def test_wrap_up_retries_once_when_model_writes_raw_tool_markup():
    from lumichy_agent import tools  # noqa: F401

    for run in ("sync", "async"):
        provider = _MarkupWrapUpProvider(bad_answers=1)
        ctx = ExecutionContext()
        ctx.max_iterations = 2
        agent = Agent(provider, context=ctx, dangerously_skip_permissions=True)
        result = agent.run("loop") if run == "sync" else await agent.arun("loop")
        assert result.output == "summary of findings", run
        assert "plain prose" in provider.requests[-1].messages[-1].text()


async def test_wrap_up_never_returns_raw_tool_markup():
    from lumichy_agent import tools  # noqa: F401

    for run in ("sync", "async"):
        provider = _MarkupWrapUpProvider(bad_answers=2)
        ctx = ExecutionContext()
        ctx.max_iterations = 2
        agent = Agent(provider, context=ctx, dangerously_skip_permissions=True)
        result = agent.run("loop") if run == "sync" else await agent.arun("loop")
        assert "DSML" not in result.output, run
        assert "error message" in result.output
        assert "DSML" not in result.messages[-1].text()


def test_raw_tool_markup_detection():
    from lumichy_agent.agent import _has_raw_tool_markup

    assert _has_raw_tool_markup('<｜｜DSML｜｜ calls>\n<｜｜DSML｜｜ invoke name="x">')
    assert _has_raw_tool_markup('<|DSML| invoke name="x">')
    assert _has_raw_tool_markup('<tool_call>{"name": "x"}</tool_call>')
    assert not _has_raw_tool_markup("Run `python -m build` and paste the error.")
    assert not _has_raw_tool_markup("")


def test_denied_tool_result_says_do_not_retry_and_carries_tool_name():
    from lumichy_agent import tools  # noqa: F401

    provider = _AlwaysToolProvider()
    ctx = ExecutionContext()
    ctx.max_iterations = 1
    agent = Agent(provider, context=ctx, approval_callback=lambda pending: pending.reject())
    # calculator is not dangerous; force an approval prompt for it
    agent._authorize = lambda call: False
    result = agent.run("x")
    denial = [e for e in result.events if e.kind == "tool_result"][0]
    assert denial.data["tool"] == "calculator"
    assert "Do not retry" in denial.data["output"]


def test_default_system_prompt_asks_user_for_missing_info():
    agent = Agent(FakeProvider(), context=ExecutionContext())
    assert "ask the user" in agent.system_prompt


def test_read_file_decodes_utf16_and_bom(tmp_path):
    from lumichy_agent.tools.builtins import read_file

    (tmp_path / "ps.txt").write_bytes("Collecting pytest\r\n".encode("utf-16"))  # PowerShell 5.1 `>`
    (tmp_path / "bom.txt").write_bytes("﻿こんにちは".encode("utf-8"))
    (tmp_path / "plain.txt").write_text("plain", encoding="utf-8")
    (tmp_path / "bin.dat").write_bytes(b"\x00\x81\xfe\x80")
    ctx = ExecutionContext(cwd=str(tmp_path))
    assert read_file("ps.txt", ctx=ctx) == "Collecting pytest\r\n"
    assert read_file("bom.txt", ctx=ctx) == "こんにちは"
    assert read_file("plain.txt", ctx=ctx) == "plain"
    assert read_file("bin.dat", ctx=ctx).startswith("Error reading bin.dat: not a UTF-8/UTF-16 text file")


def test_cli_prints_tool_results_live_with_tool_name(capsys):
    from lumichy_agent.cli import _print_event
    from lumichy_agent.types import AgentEvent

    _print_event(AgentEvent(kind="tool_result", data={"name": "call_00_x", "tool": "read_file",
                                                       "output": "line1\nline2"}))
    _print_event(AgentEvent(kind="tool_result", data={"name": "call_01_y", "output": "no tool name"}))
    out = capsys.readouterr().out
    assert "[tool] read_file: line1 line2" in out
    assert "[tool] call_01_y: no tool name" in out


def test_agent_context_budget_from_env(monkeypatch):
    monkeypatch.setenv("DEFAULT_CONTEXT_TOKENS", "5000")
    assert Agent(FakeProvider(), context=ExecutionContext()).context_budget_tokens == 5000
    monkeypatch.delenv("DEFAULT_CONTEXT_TOKENS")
    assert Agent(FakeProvider(), context=ExecutionContext()).context_budget_tokens == 32000


class _FakeCompletions:
    def __init__(self, fail: bool = False):
        self.fail = fail
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        if self.fail:
            raise RuntimeError("upstream down")
        from openai.types.chat import ChatCompletion
        return ChatCompletion.model_validate({
            "id": "c1", "object": "chat.completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "答え" * 300}}],
        })


def _wire_provider(fail: bool = False):
    from types import SimpleNamespace
    from lumichy_agent.llm import OpenAiProvider

    provider = OpenAiProvider(model="auto", api_key="sk-secret", base_url="http://127.0.0.1:1/v1")
    completions = _FakeCompletions(fail)
    provider._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return provider, completions


def test_full_messages_are_not_logged_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("LUMICHY_LOG_MESSAGES", raising=False)
    provider, completions = _wire_provider()
    provider.complete(LlmRequest(messages=[Message(role="user", content=[ContentItem.text_item("hi")])]))
    assert "extra_headers" not in completions.kwargs  # no X-Request-Id either


def test_full_messages_logged_with_request_id_when_enabled(tmp_path, monkeypatch):
    from lumichy_agent.llm import read_message_log

    log = tmp_path / "logs" / "agent-messages.log"
    monkeypatch.setenv("LUMICHY_LOG_MESSAGES", str(log))
    provider, completions = _wire_provider()
    long_text = "長い質問" * 500
    req = LlmRequest(messages=[Message(role="user", content=[ContentItem.text_item(long_text)])],
                     session_id="s1")
    provider.complete(req)
    request, response = read_message_log(str(log))
    rid = completions.kwargs["extra_headers"]["X-Request-Id"]
    assert completions.kwargs["extra_headers"]["X-Session-Id"] == "s1"
    assert request["kind"] == "request" and request["request_id"] == rid
    assert request["body"]["messages"][0]["content"] == [{"type": "text", "text": long_text}]  # untruncated
    assert response["kind"] == "response" and response["request_id"] == rid
    assert response["body"]["choices"][0]["message"]["content"] == "答え" * 300
    text = log.read_text(encoding="utf-8")
    assert "sk-secret" not in text
    # Readable as is: a header line per record, then indented JSON with real Japanese text.
    assert text.startswith("===== ") and f" request request_id={rid} =====\n{{\n  " in text
    assert f"\n===== " in text and f" response request_id={rid} =====" in text
    assert "長い質問" in text


def test_full_message_log_records_errors(tmp_path, monkeypatch):
    from lumichy_agent.llm import read_message_log

    log = tmp_path / "m.log"
    monkeypatch.setenv("LUMICHY_LOG_MESSAGES", str(log))
    provider, _ = _wire_provider(fail=True)
    with pytest.raises(RuntimeError):
        provider.complete(LlmRequest(messages=[Message(role="user", content=[ContentItem.text_item("hi")])]))
    request, response = read_message_log(str(log))
    assert response["request_id"] == request["request_id"]
    assert response["error"] == "RuntimeError: upstream down"


# --- interactive chat ----------------------------------------------------


def _run_chat(monkeypatch, tmp_path, provider, inputs, *argv):
    """Run `lumichy-agent chat <argv>` with scripted input; an exception in ``inputs`` is raised."""
    from lumichy_agent import cli

    feed = iter(inputs)

    def fake_input(prompt=""):
        item = next(feed, EOFError())
        if isinstance(item, BaseException):
            raise item
        return item

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("builtins.input", fake_input)
    monkeypatch.setattr(cli, "_provider", lambda: provider)
    monkeypatch.setattr("sys.argv", ["lumichy-agent", "chat", *argv])
    cli.main()


def _user_texts(request):
    return [m.text() for m in request.messages if m.role == "user"]


def test_chat_keeps_history_and_session_across_turns(tmp_path, monkeypatch, capsys):
    provider = RecordingProvider()
    _run_chat(monkeypatch, tmp_path, provider, ["one", "", "/fix two", "/exit", "never"])
    # Unknown /commands go to the agent (an LLM router may have rules for them).
    assert [_user_texts(r) for r in provider.requests] == [["one"], ["one", "/fix two"]]
    ids = {r.session_id for r in provider.requests}
    assert len(ids) == 1 and None not in ids
    sid = ids.pop()
    assert f"--session {sid}" in capsys.readouterr().out

    # A later chat with the same id continues the conversation.
    again = RecordingProvider()
    _run_chat(monkeypatch, tmp_path, again, ["three"], "--session", sid)
    assert _user_texts(again.requests[0]) == ["one", "/fix two", "three"]
    assert "continuing (4 messages)" in capsys.readouterr().out


def test_chat_new_starts_a_separate_session(tmp_path, monkeypatch):
    provider = RecordingProvider()
    _run_chat(monkeypatch, tmp_path, provider, ["/new", "two"], "one", "-i")
    assert [_user_texts(r) for r in provider.requests] == [["one"], ["two"]]
    assert provider.requests[0].session_id != provider.requests[1].session_id


def test_chat_multi_line_message(tmp_path, monkeypatch):
    provider = RecordingProvider()
    _run_chat(monkeypatch, tmp_path, provider, ['"""fix this', "  line 2", 'line 3"""', '"""one line"""'])
    assert _user_texts(provider.requests[-1]) == ["fix this\n  line 2\nline 3", "one line"]


def test_one_shot_chat_does_not_prompt(tmp_path, monkeypatch, capsys):
    provider = RecordingProvider()
    _run_chat(monkeypatch, tmp_path, provider, [AssertionError("must not read input")], "one")
    assert "Answer: Hello from fake." in capsys.readouterr().out


@pytest.mark.parametrize("error, shown", [(KeyboardInterrupt(), "[stopped]"), (RuntimeError("boom"), "RuntimeError: boom")])
def test_chat_survives_interrupted_tool_call(tmp_path, monkeypatch, capsys, error, shown):
    """Ctrl+C or an error mid-turn: the chat goes on and every tool call has a result."""
    from lumichy_agent.types import ContentType

    class ToolThenAnswer(RecordingProvider):
        async def acomplete(self, request):
            self.requests.append(request)
            if len(self.requests) == 1:
                return LlmResponse(content=[], tool_calls=[{"id": "c1", "name": "calculator", "args": {"expression": "1+1"}}])
            return LlmResponse(content=[ContentItem.text_item("ok")])

    def broken(self, call):
        raise error

    provider = ToolThenAnswer()
    monkeypatch.setattr(Agent, "_authorize", broken)
    _run_chat(monkeypatch, tmp_path, provider, ["one", "two"])
    out = capsys.readouterr().out
    assert shown in out and "agent> ok" in out
    results = [c.data for m in provider.requests[1].messages for c in m.content if c.type == ContentType.TOOL_RESULT]
    assert [r["call_id"] for r in results] == ["c1"]
    assert _user_texts(provider.requests[1]) == ["one", "two"]


def test_plan_of_previous_turn_is_replaced(monkeypatch):
    from lumichy_agent import agent as agent_module

    class FakePlan:
        def __init__(self, goal):
            self.goal = goal

        def render(self):
            return f"PLAN {self.goal}"

    monkeypatch.setattr(agent_module, "create_plan", lambda provider, goal: FakePlan(goal))
    provider = RecordingProvider()
    agent = Agent(provider, context=ExecutionContext(), use_planning=True)
    agent.run("one")
    agent.run("two")
    plans = [m.text() for m in provider.requests[-1].messages if m.text().startswith("PLAN")]
    assert plans == ["PLAN two"]


def test_chat_hides_only_idle_connection_resets(caplog):
    import asyncio

    from lumichy_agent.cli import _on_loop_error

    loop = asyncio.new_event_loop()
    try:
        _on_loop_error(loop, {"message": "Exception in callback", "exception": ConnectionResetError(10054, "reset")})
        assert not caplog.records
        _on_loop_error(loop, {"message": "Exception in callback", "exception": ValueError("real bug")})
        assert "Exception in callback" in caplog.text
    finally:
        loop.close()

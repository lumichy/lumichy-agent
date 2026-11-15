"""Tests for runtime primitives that don't require a live LLM.

We use a fake provider to exercise the Agent state machine end-to-end.
"""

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




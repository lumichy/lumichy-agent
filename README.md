# lumichy-agent

**Build agents that don't just answer — they think, act, observe, and reflect.**

`lumichy-agent` is an autonomous-agent framework you can drop into a single
Python project and shape into anything from a quick research assistant to a
team of specialized sub-agents working in parallel. Instead of a single
prompt-and-react loop, it runs an explicit **event-driven runtime** where the
agent plans, calls tools, watches the outcome, and decides whether to pivot —
so it can recover from mistakes instead of silently guessing.

What makes it worth a look:

- It is **provider-agnostic**: swap OpenAI, Anthropic, or any OpenAI-compatible
  endpoint (local llama.cpp / vLLM models included) without touching your agent
  code.
- It is **observable**: every thought, tool call, and result is recorded into a
  hierarchical trace you can replay and audit.
- It **scales from one to many**: one agent for a focused task, or a parent
  orchestrator that delegates to a whole org chart of child agents.
- It **runs code safely**: generated Python and shell run in a local subprocess
  or an isolated E2B sandbox, with files the agent creates always visible to it.

Under the hood it is a small, readable codebase — built from scratch, no heavy
framework to fight with. A pluggable provider layer ties it together:

- **Event-driven runtime** — an explicit state machine
  (`THINK → ACT → OBSERVE → REFLECT → FINAL`) instead of a single ReAct loop.
- **Pluggable LLM providers** — a single `LlmProvider` interface backed by
  OpenAI and Anthropic, plus any OpenAI-compatible endpoint via `base_url`
  (e.g. local models served through llama.cpp / vLLM, or cloud providers that
  expose an OpenAI-compatible API).
- **Tool registry** — declarative `@tool` definitions with auto-generated JSON schemas and argument validation.
- **Sessions** — resume, fork, and snapshot conversations; the session buffer
  preserves turn-by-turn history so an agent can pick up exactly where it left
  off, and sessions can be serialized for later replay.
- **Layered memory** — short-term session buffer + long-term file-backed store with tag retrieval.
- **Skills** — load reusable, domain-specific instruction packs (markdown
  definitions in `skills/`) that augment the agent's system prompt with
  specialized workflows and best practices when relevant.
- **Self-improving planner** — task decomposition with reflection-driven replanning.
- **Retrieval-augmented generation** — offline chunking + vector search
  (bag-of-words by default, provider-backed embeddings when available) to ground
  answers in local documents.
- **Hierarchical multi-agent** — a parent agent routes work to independent child
  agents via auto-generated `delegate_to_*` tools, with parallel/sequential
  delegation and arbitrarily nested sub-agents.
- **Provider-agnostic self-evaluation** — score an answer against a reference
  with a dedicated eval harness, independent of the underlying LLM provider.
- **Sandboxed code execution** — run Python / shell in a local subprocess or an
  isolated [E2B](https://e2b.dev) sandbox; file tools transparently operate
  through the active backend so generated files are visible to the agent.
- **Tracing** — record every runtime transition, prompt, tool call and result
  into a hierarchical `AgentTrace` for auditing and debugging.
- **A2A protocol** — expose an agent as a remote A2A (Agent2Agent) agent and call
  other A2A agents as tools, with Agent Card based capability discovery.

## Installation

```bash
git clone https://github.com/lumichy/lumichy-agent.git
cd lumichy-agent
pip install -e .

# optional extras
pip install -e ".[e2b]"   # sandboxed Python execution via E2B
pip install -e ".[a2a]"   # serve / call agents over the A2A protocol
pip install -e ".[rag]"    # local vector-store RAG
pip install -e ".[mcp]"    # connect MCP servers
pip install -e ".[dev]"    # pytest for running the test suite

cp .env.example .env   # fill in your API keys
```

### Configuring `.env`

Copy the template and fill in the keys you need. Most are **optional** — the
agent runs with zero config if you only use the local `calculator` / file tools,
and you add keys only for the capabilities you actually turn on:

| Variable | When you need it |
| --- | --- |
| `DEFAULT_PROVIDER` | Selects the LLM backend: `"openai"` or `"anthropic"` (default `openai`). |
| `DEFAULT_MODEL` | The model name to use (e.g. `gpt-4o-mini`, `claude-3-5-sonnet-20240620`). Falls back to a provider default when omitted. |
| `DEFAULT_BASE_URL` | Base URL for an **OpenAI-compatible** endpoint — local models (llama.cpp / vLLM) or another compatible cloud. Leave empty to use the official API. |
| `OPENAI_API_KEY` | Required when `DEFAULT_PROVIDER=openai` (or a compatible endpoint). |
| `ANTHROPIC_API_KEY` | Required when `DEFAULT_PROVIDER=anthropic`. |
| `TAVILY_API_KEY` | Only for the `web_search` tool. The tool reports a clear error if unset, so the agent runs fine without it. |
| `E2B_API_KEY` | Only when you enable `Agent(code_execution="e2b")`. The key is read from the environment (never passed as an argument); the local `"local"` backend needs no key. |
| `JINA_API_KEY` | Only for **semantic** RAG / long-term memory via `JinaEmbedder`. The offline bag-of-words RAG path needs no key, so this is optional. |

A minimal `.env` for an OpenAI-based agent needs just two lines:

```bash
DEFAULT_PROVIDER=openai
OPENAI_API_KEY=sk-...
```

The framework auto-loads `.env` from the working directory; no manual env wiring
is required after that.

## Usage

### As a library

```python
from lumichy_agent import Agent, build_provider, ExecutionContext

provider = build_provider("openai")  # reads DEFAULT_PROVIDER / DEFAULT_MODEL from env
agent = Agent(provider, context=ExecutionContext(), use_planning=True)
result = agent.run("Plan a 3-day Tokyo itinerary")
print(result.output)
```

`build_provider` accepts `"openai"` or `"anthropic"`. Any OpenAI-compatible
endpoint works with the OpenAI provider by passing `base_url` (or the
`DEFAULT_BASE_URL` env var), so local models (llama.cpp / vLLM) and other
OpenAI-compatible clouds are supported out of the box:

```python
provider = build_provider("openai", model="local-model", base_url="http://localhost:8000/v1")
```

### Async usage

`Agent.arun()` mirrors `run()` but awaits the provider's native async client,
so multiple agents can run concurrently on a single event loop. Tool execution
is automatically offloaded to a worker thread.

```python
import asyncio
from lumichy_agent import Agent, build_provider, ExecutionContext

async def main():
    provider = build_provider("openai")
    agent = Agent(provider, context=ExecutionContext())
    results = await asyncio.gather(
        agent.arun("What is 7 * 6?"),
        agent.arun("List the current directory."),
    )
    for r in results:
        print(r.output)

asyncio.run(main())
```

Every `LlmProvider` exposes both `complete()` (sync) and `acomplete()` (async);
the base class provides a threaded fallback so even custom providers are
awaitable out of the box.

## Approval

Calls that can do harm stop and ask at the console (or go to your
`approval_callback`). The prompt shows the complete arguments.

| Asks first | Runs without asking |
| --- | --- |
| `write_file`, `execute_python`, `bash` | `calculator`, `web_search`, `remember` / `recall` / `forget`, `rag_search` |
| `read_file`, `list_directory`, `search_files` outside the working directory, or on files that may hold secrets (`.env`, `*.pem`, `*.key`, …) | the same tools inside the working directory |
| MCP tools | MCP tools listed in `autoApprove` |

```json
{"mcpServers": {"weather": {"command": "python", "args": ["server.py"], "autoApprove": ["weather"]}}}
```

## Sandboxed code execution

Enable code execution to give the agent `execute_python` and `bash` tools. They
run either locally (default) or inside an isolated E2B sandbox. The local
backend is not isolated: approved code runs with your own permissions. From the
CLI, use `lumichy-agent chat --code-execution local` (or `e2b`). The file tools
(`write_file`, `read_file`, `list_directory`, `search_files`) transparently use
the active backend, so files the agent generates are always visible to it —
even when running in the remote sandbox.

```python
from lumichy_agent import Agent, build_provider, ExecutionContext

provider = build_provider("openai")

# Local execution (default). No extra dependency.
agent = Agent(provider, code_execution="local")

# Isolated cloud sandbox. Requires `pip install ".[e2b]"` and an
# E2B_API_KEY in the environment. The key is read by the backend itself —
# you never pass it into the Agent.
agent = Agent(provider, code_execution="e2b")

result = agent.run("Write a script that prints the first 10 Fibonacci numbers, then run it.")
print(result.output)
```

## Hierarchical multi-agent orchestration

A parent agent is given a list of independent child agents (`sub_agents`). Each
child is a full `Agent` with its own context, memory, and tools. The parent
delegates work via auto-generated `delegate_to_<name>` tools; its LLM picks the
right specialist from each child's `description`. Multiple delegate calls in a
single turn run in parallel (async path / `execution_mode="parallel"`).

```python
from lumichy_agent import Agent, build_provider, ExecutionContext

provider = build_provider("openai")

researcher = Agent(
    provider,
    name="researcher",
    description="Web research and fact-finding; returns concise bullet points.",
    context=ExecutionContext(),
)
coder = Agent(
    provider,
    name="coder",
    description="Python implementation and bug fixes; returns code with explanation.",
    context=ExecutionContext(),
    code_execution="local",
)

orchestrator = Agent(
    provider,
    name="orchestrator",
    description="Routes tasks to the best sub-agent.",
    sub_agents=[researcher, coder],
    orchestrator=True,
    execution_mode="parallel",  # parallel | sequential | auto
    context=ExecutionContext(),
)

result = orchestrator.run(
    "Research the latest AI startups in Japan and also implement quicksort."
)
print(result.output)
```

Children are themselves `Agent` instances, so nesting (children with their own
`sub_agents`) works out of the box; `max_delegation_depth` bounds recursion.

## Tracing

Pass `trace=True` to record the full run into an `AgentTrace` keyed by a
`trace_id`, capturing every state transition, the system/user prompts, and each
tool call with its arguments and result. Delegated sub-agent runs are linked to
the parent via `parent_trace_id`, producing an auditable hierarchy.

```python
from lumichy_agent import Agent, build_provider, ExecutionContext

provider = build_provider("openai")
agent = Agent(provider, context=ExecutionContext(), trace=True)
result = agent.run("What files are in the current directory?")

trace = result.trace  # AgentTrace
print(trace.to_json(indent=2))           # full structured record
trace.save("last_run.json")             # or persist to disk
```

## A2A (Agent2Agent) protocol

`lumichy-agent` implements the A2A protocol so agents can talk to each other
over JSON-RPC. A local agent can be exposed as an A2A server, and a remote A2A
agent can be called as an ordinary tool.

### Serving an agent

```python
# server.py -- run it with: uvicorn server:app --port 8000
import os

from lumichy_agent import Agent, ExecutionContext, build_provider
from lumichy_agent.a2a import build_a2a_app

agent = Agent(build_provider("openai"), context=ExecutionContext(), name="my-agent",
              description="Answers questions about our docs.")
app = build_a2a_app(agent, base_url="http://localhost:8000/", api_keys=os.environ["A2A_API_KEY"])
```

Clients send the key as `Authorization: Bearer <key>`. Without `api_keys` the
server refuses to start, unless you pass `allow_unauthenticated=True`. Only the
Agent Card is public. Put the server behind HTTPS when it is reachable from
other machines, because the key is sent with every request.

Each conversation (`contextId`) has its own history. To send a follow-up, pass
the `contextId` of the returned task; without one a new conversation starts.
Who can see what depends on `api_keys`:

| `api_keys` | Separation |
| --- | --- |
| `"key"` | One key for everyone. Conversations have separate histories, but every client can list all tasks and shares the long-term memory. |
| `{"alice": "key1", "bob": "key2"}` | Each user sees only their own conversations and tasks, and has their own long-term memory. |

All conversations share the agent's working directory, RAG store and code
execution backend.

### Calling a remote agent as a tool

```python
import os

from lumichy_agent import Agent, ExecutionContext, build_provider, create_remote_tool
from lumichy_agent.remote import RemoteAgent

# The Agent Card is fetched to fill in the tool's description.
# In async code, use `await create_remote_tool_async(...)` instead.
create_remote_tool(RemoteAgent(name="docs", url="http://localhost:8000/", api_key=os.environ["A2A_API_KEY"]))

agent = Agent(build_provider("openai"), context=ExecutionContext())  # can now call remote_docs
```

Every call of the tool starts a new conversation on the remote agent.

For a concrete end-to-end example with two communicating agents, see
`examples/a2a_two_agents.py`.

## Hooks

Lifecycle hooks (PreToolUse / PostToolUse / Stop / UserPromptSubmit / …) run
external commands on events, following the Claude Code settings format. A blocked
PreToolUse hook prevents a tool from executing (the agent is told the call was
denied and must not claim success).

```python
agent = Agent(
    provider,
    context=ExecutionContext(),
    settings_path=".codebuddy/settings.json",  # or hooks_config={...}
)
```

## Project layout

```
lumichy-agent/
├── lumichy_agent/          # package source
│   ├── agent.py            # runtime state machine
│   ├── llm.py              # provider abstraction (OpenAI / Anthropic)
│   ├── planning.py         # planner + reflection
│   ├── context.py          # execution context + approval flow + tracing
│   ├── trace.py            # hierarchical run tracing
│   ├── orchestration.py    # hierarchical multi-agent delegation
│   ├── skills.py           # skill discovery
│   ├── transfer.py         # agent-to-agent delegation
│   ├── remote.py           # remote (A2A) agent client + tool wrapper
│   ├── a2a/                # A2A protocol: models, client, server
│   ├── rag.py              # chunking + vector search (offline / provider-backed)
│   ├── tools/              # registry + built-in + sandbox tools
│   ├── memory/             # session / long-term / optimizer
│   ├── workflows/          # sequential / parallel / loop / vote
│   ├── eval/               # self-evaluation harness
│   └── cli.py              # command-line entry point
├── examples/               # runnable examples
├── tests/                  # pytest suite
├── skills/                 # sample skill definitions
├── pyproject.toml
└── README.md
```

## Examples

The `examples/` directory contains runnable demos:

- `basic_usage.py`, `async_usage.py`, `event_handler_usage.py` — core runtime.
- `sandbox_usage.py` — local/E2B code execution.
- `orchestrator_usage.py` — hierarchical multi-agent delegation.
- `trace_usage.py` — capturing and inspecting run traces.
- `a2a_usage.py`, `a2a_two_agents.py` — serving and calling agents over A2A.
- `mcp_usage.py` — connecting MCP servers.
- `rag_usage.py`, `skill_usage.py`, `long_term_memory_usage.py` — memory & RAG.
- `approval_hook_usage.py` — approval callbacks and hooks.

## License

MIT — see [LICENSE](LICENSE).

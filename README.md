# lumichy-agent

A from-scratch autonomous agent built independently of other reference
implementations, sharing the same capability surface (tool use, RAG, memory,
planning, multi-agent workflows, self-evaluation) but with a distinct
architecture:

- **Event-driven runtime** — an explicit state machine
  (`THINK → ACT → OBSERVE → REFLECT → FINAL`) instead of a single ReAct loop.
- **Pluggable LLM providers** — OpenAI and Anthropic behind one `LlmProvider` interface.
- **Tool registry** — declarative `@tool` definitions with auto-generated JSON schemas and argument validation.
- **Layered memory** — short-term session buffer + long-term file-backed store with tag retrieval.
- **Self-improving planner** — task decomposition with reflection-driven replanning.
- **Built-in RAG**, multi-agent workflows, and a provider-agnostic self-evaluation harness.

## Installation

```bash
git clone https://github.com/lumichy/lumichy-agent.git
cd lumichy-agent
pip install -e .
cp .env.example .env   # fill in your API keys
```

## Usage

```bash
# One-shot question
lumichy-agent chat "Summarize README.md and list any TODO items"

# With planning + reflection loop
lumichy-agent chat "Research the top 3 vector databases and compare them" --plan

# Self-evaluate an answer against a reference
lumichy-agent eval "What is 2+2?" "4" "The sum is 4"

# Use the async runtime (native async LLM client, non-blocking tool execution)
lumichy-agent chat "Research the top 3 vector databases" --plan --async
```

### As a library

```python
from lumichy_agent import Agent, build_provider, ExecutionContext

provider = build_provider("openai")  # reads DEFAULT_PROVIDER / DEFAULT_MODEL from env
agent = Agent(provider, context=ExecutionContext(), use_planning=True)
result = agent.run("Plan a 3-day Tokyo itinerary")
print(result.output)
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

## Project layout

```
lumichy-agent/
├── lumichy_agent/          # package source
│   ├── agent.py            # runtime state machine
│   ├── llm.py              # provider abstraction (OpenAI / Anthropic)
│   ├── planning.py         # planner + reflection
│   ├── context.py          # execution context + approval flow
│   ├── skills.py           # skill discovery
│   ├── transfer.py         # agent-to-agent delegation
│   ├── remote.py           # remote (A2A) agent client
│   ├── rag.py              # offline vector store
│   ├── tools/              # registry + built-in tools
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

## License

MIT — see [LICENSE](LICENSE).

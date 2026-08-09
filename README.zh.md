# lumichy-agent

**构建不只是回答的代理 —— 它们会思考、行动、观察与反思。**

`lumichy-agent` 是一个可即插即用到单个 Python 项目中的自主代理框架，既能塑造成轻量的研究助手，也能扩展为一支并行工作的专业子代理团队。它不采用单一的 prompt-and-react 循环，而是运行一个显式的**事件驱动运行时**：代理会制定计划、调用工具、观察结果并决定是否调整方向 —— 从而能从错误中恢复，而非默默猜测。

值得一看的理由：

- **供应商无关**：无需改动代理代码，即可在 OpenAI、Anthropic，或任何 OpenAI 兼容端点（包含本地 llama.cpp / vLLM 模型）之间切换。
- **可观测**：每一次思考、工具调用与结果都被记录进层次化 trace，可回放、可审计。
- **从一到多可扩展**：单个代理专注某一任务，或由父编排器将工作分派给一整张子代理组织图。
- **安全执行代码**：生成的 Python 与 shell 在本地子进程或隔离的 E2B 沙箱中运行，代理创建的文件始终对其可见。

底层是一份小巧、易读、从零构建的代码库，没有需要与之搏斗的庞大框架。连接它们的是可插拔的供应商层：

- **事件驱动运行时** — 显式状态机（`THINK → ACT → OBSERVE → REFLECT → FINAL`），而非单一 ReAct 循环。
- **可插拔 LLM 供应商** — 由 OpenAI 与 Anthropic 背后支撑的单一 `LlmProvider` 接口，外加通过 `base_url` 接入的任意 OpenAI 兼容端点（例如经由 llama.cpp / vLLM 提供的本地模型，或开放 OpenAI 兼容 API 的云服务商）。
- **工具注册表** — 声明式 `@tool` 定义，自动生成 JSON Schema 并进行参数校验。
- **会话** — 恢复、分叉与快照对话；会话缓冲区保留逐轮历史，使代理能从上次中断处精确续接，且会话可序列化以便后续回放。
- **分层记忆** — 短期会话缓冲区＋带标签检索的长期文件存储。
- **技能** — 加载可复用的领域专用指令包（`skills/` 中的 Markdown 定义），在相关时以专门的工作流与最佳实践扩展代理的系统提示。
- **自我改进规划器** — 带反思驱动重规划的任务分解。
- **检索增强生成 (RAG)** — 离线分块＋向量检索（默认 bag-of-words，可用时启用供应商提供的嵌入），将回答锚定在本地文档上。
- **分层多代理** — 父代理通过自动生成的 `delegate_to_*` 工具将工作路由给独立的子代理，支持并行／串行分派与任意层级的嵌套。
- **供应商无关的自我评估** — 用专门的评估工具针对参考答案打分，与底层 LLM 供应商无关。
- **沙箱代码执行** — 在本地子进程或隔离的 [E2B](https://e2b.dev) 沙箱中运行 Python / shell；文件工具透过当前后端透明运作，因此代理生成的文件始终可见。
- **追踪** — 将每次运行时转换、提示、工具调用与结果记录进层次化 `AgentTrace`，便于审计与调试。
- **A2A 协议** — 将代理作为远程 A2A (Agent2Agent) 代理对外暴露，并把其他 A2A 代理作为工具调用，支持基于 Agent Card 的能力发现。

## 安装

```bash
git clone https://github.com/lumichy/lumichy-agent.git
cd lumichy-agent
pip install -e .

# 可选 extras
pip install -e ".[e2b]"   # 经由 E2B 的沙箱 Python 执行
pip install -e ".[a2a]"   # 经由 A2A 协议对外提供／调用代理
pip install -e ".[rag]"    # 本地向量库 RAG
pip install -e ".[mcp]"    # 连接 MCP 服务器
pip install -e ".[dev]"    # 运行 pytest 测试套件

cp .env.example .env   # 填写你的 API 密钥
```

### 配置 `.env`

复制模板并填入所需密钥。多数均为**可选** —— 若仅使用本地 `calculator` / 文件工具，零配置即可运行，只为实际启用的能力添加密钥：

| 变量 | 需要的场景 |
| --- | --- |
| `DEFAULT_PROVIDER` | 选择 LLM 后端：`"openai"` 或 `"anthropic"`（默认 `openai`）。 |
| `DEFAULT_MODEL` | 使用的模型名（如 `gpt-4o-mini`、`claude-3-5-sonnet-20240620`）。省略时回退到供应商默认值。 |
| `DEFAULT_BASE_URL` | **OpenAI 兼容**端点的基础 URL —— 本地模型（llama.cpp / vLLM）或其他兼容云。留空则使用官方 API。 |
| `OPENAI_API_KEY` | `DEFAULT_PROVIDER=openai`（或兼容端点）时需要。 |
| `ANTHROPIC_API_KEY` | `DEFAULT_PROVIDER=anthropic` 时需要。 |
| `TAVILY_API_KEY` | 仅用于 `web_search` 工具。未设置时工具会给出清晰报错，代理仍可正常运行。 |
| `E2B_API_KEY` | 仅当启用 `Agent(code_execution="e2b")` 时。密钥从环境读取（绝不作为参数传入）；本地 `"local"` 后端无需密钥。 |
| `JINA_API_KEY` | 仅用于 `JinaEmbedder` 提供的**语义** RAG / 长期记忆。离线 bag-of-words RAG 路径无需密钥，故为可选。 |

基于 OpenAI 的代理所需的最小 `.env` 仅两行：

```bash
DEFAULT_PROVIDER=openai
OPENAI_API_KEY=sk-...
```

框架会自动从工作目录加载 `.env`，之后无需手动配置环境变量。

## 用法

### 作为库使用

```python
from lumichy_agent import Agent, build_provider, ExecutionContext

provider = build_provider("openai")  # 从环境读取 DEFAULT_PROVIDER / DEFAULT_MODEL
agent = Agent(provider, context=ExecutionContext(), use_planning=True)
result = agent.run("Plan a 3-day Tokyo itinerary")
print(result.output)
```

`build_provider` 接受 `"openai"` 或 `"anthropic"`。任意 OpenAI 兼容端点可通过传入 `base_url`（或 `DEFAULT_BASE_URL` 环境变量）配合 OpenAI 供应商使用，因此本地模型（llama.cpp / vLLM）及其他 OpenAI 兼容云皆可开箱即用：

```python
provider = build_provider("openai", model="local-model", base_url="http://localhost:8000/v1")
```

### 异步用法

`Agent.arun()` 与 `run()` 类似，但会等待供应商的原生异步客户端，从而可在单一事件循环上并发运行多个代理。工具执行会自动卸载到工作线程。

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

每个 `LlmProvider` 都同时暴露 `complete()`（同步）与 `acomplete()`（异步）；基类提供线程化回退，因此即便自定义供应商也能直接 `await`。

## 沙箱代码执行

启用代码执行后，代理会获得 `execute_python` 与 `bash` 工具。它们在本地（默认）或隔离的 E2B 沙箱中运行。文件工具（`write_file`、`read_file`、`list_directory`、`search_files`）透明地使用当前后端，因此即便在远程沙箱中，代理生成的文件也始终可见。

```python
from lumichy_agent import Agent, build_provider, ExecutionContext

provider = build_provider("openai")

# 本地执行（默认）。无额外依赖。
agent = Agent(provider, code_execution="local")

# 隔离的云沙箱。需要 `pip install ".[e2b]"` 以及环境中的
# E2B_API_KEY。密钥由后端自身读取 —— 绝不需传入 Agent。
agent = Agent(provider, code_execution="e2b")

result = agent.run("Write a script that prints the first 10 Fibonacci numbers, then run it.")
print(result.output)
```

## 分层多代理编排

父代理会得到一组独立的子代理列表（`sub_agents`）。每个子代理都是拥有自身上下文、记忆与工具的完整 `Agent`。父代理通过自动生成的 `delegate_to_<name>` 工具委派工作；其父代理的 LLM 依据每个子的 `description` 挑选合适的专家。单轮内的多次委派调用会并行执行（异步路径 / `execution_mode="parallel"`）。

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

子代理本身即 `Agent` 实例，因此嵌套（子代理拥有自己的 `sub_agents`）开箱即用；`max_delegation_depth` 用于限制递归深度。

## 追踪

传入 `trace=True` 可将整次运行记录进以 `trace_id` 为键的 `AgentTrace`，捕捉每次状态转换、系统／用户提示，以及每次工具调用的参数与结果。被委派的子代理运行通过 `parent_trace_id` 与父代理关联，形成可审计的层级。

```python
from lumichy_agent import Agent, build_provider, ExecutionContext

provider = build_provider("openai")
agent = Agent(provider, context=ExecutionContext(), trace=True)
result = agent.run("What files are in the current directory?")

trace = result.trace  # AgentTrace
print(trace.to_json(indent=2))           # 完整的结构化记录
trace.save("last_run.json")             # 或持久化到磁盘
```

## A2A（Agent2Agent）协议

`lumichy-agent` 实现了 A2A 协议，使代理可经由 JSON-RPC 彼此通信。本地代理可作为 A2A 服务器对外提供，远程 A2A 代理可作为普通工具被调用。

### 对外提供代理

```python
from lumichy_agent.a2a import build_a2a_app
from lumichy_agent import Agent, build_provider, ExecutionContext

agent = Agent(build_provider("openai"), context=ExecutionContext())
app = build_a2a_app(agent, host="0.0.0.0", port=8000, agent_card_name="my-agent")
# app 是一个 FastAPI 应用 —— 可用 `uvicorn` 或你喜欢的 ASGI 服务器运行。
```

### 把远程代理当工具调用

```python
from lumichy_agent import Agent, build_provider, ExecutionContext
from lumichy_agent.remote import RemoteAgent, create_remote_tool, create_remote_tool_async

provider = build_provider("openai")

# 指向远程 A2A 代理的基础 URL。其 Agent Card 会被拉取，
# 自动填充工具的名称／描述。
remote = RemoteAgent(url="http://localhost:8000")
tool = create_remote_tool_async(remote)   # 异步注册
agent = Agent(
    provider,
    context=ExecutionContext(),
    sub_agents=[remote.as_agent()],  # 或直接经注册表添加该工具
)
```

两个代理通信的具体端到端示例，请参见 `examples/a2a_two_agents.py`。

## 钩子

生命周期钩子（PreToolUse / PostToolUse / Stop / UserPromptSubmit / …）遵循 Claude Code 的设置格式，在事件发生时运行外部命令。被拦截的 PreToolUse 钩子会阻止工具执行（代理会被告知调用被拒绝，且不得声称执行成功）。

```python
agent = Agent(
    provider,
    context=ExecutionContext(),
    settings_path=".codebuddy/settings.json",  # 或 hooks_config={...}
)
```

## 项目结构

```
lumichy-agent/
├── lumichy_agent/          # 包源码
│   ├── agent.py            # 运行时状态机
│   ├── llm.py              # 供应商抽象 (OpenAI / Anthropic)
│   ├── planning.py         # 规划器＋反思
│   ├── context.py          # 执行上下文＋审批流程＋追踪
│   ├── trace.py            # 分层运行追踪
│   ├── orchestration.py    # 分层多代理委派
│   ├── skills.py           # 技能发现
│   ├── transfer.py         # 代理间委派
│   ├── remote.py           # 远程 (A2A) 代理客户端＋工具封装
│   ├── a2a/                # A2A 协议: 模型、客户端、服务器
│   ├── rag.py              # 分块＋向量检索 (离线 / 供应商支撑)
│   ├── tools/              # 注册表＋内置＋沙箱工具
│   ├── memory/             # 会话 / 长期 / 优化器
│   ├── workflows/          # 串行 / 并行 / 循环 / 投票
│   ├── eval/               # 自我评估工具
│   └── cli.py              # 命令行入口
├── examples/               # 可运行示例
├── tests/                  # pytest 套件
├── skills/                 # 示例技能定义
├── pyproject.toml
└── README.md
```

## 示例

`examples/` 目录包含可运行演示：

- `basic_usage.py`, `async_usage.py`, `event_handler_usage.py` — 核心运行时。
- `sandbox_usage.py` — 本地／E2B 代码执行。
- `orchestrator_usage.py` — 分层多代理委派。
- `trace_usage.py` — 捕获与查看运行追踪。
- `a2a_usage.py`, `a2a_two_agents.py` — 经由 A2A 提供与调用代理。
- `mcp_usage.py` — 连接 MCP 服务器。
- `rag_usage.py`, `skill_usage.py`, `long_term_memory_usage.py` — 记忆与 RAG。
- `approval_hook_usage.py` — 审批回调与钩子。

## 许可证

MIT — 参见 [LICENSE](LICENSE)。

# lumichy-agent

**答えるだけでなく、考え、行動し、観察し、振り返るエージェントを構築する。**

`lumichy-agent` は、単一の Python プロジェクトにそのまま組み込める自律エージェント向けフレームワークです。手軽なリサーチ・アシスタントから、並列で動く専門サブエージェント群まで、自由に作れます。単一の prompt-and-react ループではなく、エージェントが計画し、ツールを呼び、結果を観察し、軌道修正するかを判断する明示的な**イベント駆動ランタイム**を採用しているため、当てずっぽうではなく失敗から回復できます。

注目すべきポイント：

- **プロバイダ非依存**: OpenAI、Anthropic、あるいは任意の OpenAI 互換エンドポイント（ローカルの llama.cpp / vLLM モデルを含む）を、エージェントのコードを変えずに切り替えられます。
- **観測可能**: すべての思考・ツール呼び出し・結果が階層的なトレースに記録され、再生・監査できます。
- **1 体から多数へスケール**: 単一のタスク向けエージェントにも、子エージェント群をまとめる親オーケストレーターにもなります。
- **安全なコード実行**: 生成した Python / シェルはローカル subprocess または分離された E2B サンドボックスで実行され、エージェントが生成したファイルは常に参照できます。

内部は小さく読みやすいコードベースで、スクラッチで構築されており、戦う必要のある巨大なフレームワークはありません。それらをつなぐのがプラガブルなプロバイダ層です：

- **イベント駆動ランタイム** — 単一の ReAct ループではなく、明示的なステートマシン（`THINK → ACT → OBSERVE → REFLECT → FINAL`）。
- **プラガブルな LLM プロバイダ** — OpenAI と Anthropic を背後で支える単一の `LlmProvider` インターフェースに加え、`base_url` 経由の任意の OpenAI 互換エンドポイント（llama.cpp / vLLM で提供するローカルモデルや、OpenAI 互換 API を公開するクラウド等）。
- **ツールレジストリ** — 宣言的な `@tool` 定義と、自動生成される JSON スキーマおよび引数検証。
- **セッション** — 会話の再開・フォーク・スナップショット。セッションバッファがターンごとの履歴を保持するため、エージェントはちょうど中断したところから再開でき、セッションはシリアライズして後で再生可能。
- **階層型メモリ** — 短期セッションバッファ＋タグ検索付きの長期ファイル保存ストア。
- **スキル** — 再利用可能なドメイン特化の指示パック（`skills/` 内の Markdown 定義）を読み込み、必要に応じてエージェントのシステムプロンプトを専門的なワークフローとベストプラクティスで拡張する。
- **自己改善プランナー** — リフレクション駆動の再計画を伴うタスク分解。
- **検索拡張生成 (RAG)** — オフラインのチャンク分割＋ベクトル検索（デフォルトは bag-of-words、利用可能ならプロバイダ裏付けの埋め込み）で、回答をローカル文書に根拠付け。
- **階層型マルチエージェント** — 親エージェントが、自動生成される `delegate_to_*` ツール経由で独立した子エージェントに作業を振り分け、並列／逐次の委譲と任意のネストが可能。
- **プロバイダ非依存の自己評価** — 基盤となる LLM プロバイダから独立した専用評価ハーネスで、参照回答に対するスコアを付ける。
- **サンドボックスでのコード実行** — ローカル subprocess または分離された [E2B](https://e2b.dev) サンドボックスで Python / シェルを実行。ファイルツールはアクティブなバックエンドを通して透過的に動作するため、生成ファイルがエージェントから常に見える。
- **トレース** — すべてのランタイム遷移・プロンプト・ツール呼び出し・結果を、監査・デバッグ用の階層的な `AgentTrace` に記録。
- **A2A プロトコル** — エージェントをリモートの A2A (Agent2Agent) エージェントとして公開し、他の A2A エージェントをツールとして呼び出す。Agent Card による能力発見に対応。

## インストール

```bash
git clone https://github.com/lumichy/lumichy-agent.git
cd lumichy-agent
pip install -e .

# オプションの extras
pip install -e ".[e2b]"   # E2B 経由のサンドボックス Python 実行
pip install -e ".[a2a]"   # A2A プロトコルでエージェントを公開／呼び出し
pip install -e ".[rag]"    # ローカルベクトルストア RAG
pip install -e ".[mcp]"    # MCP サーバーへの接続
pip install -e ".[dev]"    # pytest によるテストスイート実行

cp .env.example .env   # API キーを記入
```

### `.env` の設定

テンプレートをコピーし、必要なキーを記入します。ほとんどは**オプション**です。ローカルの `calculator` / ファイルツールだけを使う場合はゼロ設定で動き、実際に有効にする機能のキーだけを追加します：

| 変数 | 必要になる場面 |
| --- | --- |
| `DEFAULT_PROVIDER` | LLM バックエンドの選択：`"openai"` または `"anthropic"`（既定 `openai`）。 |
| `DEFAULT_MODEL` | 使用するモデル名（例：`gpt-4o-mini`、`claude-3-5-sonnet-20240620`）。省略時はプロバイダ既定にフォールバック。 |
| `DEFAULT_BASE_URL` | **OpenAI 互換**エンドポイントのベース URL — ローカルモデル（llama.cpp / vLLM）や他の互換クラウド。空欄の場合は公式 API を使用。 |
| `OPENAI_API_KEY` | `DEFAULT_PROVIDER=openai`（または互換エンドポイント）の場合に必要。 |
| `ANTHROPIC_API_KEY` | `DEFAULT_PROVIDER=anthropic` の場合に必要。 |
| `TAVILY_API_KEY` | `web_search` ツールのみ。未設定でもツールは明確なエラーを出すため、エージェントは問題なく動作。 |
| `E2B_API_KEY` | `Agent(code_execution="e2b")` を有効にする場合のみ。キーは環境から読まれ（引数で渡すことはない）、ローカル `"local"` バックエンドは不要。 |
| `JINA_API_KEY` | `JinaEmbedder` による**意味的** RAG / 長期メモリのみ。オフラインの bag-of-words RAG 経路はキー不要のためオプション。 |

OpenAI ベースのエージェントに必要な最小の `.env` は 2 行だけです：

```bash
DEFAULT_PROVIDER=openai
OPENAI_API_KEY=sk-...
```

フレームワークは作業ディレクトリから `.env` を自動読み込みするため、それ以降の手動の環境設定は不要です。

## 使い方

### ライブラリとして

```python
from lumichy_agent import Agent, build_provider, ExecutionContext

provider = build_provider("openai")  # DEFAULT_PROVIDER / DEFAULT_MODEL を環境から読む
agent = Agent(provider, context=ExecutionContext(), use_planning=True)
result = agent.run("Plan a 3-day Tokyo itinerary")
print(result.output)
```

`build_provider` は `"openai"` または `"anthropic"` を受け取ります。任意の OpenAI 互換エンドポイントは、`base_url`（または `DEFAULT_BASE_URL` 環境変数）を渡すことで OpenAI プロバイダで動作するため、ローカルモデル（llama.cpp / vLLM）や他の OpenAI 互換クラウドがそのまま利用できます：

```python
provider = build_provider("openai", model="local-model", base_url="http://localhost:8000/v1")
```

### 非同期の使い方

`Agent.arun()` は `run()` と同様ですが、プロバイダのネイティブ非同期クライアントを待機するため、複数のエージェントを単一のイベントループ上で並行実行できます。ツール実行は自動的にワーカースレッドにオフロードされます。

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

すべての `LlmProvider` は `complete()`（同期）と `acomplete()`（非同期）の両方を公開しており、基底クラスがスレッド化されたフォールバックを提供するため、カスタムプロバイダもそのまま `await` 可能です。

## サンドボックスでのコード実行

コード実行を有効にすると、エージェントに `execute_python` と `bash` ツールが与えられます。これらはローカル（既定）または分離された E2B サンドボックス内で実行されます。ファイルツール（`write_file`、`read_file`、`list_directory`、`search_files`）はアクティブなバックエンドを透過的に使用するため、エージェントが生成したファイルはリモートサンドボックス上でも常に見えます。

```python
from lumichy_agent import Agent, build_provider, ExecutionContext

provider = build_provider("openai")

# ローカル実行（既定）。追加依存なし。
agent = Agent(provider, code_execution="local")

# 分離されたクラウドサンドボックス。`pip install ".[e2b]"` と環境変数
# E2B_API_KEY が必要。キーはバックエンド自身が読むため、Agent に渡すことはない。
agent = Agent(provider, code_execution="e2b")

result = agent.run("Write a script that prints the first 10 Fibonacci numbers, then run it.")
print(result.output)
```

## 階層型マルチエージェント・オーケストレーション

親エージェントには独立した子エージェントのリスト（`sub_agents`）が与えられます。各子は自身のコンテキスト・メモリ・ツールを持つ完全な `Agent` です。親は自動生成される `delegate_to_<name>` ツール経由で作業を委譲し、親の LLM が各子の `description` から適切な専門家を選びます。1 ターン内の複数の委譲呼び出しは並列に実行されます（非同期パス / `execution_mode="parallel"`）。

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

子はそれ自体が `Agent` インスタンスであるため、ネスト（自身の `sub_agents` を持つ子）がそのまま動き、`max_delegation_depth` で再帰を制限します。

## トレース

`trace=True` を渡すと、実行全体が `trace_id` をキーとする `AgentTrace` に記録され、すべての状態遷移・システム／ユーザープロンプト・各ツール呼び出しの引数と結果を捕捉します。委譲された子エージェントの実行は `parent_trace_id` で親に紐付き、監査可能な階層ができます。

```python
from lumichy_agent import Agent, build_provider, ExecutionContext

provider = build_provider("openai")
agent = Agent(provider, context=ExecutionContext(), trace=True)
result = agent.run("What files are in the current directory?")

trace = result.trace  # AgentTrace
print(trace.to_json(indent=2))           # 完全な構造化レコード
trace.save("last_run.json")             # またはディスクに保存
```

## A2A (Agent2Agent) プロトコル

`lumichy-agent` は A2A プロトコルを実装しており、エージェント同士が JSON-RPC 経由で通信できます。ローカルエージェントを A2A サーバーとして公開でき、リモートの A2A エージェントを通常のツールとして呼び出せます。

### エージェントの公開

```python
from lumichy_agent.a2a import build_a2a_app
from lumichy_agent import Agent, build_provider, ExecutionContext

agent = Agent(build_provider("openai"), context=ExecutionContext())
app = build_a2a_app(agent, host="0.0.0.0", port=8000, agent_card_name="my-agent")
# app は FastAPI アプリ — `uvicorn` や任意の ASGI サーバーで実行。
```

### リモートエージェントをツールとして呼び出す

```python
from lumichy_agent import Agent, build_provider, ExecutionContext
from lumichy_agent.remote import RemoteAgent, create_remote_tool, create_remote_tool_async

provider = build_provider("openai")

# リモート A2A エージェントのベース URL を指定。Agent Card が取得され、
# ツールの名前／説明が自動的に設定される。
remote = RemoteAgent(url="http://localhost:8000")
tool = create_remote_tool_async(remote)   # 非同期登録
agent = Agent(
    provider,
    context=ExecutionContext(),
    sub_agents=[remote.as_agent()],  # またはレジストリ経由で直接ツールを追加
)
```

2 体のエージェントが通信する具体的なエンドツーエンド例は `examples/a2a_two_agents.py` を参照してください。

## フック

ライフサイクルフック（PreToolUse / PostToolUse / Stop / UserPromptSubmit / …）は、Claude Code の設定フォーマットに従い、イベント時に外部コマンドを実行します。ブロックされた PreToolUse フックはツールの実行を防ぎます（エージェントには呼び出しが拒否されたと伝えられ、成功したと主張してはいけません）。

```python
agent = Agent(
    provider,
    context=ExecutionContext(),
    settings_path=".codebuddy/settings.json",  # または hooks_config={...}
)
```

## プロジェクト構成

```
lumichy-agent/
├── lumichy_agent/          # パッケージ本体
│   ├── agent.py            # ランタイムのステートマシン
│   ├── llm.py              # プロバイダ抽象化 (OpenAI / Anthropic)
│   ├── planning.py         # プランナー＋リフレクション
│   ├── context.py          # 実行コンテキスト＋承認フロー＋トレース
│   ├── trace.py            # 階層型実行トレース
│   ├── orchestration.py    # 階層型マルチエージェント委譲
│   ├── skills.py           # スキル発見
│   ├── transfer.py         # エージェント間委譲
│   ├── remote.py           # リモート (A2A) エージェントクライアント＋ツールラッパー
│   ├── a2a/                # A2A プロトコル: モデル、クライアント、サーバー
│   ├── rag.py              # チャンク分割＋ベクトル検索 (オフライン / プロバイダ裏付け)
│   ├── tools/              # レジストリ＋組み込み＋サンドボックスツール
│   ├── memory/             # セッション / 長期 / オプティマイザー
│   ├── workflows/          # 逐次 / 並列 / ループ / 投票
│   ├── eval/               # 自己評価ハーネス
│   └── cli.py              # コマンドライン入口
├── examples/               # 実行可能なサンプル
├── tests/                  # pytest スイート
├── skills/                 # サンプルスキル定義
├── pyproject.toml
└── README.md
```

## サンプル

`examples/` ディレクトリには実行可能なデモが含まれています：

- `basic_usage.py`, `async_usage.py`, `event_handler_usage.py` — コアランタイム。
- `sandbox_usage.py` — ローカル／E2B コード実行。
- `orchestrator_usage.py` — 階層型マルチエージェント委譲。
- `trace_usage.py` — 実行トレースの取得と確認。
- `a2a_usage.py`, `a2a_two_agents.py` — A2A を通じたエージェントの公開と呼び出し。
- `mcp_usage.py` — MCP サーバーへの接続。
- `rag_usage.py`, `skill_usage.py`, `long_term_memory_usage.py` — メモリと RAG。
- `approval_hook_usage.py` — 承認コールバックとフック。

## ライセンス

MIT — [LICENSE](LICENSE) を参照。

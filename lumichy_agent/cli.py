"""Command-line entry point for lumichy-agent.

Usage:
    lumichy-agent chat                            # interactive chat (keeps the conversation)
    lumichy-agent chat --session <id>             # continue an earlier chat
    lumichy-agent chat "your question"            # one-shot run
    lumichy-agent chat "your question" -i         # ask, then stay in the chat
    lumichy-agent chat --code-execution local     # let the agent run code on this PC
    lumichy-agent chat "..." --plan               # enable planning + reflection
    lumichy-agent eval question answer reference  # self-evaluate an answer
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import uuid

from dotenv import load_dotenv

from . import Agent, ChromaStore, ExecutionContext, JinaEmbedder, build_provider
from . import tools  # noqa: F401  ensure registry import
from .memory import LongTermMemory
from .skills import discover_skills
from .eval import EvalCase, evaluate


def _provider():
    load_dotenv()
    provider_name = os.environ.get("DEFAULT_PROVIDER", "openai")
    model = os.environ.get("DEFAULT_MODEL")
    return build_provider(provider_name, model)


def _print_event(ev) -> None:
    """Print tool results and plans as they happen (registered as an event handler).

    Printing them only after the run left the terminal silent for minutes
    apart from approval prompts.
    """
    if ev.kind == "tool_result":
        name = ev.data.get("tool") or ev.data.get("name")
        output = " ".join(str(ev.data.get("output")).split())
        print(f"  [tool] {name}: {output[:120]}", flush=True)
    elif ev.kind == "plan":
        print(f"  [plan]\n{ev.data.get('plan')}", flush=True)


def _build_rag_store(args: argparse.Namespace):
    """Construct a ChromaStore from CLI flags, or None if not requested."""
    if not args.rag_index:
        return None
    try:
        embedder = JinaEmbedder()
    except ValueError as e:
        print(f"[rag] error: {e}. Set JINA_API_KEY to use --rag-index.")
        return None
    return ChromaStore(embedder=embedder, persist_directory=args.rag_index)


def cmd_chat(args: argparse.Namespace) -> None:
    provider = _provider()
    long_term = LongTermMemory(path=os.path.join(os.getcwd(), ".lumichy_memory.json"))
    rag_store = _build_rag_store(args)
    skills_dir = args.skills_dir or os.path.join(os.getcwd(), "skills")
    # Hand the skills directory to the Agent. It loads the catalog (name +
    # description + triggers) at init and, during run(), uses the LLM to pick
    # the relevant skills and disclose only their bodies (Progressive Disclosure).
    catalog = discover_skills(skills_dir)
    if catalog:
        print(f"[skills] loaded catalog: {len(catalog)} skill(s) from {skills_dir}")

    code_execution = args.code_execution or os.environ.get("DEFAULT_CODE_EXECUTION") or None
    if code_execution not in (None, "local", "e2b"):
        sys.exit(f"DEFAULT_CODE_EXECUTION must be 'local' or 'e2b', not {code_execution!r}")
    if code_execution == "local":
        print("[code execution] local: approved code runs on this PC with your permissions")

    def make_agent(session_id):
        agent = Agent(
            provider,
            context=ExecutionContext(),
            use_planning=args.plan,
            skills_dir=skills_dir if catalog else None,
            long_term=long_term,
            rag_store=rag_store,
            verbose=args.verbose,
            mcp_config=args.mcp_config,
            session_id=session_id,
            code_execution=code_execution,
        )
        agent.ctx.event_handlers.append(_print_event)
        return agent

    if args.message is None or args.interactive:
        _chat_loop(make_agent, args)
        return

    agent = make_agent(args.session)
    if agent.session_id:
        print(f"[session: {agent.session_id}]")
    print(f"\nlumichy-agent> {args.message}\n")
    if args.async_mode:
        result = asyncio.run(agent.arun(args.message))
    else:
        result = agent.run(args.message)
    print(f"\nAnswer: {result.output}\n")
    print(f"(tool calls: {result.tool_calls}, tokens: {result.tokens_used})")


_CHAT_HELP = """\
  /new    start a new conversation (forget this one)
  /help   show this help
  /exit   leave the chat (also Ctrl+Z Enter on Windows, Ctrl+D elsewhere)
  \"""     start and end a message of several lines (e.g. to paste an error log)
  Ctrl+C  stop the current answer; the chat goes on
  Anything else, including other /commands such as /fix, is sent to the agent."""


def _read_message() -> str:
    """Read one user message. Raises EOFError when the input ends."""
    text = input("\nyou> ").strip()
    if not text.startswith('"""'):
        return text
    lines = [text[3:]]
    while not lines[-1].rstrip().endswith('"""'):
        lines.append(input("... "))
    lines[-1] = lines[-1].rstrip()[:-3]
    return "\n".join(lines).strip()


def _run_async(loop: asyncio.AbstractEventLoop, coro):
    """Run ``coro`` on ``loop``; on Ctrl+C cancel it so it does not resume in the next turn."""
    task = loop.create_task(coro)
    try:
        return loop.run_until_complete(task)
    except KeyboardInterrupt:
        task.cancel()
        loop.run_until_complete(asyncio.gather(task, return_exceptions=True))
        raise


def _on_loop_error(loop: asyncio.AbstractEventLoop, context: dict) -> None:
    """Drop the traceback asyncio prints when a server closed an idle connection.

    While the user types, the server closes the unused keep-alive connection.
    On Windows asyncio then fails to shut that socket down and prints
    ConnectionResetError, although the client simply opens a new connection.
    Only errors inside loop callbacks get here; a failed request still raises.
    """
    if not isinstance(context.get("exception"), ConnectionResetError):
        loop.default_exception_handler(context)


def _chat_loop(make_agent, args: argparse.Namespace) -> None:
    """Interactive chat: one agent, one session, many turns.

    A session id is always set, so the conversation can be continued later with
    --session and an LLM router sees every turn as the same conversation.
    """
    # Always async, whatever --async says: on Windows a blocking HTTP call only
    # notices Ctrl+C once the reply has arrived. One event loop for the whole
    # chat, because the client's connections are bound to the loop they were
    # opened on.
    loop = asyncio.new_event_loop()
    loop.set_exception_handler(_on_loop_error)
    agent = make_agent(args.session or uuid.uuid4().hex[:12])
    restored = len(agent.session.messages())
    print(f"[session: {agent.session_id}]" + (f" continuing ({restored} messages)" if restored else ""))
    print("Type a message, or /help. /exit to leave.")
    pending = args.message
    started = False  # a turn was run in this session, so there is something to resume
    try:
        while True:
            if pending is not None:
                text, pending = pending, None
                print(f"\nyou> {text}")
            else:
                try:
                    text = _read_message()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
            if not text:
                continue
            if text in ("/exit", "/quit"):
                break
            if text == "/help":
                print(_CHAT_HELP)
                continue
            if text == "/new":
                agent = make_agent(uuid.uuid4().hex[:12])
                started = False
                print(f"[session: {agent.session_id}] new conversation")
                continue
            started = True
            try:
                result = _run_async(loop, agent.arun(text))
            except KeyboardInterrupt:
                agent.close_interrupted_turn("interrupted by the user")
                print("\n[stopped]")
                continue
            except Exception as e:  # noqa: BLE001 - one failed turn must not end the chat
                agent.close_interrupted_turn("the run failed")
                print(f"\n[error] {type(e).__name__}: {e}")
                continue
            print(f"\nagent> {result.output}")
            print(f"(tool calls: {result.tool_calls}, tokens: {result.tokens_used})")
    finally:
        loop.close()
    if started or restored:
        print(f"To continue: lumichy-agent chat --session {agent.session_id}")


def cmd_eval(args: argparse.Namespace) -> None:
    provider = _provider()
    case = EvalCase(question=args.question, reference=args.reference or None)
    score = evaluate(provider, case, args.answer)
    print(f"Score: {score.score:.2f}")
    print(f"Rationale: {score.rationale}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="lumichy-agent", description="lumichy-agent autonomous agent CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_chat = sub.add_parser("chat", help="Chat with the agent, or run it on one message")
    p_chat.add_argument("message", nargs="?", default=None, help="omit to start an interactive chat")
    p_chat.add_argument("-i", "--interactive", action="store_true", help="stay in the chat after answering MESSAGE")
    p_chat.add_argument("--plan", action="store_true", help="enable planning + reflection")
    p_chat.add_argument("--async", dest="async_mode", action="store_true", help="use async LLM calls (an interactive chat always does)")
    p_chat.add_argument("--verbose", action="store_true", help="log the agent's internal steps")
    p_chat.add_argument("--mcp-config", default=None, help="path to mcp.json; connect & register MCP tools")
    p_chat.add_argument("--session", default=None, help="session id to resume (omit to start a new one)")
    p_chat.add_argument("--rag-index", default=None, help="path to a chromadb index directory (enables rag_search)")
    p_chat.add_argument("--skills-dir", default=None, help="directory of skill .md files (default: ./skills)")
    p_chat.add_argument("--code-execution", choices=["local", "e2b"], default=None,
                        help="let the agent run code (each run needs your approval): 'local' on this PC, "
                             "'e2b' in a cloud sandbox (default: DEFAULT_CODE_EXECUTION, or off)")
    p_chat.set_defaults(func=cmd_chat)

    p_eval = sub.add_parser("eval", help="Self-evaluate an answer")
    p_eval.add_argument("question")
    p_eval.add_argument("answer")
    p_eval.add_argument("reference", nargs="?", default="")
    p_eval.set_defaults(func=cmd_eval)

    args = parser.parse_args()
    try:
        args.func(args)
    except KeyboardInterrupt:
        sys.exit(1)


if __name__ == "__main__":
    main()

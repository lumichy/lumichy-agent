"""Command-line entry point for lumichy-agent.

Usage:
    lumichy-agent chat "your question"            # one-shot run
    lumichy-agent chat "..." --plan               # enable planning + reflection
    lumichy-agent eval question answer reference  # self-evaluate an answer
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys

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

    agent = Agent(
        provider,
        context=ExecutionContext(),
        use_planning=args.plan,
        skills_dir=skills_dir if catalog else None,
        long_term=long_term,
        rag_store=rag_store,
        verbose=args.verbose,
        mcp_config=args.mcp_config,
        session_id=args.session,
    )
    agent.ctx.event_handlers.append(_print_event)
    if agent.session_id:
        print(f"[session: {agent.session_id}]")
    print(f"\nlumichy-agent> {args.message}\n")
    if args.async_mode:
        result = asyncio.run(agent.arun(args.message))
    else:
        result = agent.run(args.message)
    print(f"\nAnswer: {result.output}\n")
    print(f"(tool calls: {result.tool_calls}, tokens: {result.tokens_used})")


def cmd_eval(args: argparse.Namespace) -> None:
    provider = _provider()
    case = EvalCase(question=args.question, reference=args.reference or None)
    score = evaluate(provider, case, args.answer)
    print(f"Score: {score.score:.2f}")
    print(f"Rationale: {score.rationale}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="lumichy-agent", description="lumichy-agent autonomous agent CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_chat = sub.add_parser("chat", help="Run the agent on a message")
    p_chat.add_argument("message")
    p_chat.add_argument("--plan", action="store_true", help="enable planning + reflection")
    p_chat.add_argument("--async", dest="async_mode", action="store_true", help="use async LLM calls")
    p_chat.add_argument("--verbose", action="store_true", help="log the agent's internal steps")
    p_chat.add_argument("--mcp-config", default=None, help="path to mcp.json; connect & register MCP tools")
    p_chat.add_argument("--session", default=None, help="session id to resume (omit to start a new one)")
    p_chat.add_argument("--rag-index", default=None, help="path to a chromadb index directory (enables rag_search)")
    p_chat.add_argument("--skills-dir", default=None, help="directory of skill .md files (default: ./skills)")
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

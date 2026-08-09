"""Example: observing the agent via event handlers AND the built-in hook runner.

What this shows
---------------
1. The streaming event surface: the runtime emits an ``AgentEvent`` for every
   state transition. Register handlers on ``agent.ctx.event_handlers`` (or pass
   an ``ExecutionContext`` in); each handler gets ``AgentEvent(kind, data)``.

2. The built-in hook runner: the Agent can load a Claude Code-style ``hooks``
   config (from a settings file or a dict) and run shell commands on lifecycle
   events -- PreToolUse, PostToolUse, Stop, UserPromptSubmit, etc. A PreToolUse
   hook may block a tool call by printing
   ``{"permissionDecision":"deny","permissionReason":"..."}`` on stdout.

Event kinds emitted by the runtime:

    system     -> data["prompt"]           (verbose=True only)
    user       -> data["prompt"]           (verbose=True only)
    think      -> data["text"]             assistant reasoning / answer
    tool_call  -> data["name"], data["args"]   (maps to PreToolUse)
    tool_result-> data["name"], data["output"], data["is_error"]  (PostToolUse)
    plan       -> data["plan"]             (use_planning=True)
    reflect    -> data["decision"]         (use_planning=True)
    final      -> data["output"]           final answer (maps to Stop)

Run:
    pip install -e . requests
    python examples/event_handler_usage.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

from lumichy_agent import (
    Agent,
    AgentEvent,
    ExecutionContext,
    HookRunner,
    build_provider,
)


def safe_print(text: str) -> None:
    """Print text, replacing characters the console codec cannot encode.

    On Windows (cp932) some model output (e.g. em-dashes) cannot be printed;
    rather than crash, fall back to writing UTF-8 to stdout with errors replaced.
    """
    try:
        print(text)
    except UnicodeEncodeError:
        sys.stdout.buffer.write(text.encode("utf-8", errors="replace"))
        sys.stdout.buffer.write(b"\n")


def trace_handler(ev: AgentEvent) -> None:
    """A single handler that pretty-prints every event kind.

    Registering one handler that switches on ``ev.kind`` is the simplest way to
    get a full trace. You can also register several specialized handlers.
    """
    if ev.kind == "think":
        text = ev.data.get("text") or "(no text, awaiting tool results)"
        print(f"  THINK   : {text}")
    elif ev.kind == "tool_call":
        print(f"  ACT     : {ev.data['name']}({ev.data.get('args', {})})")
    elif ev.kind == "tool_result":
        status = "ERROR" if ev.data.get("is_error") else "ok"
        print(f"  OBSERVE : {ev.data['name']} -> {ev.data.get('output')!r} [{status}]")
    elif ev.kind == "plan":
        print(f"  PLAN    :\n{ev.data['plan']}")
    elif ev.kind == "reflect":
        print(f"  REFLECT : {ev.data['decision']}")
    elif ev.kind == "final":
        print(f"  FINAL   : {ev.data['output']}")
    # "system" / "user" only fire when verbose=True; ignored here.


def count_tool_calls(ev: AgentEvent) -> None:
    """A second, focused handler demonstrating independent subscribers."""
    if ev.kind == "tool_call":
        count_tool_calls.n += 1


count_tool_calls.n = 0


def main() -> None:
    provider = build_provider(os.environ.get("DEFAULT_PROVIDER", "openai"))

    # Pass an ExecutionContext so we can attach handlers before run().
    ctx = ExecutionContext()
    ctx.event_handlers.append(trace_handler)
    ctx.event_handlers.append(count_tool_calls)

    agent = Agent(
        provider,
        context=ctx,
        system_prompt="You are lumichy-agent, a concise and helpful assistant."
    )
    print("=== Running agent (streaming events via handlers) ===")
    result = agent.run("1+2-3+4-5+...+100000=?")

    print("\n=== Result ===")
    safe_print(result.output)
    print(f"\n[tool calls counted by handler: {count_tool_calls.n}]")
    print(f"[tool calls from result: {result.tool_calls}, tokens: {result.tokens_used}]")

    # The full event history is also retained on the result for post-hoc use.
    print(f"[total events captured: {len(result.events)}]")
    kinds = [e.kind for e in result.events]
    print(f"[event kinds: {kinds}]")


def main_hooks_from_config() -> None:
    """Demonstrates the built-in hook runner driven by a Claude Code-style file.

    We write a tiny settings file (in the same shape Claude Code uses) that:
      * blocks any Write-like tool via PreToolUse (prints a deny JSON to stdout)
      * runs a command on Stop (agent finished)
    Then pass it to the Agent via ``settings_path`` and watch the hooks fire.
    """
    settings = {
        "hooks": {
            "PreToolUse": [
                {
                    "matcher": "Write",
                    "hooks": [
                        {
                            "type": "command",
                            # Print a deny decision so the Write tool is blocked.
                            "command": 'python -c "import sys; print(\'{\\"permissionDecision\\":\\"deny\\",\\"permissionReason\\":\\"Write disabled by hook\\"}\')"',
                            "timeout": 5,
                        }
                    ],
                }
            ],
            "Stop": [
                {
                    "hooks": [
                        {
                            "type": "command",
                            "command": "echo [hook] agent finished -> playing sound etc.",
                            "timeout": 5,
                        },
                        {
                            "type": "command",
                            "command": "powershell.exe -c \"(New-Object Media.SoundPlayer 'C:\\Users\\lumic\\.claude\\sounds\\finished.wav').PlaySync()\"",
                            "timeout": 5,
                        }
                    ]
                }
            ],
        }
    }
    fd, path = tempfile.mkstemp(suffix=".json", prefix="lumichy-hooks-")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(settings, fh)
    print(f"[hooks] loaded settings from {path}")

    provider = build_provider(os.environ.get("DEFAULT_PROVIDER", "openai"))
    # The Agent reads the hooks config and registers its internal hook handler.
    agent = Agent(
        provider,
        context=ExecutionContext(),
        settings_path=path,
        system_prompt=(
            "You are lumichy-agent, a concise and helpful assistant. "
            "When a tool call is denied by the approval hook, it is NOT executed "
            "and you must report that the action was blocked."
        ),
        verbose=True,
    )
    print("\n=== Running agent (hooks from config will fire) ===")
    result = agent.run("Write a short poem to poem.txt and tell me when done.")
    print("\n=== Result ===")
    safe_print(result.output)
    # Clean up the temp settings file.
    try:
        os.remove(path)
    except OSError:
        pass


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(__file__), ".."))
    #main()
    main_hooks_from_config()

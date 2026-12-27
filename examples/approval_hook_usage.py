"""Example: tool approval hook (the existing permission callback).

What this shows
---------------
The runtime has no named "hook" plugin system, but it exposes a single
approval callback: ``Agent(..., approval_callback=my_callback)``.

How it works
------------
- For every tool the LLM wants to call, ``Agent._authorize(call)`` runs first.
- Non-dangerous tools (``dangerous=False`` in the tool spec) are auto-approved.
- Dangerous tools (e.g. ``write_file``) are routed to your
  ``approval_callback(pending)`` if one is supplied.
- If the callback does NOT decide (returns without calling approve/reject), the
  Agent falls back to its *built-in* interactive approval: it prints the call
  and asks the user at the console (``Allow this action? [y/N]``). This is how
  dangerous tools get a human check even when no external callback is provided.
- ``Agent(..., dangerously_skip_permissions=True)`` bypasses ALL approval for
  dangerous tools (off by default -- never enabled unless you opt in).

External callback and the built-in prompt *co-exist*: the callback runs first
and only when it leaves the call undecided does the built-in prompt take over.

``PendingToolCall`` API
    pending.call      -> ToolCall(name, args, call_id)
    pending.context   -> the ExecutionContext
    pending.approve() -> allow this call
    pending.reject()  -> deny this call
    pending.decided() -> True once approve/reject was called
    pending.was_approved()

Run:
    pip install -e . requests
    python examples/approval_hook_usage.py

Note on model honesty
---------------------
The hook reliably *blocks* the call and emits a "tool_result [ERROR]" event
(see the `tool_result[DENIED]` lines below). Whether the model then admits the
block in its final answer is up to the model: some models still claim success
despite the explicit denial in the tool result. That is a model behavior, not a
hook failure. The event log is the source of truth for what actually happened.
"""

from __future__ import annotations

import os

from lumichy_agent import (
    Agent,
    ExecutionContext,
    PendingToolCall,
    build_provider,
)


def interactive_approval(pending: PendingToolCall) -> None:
    """Auto-approve read-only tools; ask the user before any file write."""
    name = pending.call.name
    args = pending.call.args

    # Only calls that need approval get here, so do not approve read_file by
    # name: it asks only for files outside the working directory or for files
    # that may hold secrets, such as .env.
    if name in {"read_file", "search_files", "list_directory"}:
        answer = input(f"\n  {name} wants to read {args.get('path')!r}. Allow? [y/N] ")
        if answer.strip().lower() in {"y", "yes"}:
            pending.approve()
        else:
            pending.reject()
        return

    # write_file is the only dangerous tool registered by default. Instead of
    # rejecting it by policy, ask the user to decide at the console.
    if name == "write_file":
        # Pretty-print the write so the user can make an informed choice.
        path = args.get("path", "?")
        content = args.get("content", "")
        print(f"\n  write_file wants to write to: {path}")
        if content:
            preview = content if len(content) <= 200 else content[:197] + "..."
            print(f"     content: {preview!r}")
        answer = input("     Allow this write? [y/N] ").strip().lower()
        if answer in {"y", "yes"}:
            print(f"  [APPROVED] {name}({args})")
            pending.approve()
        else:
            print(f"  [DENIED] {name}({args}) -- rejected by user")
            pending.reject()
        return

    print(f"  [APPROVED] {name}({args})")
    pending.approve()


def main() -> None:
    provider = build_provider(os.environ.get("DEFAULT_PROVIDER", "openai"))

    ctx = ExecutionContext()
    agent = Agent(
        provider,
        context=ctx,
        approval_callback=interactive_approval,
        # Tell the model to be honest when a tool is denied. A denied tool call
        # returns a result saying it was NOT executed, so the model must NOT
        # claim the action succeeded.
        system_prompt=(
            "You are lumichy-agent, a concise and helpful assistant. "
            "When a tool call is denied by the approval hook, it is NOT executed "
            "and no file is created or changed. You must report that the action "
            "was blocked and never claim it succeeded. Never retry a tool that "
            "was just denied."
        ),
        verbose=True,
        dangerously_skip_permissions=False,  # dangerous tools require approval
    )
    print("=== Running agent with a custom approval hook ===")
    # The hook lets read-only tools through but blocks write_file.
    result = agent.run(
        "Read pyproject.toml and tell me the project name, then write a note.txt summarizing it."
    )

    print("\n=== Result ===")
    print(result.output)

    # Inspect what actually happened: a denied dangerous call surfaces as a
    # tool_result event with is_error=True. (AgentResult has no tool_results
    # field; the event log is the source of truth.)
    denied = [
        e for e in result.events
        if e.kind == "tool_result" and e.data.get("is_error")
    ]
    if denied:
        names = {e.data["name"] for e in denied}
        for e in denied:
            print(f"  tool_result[DENIED]: {e.data['name']} -> {e.data['output']!r}")
        # The hook blocked these calls, so nothing was written. Whether the
        # model admits that in `result.output` is a model behavior, not a hook
        # failure -- the event log above is authoritative.
        print(f"  => {len(denied)} call(s) blocked by the hook: {sorted(names)}")
        print("     (these tools were NOT executed; any 'created' claim in the")
        print("      answer above is a model hallucination, not reality.)")
    else:
        print("  (no denied tool calls)")
    print(f"\n[tool calls: {result.tool_calls}, tokens: {result.tokens_used}]")


def custom_deny_all(pending: PendingToolCall) -> None:
    """A hook that denies every dangerous call (no prompt)."""
    pending.reject()


def main_deny_all() -> None:
    """Demonstrates swapping the policy: nothing dangerous is allowed."""
    provider = build_provider(os.environ.get("DEFAULT_PROVIDER", "openai"))
    agent = Agent(
        provider,
        context=ExecutionContext(),
        approval_callback=custom_deny_all,
        # Same honesty rule: a denied tool is NOT executed.
        system_prompt=(
            "You are lumichy-agent, a concise and helpful assistant. "
            "When a tool call is denied by the approval hook, it is NOT executed "
            "and no file is created or changed. You must report that the action "
            "was blocked and never claim it succeeded."
        ),
        verbose=True,
    )
    # write_file is dangerous, so it routes to the callback and gets denied.
    result = agent.run("Write 'hello' to draft.txt for me.")
    denied = [
        e for e in result.events
        if e.kind == "tool_result" and e.data.get("is_error")
    ]
    status = "DENIED (correct)" if denied else "NOT denied (unexpected)"
    print(f"\n[deny-all] policy={status}, answer: {result.output}")


def main_builtin_prompt() -> None:
    """No external callback: the Agent's built-in prompt asks the user.

    With no ``approval_callback`` supplied, the default callback decides
    nothing, so the Agent falls back to its interactive console prompt for
    every call that needs approval, such as ``write_file``.
    """
    provider = build_provider(os.environ.get("DEFAULT_PROVIDER", "openai"))
    # No approval_callback -> uses the default, which defers dangerous tools to
    # the built-in human prompt. Type 'y' at the prompt to allow the write.
    agent = Agent(
        provider,
        context=ExecutionContext(),
        system_prompt=(
            "You are lumichy-agent, a concise and helpful assistant. "
            "When a tool call is denied by the approval hook, it is NOT executed "
            "and no file is created or changed. You must report that the action "
            "was blocked and never claim it succeeded."
        ),
        verbose=True,
    )
    result = agent.run("Write 'hello' to draft.txt for me.")
    print(f"\n[builtin-prompt] answer: {result.output}")


def main_skip_permissions() -> None:
    """dangerously_skip_permissions=True bypasses all approval (no prompt)."""
    provider = build_provider(os.environ.get("DEFAULT_PROVIDER", "openai"))
    agent = Agent(
        provider,
        context=ExecutionContext(),
        dangerously_skip_permissions=True,  # dangerous tools run without a prompt
        verbose=True,
    )
    result = agent.run("Write 'hello' to draft.txt for me.")
    print(f"\n[skip-permissions] answer: {result.output}")


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(__file__), ".."))
    main()
    # Other demos:
    # main_deny_all()
    # main_builtin_prompt()
    # main_skip_permissions()

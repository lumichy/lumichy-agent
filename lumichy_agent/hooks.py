"""Built-in hook runner modeled after Claude Code's ``hooks`` configuration.

Claude Code lets you register shell commands that run on lifecycle events such
as ``PreToolUse``, ``PostToolUse``, ``Stop`` and ``UserPromptSubmit``. Each
event has a list of hook groups; a group may carry a ``matcher`` (a tool-name
glob, or ``"*"`` for any) and one or more ``hooks`` entries. A hook entry is a
command executed in a shell.

This module mirrors that format so a single JSON settings file can drive both
Claude Code and lumichy-agent. Hook commands receive event details as JSON on
**stdin** and may influence execution by printing JSON on **stdout**:

    PreToolUse -> {"permissionDecision": "deny", "permissionReason": "..."}
                  blocks the tool call from executing.
    Stop/PostToolUse/UserPromptSubmit -> JSON stdout is logged but not blocking
                  (unless the command exits non-zero, which is reported).

Example settings snippet
------------------------
    {
      "hooks": {
        "Stop": [
          { "hooks": [ { "type": "command",
                         "command": "powershell.exe -c \\\"(New-Object Media.SoundPlayer 'C:\\\\path\\\\done.wav').PlaySync()\\\"",
                         "timeout": 5 } ] }
        ],
        "PreToolUse": [
          { "matcher": "Write",
            "hooks": [ { "type": "command",
                         "command": "echo 'writing blocked by policy'",
                         "timeout": 5 } ] }
        ]
      }
    }
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from typing import Any, Optional

# Map Claude Code hook event names to the runtime event kinds we emit. A hook
# group registered under any of these keys is triggered when the matching
# runtime event fires.
CLAUDE_HOOK_EVENTS = {
    "PreToolUse",
    "PostToolUse",
    "Stop",
    "UserPromptSubmit",
    "SubagentStop",
    "PreCompact",
    "SessionStart",
}

# Runtime event kind -> Claude Code hook event name (when they differ 1:1).
RUNTIME_TO_HOOK = {
    "tool_call": "PreToolUse",
    "tool_result": "PostToolUse",
    "final": "Stop",
    "user": "UserPromptSubmit",
}

HOOK_EVENT_NAMES = {  # values passed as hook_event_name on stdin
    "tool_call": "PreToolUse",
    "tool_result": "PostToolUse",
    "final": "Stop",
    "user": "UserPromptSubmit",
}


@dataclass
class HookDef:
    """A single hook command entry (the ``{"type": "command", ...}`` object)."""

    command: str
    timeout: float = 10.0
    type: str = "command"


@dataclass
class HookGroup:
    """A hook group: optional matcher plus one or more HookDefs."""

    hooks: list[HookDef]
    matcher: str = "*"


@dataclass
class HookOutcome:
    """Result of running one hook group for one event."""

    event: str
    matcher: str
    command: str
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    blocked: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "event": self.event,
            "matcher": self.matcher,
            "command": self.command,
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "blocked": self.blocked,
            "reason": self.reason,
        }


def _glob_match(matcher: str, name: str) -> bool:
    """Match a tool name against a glob-like matcher (``*`` matches anything)."""
    if matcher == "*" or matcher == "":
        return True
    # Support simple suffix/prefix globs: Write*, *File, *File*
    if "*" in matcher:
        # Translate to a regex-free contains check for the common cases.
        if matcher.startswith("*") and matcher.endswith("*"):
            return matcher[1:-1] in name
        if matcher.startswith("*"):
            return name.endswith(matcher[1:])
        if matcher.endswith("*"):
            return name.startswith(matcher[:-1])
    return matcher == name


def parse_hook_config(raw: dict[str, Any]) -> dict[str, list[HookGroup]]:
    """Parse the ``hooks`` section of a settings file.

    Accepts either the Claude Code shape
        {"PreToolUse": [ {"matcher": "...", "hooks": [ {...} ]}, ... ], ...}
    or a flattened shape where each value is a bare list of hook entries.
    """
    parsed: dict[str, list[HookGroup]] = {}
    hooks_section = raw.get("hooks", raw)
    if not isinstance(hooks_section, dict):
        return parsed
    for event_name, groups in hooks_section.items():
        if event_name not in CLAUDE_HOOK_EVENTS:
            # Unknown event key: still allow it as a generic runtime event name.
            pass
        groups_out: list[HookGroup] = []
        if groups is None:
            continue
        for group in groups:
            if not isinstance(group, dict):
                continue
            matcher = group.get("matcher", "*")
            raw_hooks = group.get("hooks", [])
            defs = [
                HookDef(
                    command=h.get("command", ""),
                    timeout=float(h.get("timeout", 10)),
                    type=h.get("type", "command"),
                )
                for h in raw_hooks
                if isinstance(h, dict)
            ]
            if defs:
                groups_out.append(HookGroup(hooks=defs, matcher=matcher))
        parsed[event_name] = groups_out
    return parsed


class HookRunner:
    """Loads hook definitions and runs them for lifecycle events.

    Hook commands receive a JSON payload on stdin describing the event, and may
    print a JSON response on stdout. For ``PreToolUse`` a response containing
    ``"permissionDecision": "deny"`` (or ``"decision": "block"``) blocks the
    tool from executing.
    """

    def __init__(self, config: Optional[dict[str, Any]] = None):
        self.groups: dict[str, list[HookGroup]] = (
            parse_hook_config(config) if config else {}
        )

    @classmethod
    def from_file(cls, path: str) -> "HookRunner":
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        # The hooks section may live under "hooks" or the file may BE the hooks
        # mapping directly.
        if isinstance(data, dict) and "hooks" in data:
            cfg = data["hooks"]
        else:
            cfg = data
        return cls({"hooks": cfg} if isinstance(cfg, dict) else None)

    def has_hooks_for(self, event_name: str) -> bool:
        return bool(self.groups.get(event_name))

    def run(self, event_name: str, payload: dict[str, Any]) -> list[HookOutcome]:
        """Run every group registered for ``event_name``. Returns outcomes."""
        groups = self.groups.get(event_name, [])
        outcomes: list[HookOutcome] = []
        event_data = dict(payload)
        event_data.setdefault("hook_event_name", event_name)
        for group in groups:
            for hook in group.hooks:
                outcome = self._run_one(event_name, group.matcher, hook, event_data)
                outcomes.append(outcome)
                # PreToolUse block short-circuits the rest of this group set.
                if outcome.blocked and event_name == "PreToolUse":
                    return outcomes
        return outcomes

    def _run_one(
        self, event_name: str, matcher: str, hook: HookDef, payload: dict[str, Any]
    ) -> HookOutcome:
        # For PreToolUse, only fire when the matcher matches the tool name.
        tool_name = payload.get("tool_name") or payload.get("name") or ""
        if event_name == "PreToolUse" and tool_name and not _glob_match(matcher, tool_name):
            # Matcher did not match this tool; skip silently.
            return HookOutcome(
                event=event_name, matcher=matcher, command=hook.command,
                exit_code=0, stdout="(matcher did not match)",
            )

        # Emit ASCII-safe JSON on stdin (Claude Code does the same) so the
        # payload survives non-UTF-8 consoles such as Windows cp932. Pass it as
        # UTF-8 bytes and decode stdout/stderr as UTF-8 for robustness.
        stdin_bytes = json.dumps(payload, ensure_ascii=True).encode("utf-8")
        try:
            proc = subprocess.run(
                hook.command,
                shell=True,
                input=stdin_bytes,
                capture_output=True,
                timeout=hook.timeout,
            )
        except subprocess.TimeoutExpired as exc:
            return HookOutcome(
                event=event_name, matcher=matcher, command=hook.command,
                exit_code=-1, stderr=f"hook timed out after {hook.timeout}s",
            )
        except Exception as exc:  # noqa: BLE001 - surface any spawn error
            return HookOutcome(
                event=event_name, matcher=matcher, command=hook.command,
                exit_code=-2, stderr=str(exc),
            )

        stdout = (proc.stdout or b"").decode("utf-8", errors="replace").strip()
        stderr = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
        outcome = HookOutcome(
            event=event_name, matcher=matcher, command=hook.command,
            exit_code=proc.returncode, stdout=stdout, stderr=stderr,
        )
        # Parse a JSON response on stdout for decision signals.
        if stdout:
            try:
                resp = json.loads(stdout)
                if isinstance(resp, dict):
                    decision = resp.get("permissionDecision") or resp.get("decision")
                    if str(decision).lower() in {"deny", "block", "reject"}:
                        outcome.blocked = True
                        outcome.reason = resp.get("permissionReason") or resp.get(
                            "reason", "blocked by hook"
                        )
            except (json.JSONDecodeError, ValueError):
                pass
        return outcome


def make_hook_handler(runner: HookRunner):
    """Build an ``AgentEventHandler`` that runs hooks for runtime events.

    The handler maps runtime event kinds (``tool_call``, ``tool_result``,
    ``final``, ``user``) to their Claude Code hook event names and executes the
    matching hook groups. Non-lifecycle events are ignored here; blocking
    behavior for ``PreToolUse`` is handled directly inside ``Agent`` so it can
    stop tool execution before it starts.
    """
    from .types import AgentEvent

    def handler(ev: AgentEvent) -> None:
        hook_event = RUNTIME_TO_HOOK.get(ev.kind)
        if not hook_event or not runner.has_hooks_for(hook_event):
            return
        payload = _event_to_payload(ev)
        runner.run(hook_event, payload)

    return handler


def _event_to_payload(ev: "Any") -> dict[str, Any]:
    """Convert an AgentEvent into the JSON payload passed to hook commands."""
    data = dict(ev.data)
    hook_event = RUNTIME_TO_HOOK.get(ev.kind, ev.kind)
    payload: dict[str, Any] = {"hook_event_name": hook_event}
    if ev.kind == "tool_call":
        payload["tool_name"] = data.get("name")
        payload["tool_input"] = data.get("args", {})
        payload["call_id"] = data.get("call_id")
    elif ev.kind == "tool_result":
        payload["tool_name"] = data.get("name")
        payload["tool_response"] = data.get("output", "")
        payload["is_error"] = data.get("is_error", False)
        payload["call_id"] = data.get("name")
    elif ev.kind == "final":
        payload["stop_hook_input"] = {"reason": "agent finished"}
        payload["output"] = data.get("output", "")
    elif ev.kind == "user":
        payload["prompt"] = data.get("prompt", "")
    return payload

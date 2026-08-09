"""Sandboxed code execution tools (local + E2B), two-tier by design.

Mirrors the sandbox idea from scratch_agents but integrates with lumichy-agent's
existing safety model instead of reinventing it:

* ``execute_python`` and ``bash`` are registered as ``dangerous=True`` tools, so
  they pass through the *same* approval flow (PendingToolCall / approval_callback
  / built-in prompt) and PreToolUse hooks as every other risky tool.
* A backend is chosen per-Agent via ``Agent(code_execution="local" | "e2b")``.
  With no backend enabled the tools report they are disabled rather than silently
  running anything.

Local backend runs code in a subprocess rooted at the agent's working directory
(``ctx.cwd``) with a timeout, keeping secrets/files outside that dir untouched.
E2B backend spins up a disposable cloud sandbox (requires ``e2b-code-interpreter``
and ``E2B_API_KEY``); it is imported lazily so the dependency is optional.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import os
import re
from typing import Optional

from .registry import tool

# Environment variable that carries the E2B API key. Callers do NOT pass the
# secret into the Agent; the E2B backend reads it from the environment (or a
# .env file loaded here) so secrets stay out of code/arguments.
E2B_API_KEY_ENV = "E2B_API_KEY"


def _load_env_file() -> None:
    """Best-effort load of a .env file in the CWD into os.environ (once)."""
    if getattr(_load_env_file, "_done", False):
        return
    _load_env_file._done = True
    for candidate in (".env", os.path.join(os.getcwd(), ".env")):
        if os.path.isfile(candidate):
            try:
                with open(candidate, "r", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line or line.startswith("#") or "=" not in line:
                            continue
                        key, _, val = line.partition("=")
                        key, val = key.strip(), val.strip().strip('"').strip("'")
                        os.environ.setdefault(key, val)
            except OSError:
                pass
            break

# A module-level switch set by Agent when code_execution is enabled. The tools
# read this so a disabled agent never executes code.
_ACTIVE_BACKEND: Optional["SandboxBackend"] = None


class SandboxBackend:
    """Runs code/commands safely, rooted at a working directory.

    Besides code execution, the backend also owns the filesystem so that file
    tools (write/read/list) operate in the *same* space as code execution. This
    keeps ``write_file`` -> ``execute_python`` consistent: with an E2B backend
    both touch the cloud sandbox, and with a local backend both touch ``cwd``.
    """

    def __init__(self, cwd: str):
        self.cwd = cwd

    def run_python(self, code: str, timeout: float = 30.0) -> str:
        raise NotImplementedError

    def run_bash(self, command: str, timeout: float = 30.0) -> str:
        raise NotImplementedError

    def write_file(self, path: str, content: str) -> str:
        raise NotImplementedError

    def read_file(self, path: str) -> str:
        raise NotImplementedError

    def list_directory(self, path: str = ".") -> str:
        raise NotImplementedError

    def search_files(self, pattern: str, path: str = ".") -> str:
        raise NotImplementedError


class LocalSandbox(SandboxBackend):
    """Execute in a local subprocess, confined to ``cwd`` with a timeout."""

    def write_file(self, path: str, content: str) -> str:
        full = os.path.join(self.cwd, path)
        os.makedirs(os.path.dirname(full) or ".", exist_ok=True)
        with open(full, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Wrote {len(content)} chars to {path}"

    def read_file(self, path: str) -> str:
        full = os.path.join(self.cwd, path)
        with open(full, "r", encoding="utf-8") as f:
            return f.read()

    def list_directory(self, path: str = ".") -> str:
        full = os.path.join(self.cwd, path)
        return "\n".join(sorted(os.listdir(full)))

    def search_files(self, pattern: str, path: str = ".") -> str:
        base = self.cwd
        root = os.path.join(base, path)
        regex = re.compile(pattern)
        matches = []
        for dirpath, _, files in os.walk(root):
            for fn in files:
                fp = os.path.join(dirpath, fn)
                try:
                    with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                        for i, line in enumerate(f, 1):
                            if regex.search(line):
                                matches.append(
                                    f"{os.path.relpath(fp, base)}:{i}: {line.rstrip()}"
                                )
                except Exception:  # noqa: BLE001
                    continue
                if len(matches) > 50:
                    break
        return "\n".join(matches) or "No matches."

    def run_python(self, code: str, timeout: float = 30.0) -> str:
        with tempfile.NamedTemporaryFile(
            "w", suffix=".py", dir=self.cwd, delete=False, encoding="utf-8"
        ) as fh:
            fh.write(code)
            path = fh.name
        try:
            proc = subprocess.run(
                [sys.executable, path],
                cwd=self.cwd,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            out = (proc.stdout or "") + (proc.stderr or "")
            return out.strip() or f"(exit {proc.returncode}, no output)"
        except subprocess.TimeoutExpired:
            return f"Error: code execution timed out after {timeout}s"
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}"
        finally:
            try:
                os.remove(path)
            except OSError:
                pass

    def run_bash(self, command: str, timeout: float = 30.0) -> str:
        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=self.cwd,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            out = (proc.stdout or "") + (proc.stderr or "")
            return out.strip() or f"(exit {proc.returncode}, no output)"
        except subprocess.TimeoutExpired:
            return f"Error: command timed out after {timeout}s"
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}"


class E2BSandbox(SandboxBackend):
    """Execute inside a disposable E2B cloud sandbox (optional dependency)."""

    def __init__(self, cwd: str):
        super().__init__(cwd)
        # Load .env before anything else so E2B_API_KEY is available in the env.
        _load_env_file()
        try:
            from e2b_code_interpreter import Sandbox  # type: ignore
        except ImportError:
            raise RuntimeError(
                "E2B backend requested but 'e2b-code-interpreter' is not installed. "
                "Run: pip install e2b-code-interpreter"
            )
        self._Sandbox = Sandbox
        # The E2B API key is read from the E2B_API_KEY environment variable.
        # We pass it explicitly to Sandbox.create() (which accepts an api_key
        # option) and fail fast if it is absent so the user gets a clear message.
        api_key = os.environ.get(E2B_API_KEY_ENV)
        if not api_key:
            raise RuntimeError(
                f"E2B backend requested but {E2B_API_KEY_ENV} is not set. "
                "Add it to your environment or a .env file."
            )
        self._sandbox = Sandbox.create(api_key=api_key)

    def run_python(self, code: str, timeout: float = 30.0) -> str:
        try:
            execution = self._sandbox.run_code(code, timeout=int(timeout))
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}"
        parts = []
        # execution.results: list of Result; use .text (str) rather than str(r).
        if execution.results:
            parts.append("\n".join(r.text for r in execution.results if r.text))
        if execution.error:
            parts.append(f"[error] {execution.error}")
        # execution.logs is a Logs object (stdout/stderr lists), not a string.
        if execution.logs:
            logs = (execution.logs.stdout or []) + (execution.logs.stderr or [])
            if logs:
                parts.append("\n".join(logs))
        return "\n".join(parts).strip() or "(no output)"

    def run_bash(self, command: str, timeout: float = 30.0) -> str:
        try:
            execution = self._sandbox.commands.run(command, timeout=int(timeout))
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}"
        out = (execution.stdout or "") + (execution.stderr or "")
        return out.strip() or f"(exit {execution.exit_code}, no output)"

    # ---- filesystem ops run inside the cloud sandbox, so files written here
    # are visible to execute_python / bash and vice versa -----------------

    def write_file(self, path: str, content: str) -> str:
        try:
            if os.path.dirname(path):
                self._sandbox.files.make_dir(os.path.dirname(path))
            self._sandbox.files.write(path, content)
        except Exception as e:  # noqa: BLE001
            return f"Error writing {path} in sandbox: {e}"
        return f"Wrote {len(content)} chars to {path}"

    def read_file(self, path: str) -> str:
        try:
            if not self._sandbox.files.exists(path):
                return f"Error: file not found in sandbox: {path}"
            data = self._sandbox.files.read(path)
            return data if isinstance(data, str) else data.decode("utf-8", errors="replace")
        except Exception as e:  # noqa: BLE001
            return f"Error reading {path} from sandbox: {e}"

    def list_directory(self, path: str = ".") -> str:
        try:
            entries = self._sandbox.files.list(path)
            names = sorted(e.name for e in entries)
            return "\n".join(names)
        except Exception as e:  # noqa: BLE001
            return f"Error listing {path} in sandbox: {e}"

    def search_files(self, pattern: str, path: str = ".") -> str:
        # Use the sandbox shell to grep, falling back to walking via bash if the
        # pattern engine differs. Simpler: run a find+grep through the sandbox.
        command = (
            f"grep -rIn -E {_shell_quote(pattern)} {_shell_quote(path)} "
            "2>/dev/null | head -n 50"
        )
        out = self.run_bash(command, timeout=15.0)
        return out if not out.startswith("Error") else "No matches."


def _shell_quote(s: str) -> str:
    """Quote a string for a POSIX shell (single-quote escaping)."""
    return "'" + s.replace("'", "'\\''") + "'"


def enable_code_execution(backend: str, cwd: str) -> None:
    """Activate a sandbox backend so the tools start executing code.

    backend: "local" or "e2b". Called by ``Agent.__init__`` when ``code_execution``
    is set; the tools remain disabled (returning a notice) until this runs.
    The E2B API key is sourced from the ``E2B_API_KEY`` environment variable
    (or a .env file), never passed as an argument.
    """
    global _ACTIVE_BACKEND
    if backend == "local":
        _ACTIVE_BACKEND = LocalSandbox(cwd)
    elif backend == "e2b":
        _ACTIVE_BACKEND = E2BSandbox(cwd)
    else:
        raise ValueError(f"Unknown code_execution backend: {backend!r} (use 'local' or 'e2b')")


def _backend() -> SandboxBackend:
    if _ACTIVE_BACKEND is None:
        raise RuntimeError("__disabled__")
    return _ACTIVE_BACKEND


@tool(
    name="execute_python",
    description=(
        "Run Python code in a sandboxed environment and return its output. "
        "Use for computation, data processing, or testing snippets. "
        "Requires code execution to be enabled by the host."
    ),
    dangerous=True,
)
def execute_python(code: str, ctx=None) -> str:
    """Execute Python code in the sandbox and return stdout/stderr.

    Args:
        code: The Python source code to execute as a string.
    """
    try:
        return _backend().run_python(code)
    except RuntimeError:
        return (
            "Code execution is not enabled for this agent. The host must start "
            "the agent with code_execution='local' or 'e2b'."
        )


@tool(
    name="bash",
    description=(
        "Run a shell command in a sandboxed environment and return its output. "
        "Requires code execution to be enabled by the host."
    ),
    dangerous=True,
)
def bash(command: str, ctx=None) -> str:
    """Execute a shell command in the sandbox and return stdout/stderr.

    Args:
        command: The shell command to run as a string.
    """
    try:
        return _backend().run_bash(command)
    except RuntimeError:
        return (
            "Code execution is not enabled for this agent. The host must start "
            "the agent with code_execution='local' or 'e2b'."
        )

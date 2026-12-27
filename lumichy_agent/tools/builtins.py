"""Built-in tools provided by the Atlas agent.

These mirror the capability surface of scratch_agents (calculator, web
search, file read/write, shell-free memory, sub-agent dispatch) but are
implemented independently with the registry contract above.
"""

from __future__ import annotations

import ast
import fnmatch
import math
import operator
import os
import re
import time

from .registry import tool


def _sandbox_backend():
    """Return the active sandbox backend if it has its own filesystem, else None.

    With a remote backend (e2b) the file tools operate inside the sandbox so
    ``write_file`` results are visible to ``execute_python``/``bash``. The local
    backend runs in the working directory itself, so the tools below already
    see the same files.
    """
    from . import sandbox

    backend = sandbox._ACTIVE_BACKEND
    return backend if backend is not None and backend.has_own_files else None


# Files that usually hold secrets. Reading one needs approval even in the
# working directory, and search_files leaves them out.
_SECRET_FILES = (".env", ".env.*", "*.pem", "*.key", "*.pfx", "*.p12", "id_rsa*", "id_ed25519*", ".netrc", ".npmrc", ".pypirc")
_NOT_SECRET = ("*.example", "*.sample", "*.template", "*.pub")


def _may_hold_secrets(path: str) -> bool:
    # Windows opens ".env." and ".env::$DATA" as ".env" too.
    name = os.path.basename(path).lower().split(":")[0].rstrip(" .")
    return any(fnmatch.fnmatch(name, p) for p in _SECRET_FILES) and not any(
        fnmatch.fnmatch(name, p) for p in _NOT_SECRET
    )


def _path_needs_approval(args: dict, ctx) -> bool:
    """Reading is free inside the working directory, except for files with secrets.

    What a tool reads goes to the LLM and can steer it (prompt injection), so
    anything else on this PC needs the user's consent.
    """
    if _sandbox_backend() is not None:
        return False  # a path inside the cloud sandbox, not on this PC
    base = os.path.realpath(ctx.cwd if ctx else os.getcwd())
    full = os.path.realpath(os.path.join(base, str(args.get("path") or ".")))
    try:
        inside = os.path.commonpath([os.path.normcase(base), os.path.normcase(full)]) == os.path.normcase(base)
    except ValueError:  # another drive
        inside = False
    return not inside or _may_hold_secrets(full)


_CALC_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.UAdd: operator.pos, ast.USub: operator.neg,
}
_CALC_NAMES = {"pi": math.pi, "e": math.e}
_CALC_FUNCTIONS = {
    "sqrt": math.sqrt, "abs": abs, "round": round, "min": min, "max": max, "floor": math.floor,
    "ceil": math.ceil, "exp": math.exp, "log": math.log, "log10": math.log10, "log2": math.log2,
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
}
_CALC_MAX_BITS = 10_000  # about 3000 digits


def _calc_power(base, exponent):
    # 9**9**9 would compute for minutes and freeze the agent.
    if isinstance(base, int) and isinstance(exponent, int) and base.bit_length() * exponent > _CALC_MAX_BITS:
        raise ValueError("the result is too large")
    return base ** exponent


def _calc(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.Name) and node.id in _CALC_NAMES:
        return _CALC_NAMES[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _CALC_OPERATORS:
        return _CALC_OPERATORS[type(node.op)](_calc(node.operand))
    if isinstance(node, ast.BinOp):
        left, right = _calc(node.left), _calc(node.right)
        if isinstance(node.op, ast.Pow):
            return _calc_power(left, right)
        if type(node.op) in _CALC_OPERATORS:
            return _CALC_OPERATORS[type(node.op)](left, right)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in _CALC_FUNCTIONS and not node.keywords):
        return _CALC_FUNCTIONS[node.func.id](*[_calc(a) for a in node.args])
    raise ValueError("only numbers, + - * / // % ^ ( ), pi, e and " + ", ".join(_CALC_FUNCTIONS) + " are allowed")


@tool(name="calculator", description="Evaluate a single-line arithmetic expression safely. Example: '2**10 + sqrt(144)'.")
def calculator(expression: str) -> str:
    """Compute an arithmetic expression.

    Args:
        expression: A single-line arithmetic expression, e.g. "2**10 + sqrt(144)".
            Operators + - * / // % ^ and functions such as sqrt, round, log, sin.
    """
    if len(expression) > 1000:
        return "Error: the expression is too long"
    try:
        return str(_calc(ast.parse(expression.strip().replace("^", "**"), mode="eval").body))
    except SyntaxError:
        return "Error: not a valid arithmetic expression"
    except Exception as e:  # noqa: BLE001
        return f"Error: {e}"


@tool(name="web_search", description="Search the web via Tavily and return the top results as text.", dangerous=False)
def web_search(query: str, ctx=None) -> str:
    """Run a web search. Requires TAVILY_API_KEY.

    Args:
        query: The search query string to look up on the web.
    """
    try:
        from tavily import TavilyClient
    except ImportError:
        return "Error: tavily-python not installed"
    key = os.environ.get("TAVILY_API_KEY")
    if not key:
        return "Error: TAVILY_API_KEY not set"
    client = TavilyClient(api_key=key)
    try:
        resp = client.search(query=query, max_results=5)
    except Exception as e:  # noqa: BLE001
        return f"Search failed: {e}"
    lines = []
    for r in resp.get("results", []):
        lines.append(f"- {r.get('title')}: {r.get('content')}")
    return "\n".join(lines) or "No results."


@tool(name="read_file", description="Read a UTF-8 text file relative to the working directory.",
      needs_approval=_path_needs_approval)
def read_file(path: str, ctx=None) -> str:
    """Return the contents of a file.

    Args:
        path: The relative or absolute path to the file to read.
    """
    # When a sandbox backend is active, read from the backend's filesystem so
    # files created there (e.g. by execute_python) are visible here.
    backend = _sandbox_backend()
    if backend is not None:
        return backend.read_file(path)
    base = ctx.cwd if ctx else os.getcwd()
    full = os.path.join(base, path)
    try:
        with open(full, "rb") as f:
            data = f.read()
    except Exception as e:  # noqa: BLE001
        return f"Error reading {path}: {e}"
    return _decode_text(data, path)


def _decode_text(data: bytes, path: str) -> str:
    """Decode file bytes: UTF-8, or UTF-16/UTF-8 with a BOM (e.g. files written by
    Windows PowerShell 5.1 redirection, which are UTF-16 LE)."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        encoding = "utf-16"
    elif data.startswith(b"\xef\xbb\xbf"):
        encoding = "utf-8-sig"
    else:
        encoding = "utf-8"
    try:
        return data.decode(encoding)
    except UnicodeDecodeError as e:
        return f"Error reading {path}: not a UTF-8/UTF-16 text file ({e})"


@tool(name="write_file", description="Write text to a file (overwrites). Returns the path written.", dangerous=True)
def write_file(path: str, content: str, ctx=None) -> str:
    """Write content to a file, overwriting any existing file.

    Args:
        path: The relative or absolute path of the file to write.
        content: The full text content to write into the file.
    """
    # With a sandbox backend, write inside the backend so execute_python/bash
    # can access the file in the same space.
    backend = _sandbox_backend()
    if backend is not None:
        return backend.write_file(path, content)
    base = ctx.cwd if ctx else os.getcwd()
    full = os.path.join(base, path)
    os.makedirs(os.path.dirname(full) or ".", exist_ok=True)
    with open(full, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Wrote {len(content)} chars to {path}"


@tool(name="list_directory", description="List files and folders in a directory (defaults to working dir).",
      needs_approval=_path_needs_approval)
def list_directory(path: str = ".", ctx=None) -> str:
    """List a directory's entries.

    Args:
        path: The relative or absolute directory path to list.
            Defaults to the working directory.
    """
    backend = _sandbox_backend()
    if backend is not None:
        return backend.list_directory(path)
    base = ctx.cwd if ctx else os.getcwd()
    full = os.path.join(base, path)
    try:
        entries = sorted(os.listdir(full))
        return "\n".join(entries)
    except Exception as e:  # noqa: BLE001
        return f"Error listing {path}: {e}"


# Generated or third-party content: huge, and never what a search is about.
_SEARCH_SKIP_DIRS = {
    ".git", ".hg", ".svn", "node_modules", ".venv", "venv", "site-packages", "__pycache__", ".next",
    ".nuxt", ".tox", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".sessions",
}
_SEARCH_MAX_MATCHES = 50
_SEARCH_MAX_FILE_BYTES = 5_000_000
_SEARCH_MAX_LINE_CHARS = 300
_SEARCH_MAX_SECONDS = 20.0


@tool(name="search_files", description=(
          "Search file contents for a regex pattern under a directory (or in one file). Returns at most 50 "
          "matching lines. Dependency and cache folders such as node_modules and .git are skipped."),
      needs_approval=_path_needs_approval)
def search_files(pattern: str, path: str = ".", ctx=None) -> str:
    """Grep-like content search across text files.

    Args:
        pattern: A regular expression pattern to search for in file contents.
        path: The relative or absolute directory to search under.
            Defaults to the working directory.
    """
    backend = _sandbox_backend()
    if backend is not None:
        return backend.search_files(pattern, path)
    base = ctx.cwd if ctx else os.getcwd()
    root = os.path.join(base, path)
    try:
        regex = re.compile(pattern)
    except re.error as e:
        return f"Error: invalid regular expression: {e}"
    if not os.path.exists(root):
        return f"Error: no such file or directory: {path}"

    deadline = time.monotonic() + _SEARCH_MAX_SECONDS
    matches: list[str] = []
    skipped: list[str] = []
    note = ""
    for fp in _searchable_files(root, skipped):
        if time.monotonic() > deadline:
            note = f"[stopped after {_SEARCH_MAX_SECONDS:g}s: results are incomplete, search a narrower path]"
            break
        for i, line in enumerate(_text_lines(fp), 1):
            if regex.search(line):
                shown = line.strip()
                if len(shown) > _SEARCH_MAX_LINE_CHARS:
                    shown = shown[:_SEARCH_MAX_LINE_CHARS] + "..."
                matches.append(f"{_relative(fp, base)}:{i}: {shown}")
                if len(matches) == _SEARCH_MAX_MATCHES:
                    break
        if len(matches) == _SEARCH_MAX_MATCHES:
            note = f"[stopped at {_SEARCH_MAX_MATCHES} matches: use a more specific pattern or path]"
            break
    out = matches or ["No matches."]
    if note:
        out.append(note)
    if skipped:
        out.append("[not searched, may hold secrets: " + ", ".join(_relative(p, base) for p in skipped[:5]) + "]")
    return "\n".join(out)


def _searchable_files(root: str, skipped: list[str]):
    """Yield the files to search; files that may hold secrets go to ``skipped``."""
    if os.path.isfile(root):
        yield root  # named explicitly (and approved, if it needed approval)
        return
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in _SEARCH_SKIP_DIRS)
        for name in sorted(files):
            full = os.path.join(dirpath, name)
            if _may_hold_secrets(full):
                skipped.append(full)
            else:
                yield full


def _text_lines(path: str) -> list[str]:
    """The lines of a text file; none for binary, unreadable or very large files."""
    try:
        if os.path.getsize(path) > _SEARCH_MAX_FILE_BYTES:
            return []
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return []
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace").splitlines()
    if b"\0" in data[:8192]:
        return []
    return data.decode("utf-8", errors="replace").splitlines()


def _relative(path: str, base: str) -> str:
    try:
        return os.path.relpath(path, base)
    except ValueError:  # another drive
        return path


# NOTE: long-term memory tools (remember / recall / forget) are NOT defined
# here. They are generated by ``lumichy_agent.memory.make_memory_tools`` and
# registered automatically by Agent whenever a LongTermMemory is supplied.

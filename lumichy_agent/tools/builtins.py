"""Built-in tools provided by the Atlas agent.

These mirror the capability surface of scratch_agents (calculator, web
search, file read/write, shell-free memory, sub-agent dispatch) but are
implemented independently with the registry contract above.
"""

from __future__ import annotations

import os
import re
from typing import Optional

from .registry import tool


def _sandbox_backend():
    """Return the active sandbox backend, or None if code execution is off.

    When a backend is enabled (``code_execution`` was set on the Agent), file
    tools operate inside that backend's filesystem so ``write_file`` results
    are visible to ``execute_python``/``bash``. Without a backend the tools use
    the local filesystem rooted at the working directory.
    """
    try:
        from .sandbox import _backend

        return _backend()
    except Exception:  # noqa: BLE001 - backend disabled
        return None


@tool(name="calculator", description="Evaluate a single-line arithmetic expression safely. Example: '2**10 + sqrt(144)'.")
def calculator(expression: str) -> str:
    """Compute a basic arithmetic expression (no imports, no names).

    Args:
        expression: A single-line arithmetic expression using digits and
            + - * / % ( ) ^ operators, e.g. "2**10 + 144".
    """
    allowed = set("0123456789.+-*/%() ")
    if not all(c in allowed or c.isspace() for c in expression):
        return "Error: only digits and + - * / % ( ) ^ are allowed"
    expr = expression.replace("^", "**")
    try:
        # Restrict builtins; allow only arithmetic.
        result = eval(expr, {"__builtins__": {}}, {})  # noqa: S307
        return str(result)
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


@tool(name="read_file", description="Read a UTF-8 text file relative to the working directory.")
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


@tool(name="list_directory", description="List files and folders in a directory (defaults to working dir).")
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


@tool(name="search_files", description="Search file contents for a regex pattern under a directory.")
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
    regex = re.compile(pattern)
    matches = []
    for dirpath, _, files in os.walk(root):
        for fn in files:
            fp = os.path.join(dirpath, fn)
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    for i, line in enumerate(f, 1):
                        if regex.search(line):
                            matches.append(f"{os.path.relpath(fp, base)}:{i}: {line.rstrip()}")
            except Exception:  # noqa: BLE001
                continue
            if len(matches) > 50:
                break
    return "\n".join(matches) or "No matches."


# NOTE: long-term memory tools (remember / recall / forget) are NOT defined
# here. They are generated by ``lumichy_agent.memory.make_memory_tools`` and
# registered automatically by Agent whenever a LongTermMemory is supplied.

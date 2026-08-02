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


@tool(name="calculator", description="Evaluate a single-line arithmetic expression safely. Example: '2**10 + sqrt(144)'.")
def calculator(expression: str) -> str:
    """Compute a basic arithmetic expression (no imports, no names)."""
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
    """Run a web search. Requires TAVILY_API_KEY."""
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
    """Return the contents of a file."""
    base = ctx.cwd if ctx else os.getcwd()
    full = os.path.join(base, path)
    try:
        with open(full, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:  # noqa: BLE001
        return f"Error reading {path}: {e}"


@tool(name="write_file", description="Write text to a file (overwrites). Returns the path written.", dangerous=True)
def write_file(path: str, content: str, ctx=None) -> str:
    """Write content to a file."""
    base = ctx.cwd if ctx else os.getcwd()
    full = os.path.join(base, path)
    os.makedirs(os.path.dirname(full) or ".", exist_ok=True)
    with open(full, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Wrote {len(content)} chars to {path}"


@tool(name="list_directory", description="List files and folders in a directory (defaults to working dir).")
def list_directory(path: str = ".", ctx=None) -> str:
    """List a directory's entries."""
    base = ctx.cwd if ctx else os.getcwd()
    full = os.path.join(base, path)
    try:
        entries = sorted(os.listdir(full))
        return "\n".join(entries)
    except Exception as e:  # noqa: BLE001
        return f"Error listing {path}: {e}"


@tool(name="search_files", description="Search file contents for a regex pattern under a directory.")
def search_files(pattern: str, path: str = ".", ctx=None) -> str:
    """Grep-like content search across text files."""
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


@tool(name="remember", description="Store a fact to long-term memory with optional tags. Args: key, value, tags (comma-separated).")
def remember(key: str, value: str, tags: str = "", ctx=None) -> str:
    """Persist a memory entry via the context's long-term store."""
    if ctx is None or "long_term" not in ctx.metadata:
        return "Error: long-term memory not available in this context"
    tag_list = [t.strip() for t in tags.split(",") if t.strip()]
    ctx.metadata["long_term"].add(key, value, tag_list)
    return f"Saved memory '{key}'."


@tool(name="recall", description="Retrieve memories matching a query or tag. Args: query (text) or tag.")
def recall(query: str = "", tag: str = "", ctx=None) -> str:
    """Retrieve from long-term memory."""
    if ctx is None or "long_term" not in ctx.metadata:
        return "Error: long-term memory not available in this context"
    store = ctx.metadata["long_term"]
    results = store.search(query, tag) if query else store.by_tag(tag)
    if not results:
        return "No matching memories."
    return "\n".join(f"- {k}: {v}" for k, v, _ in results)

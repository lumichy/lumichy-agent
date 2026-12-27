"""Tests for local code execution (no LLM, no E2B)."""

import os
import sys
import time

import pytest

from lumichy_agent.tools import sandbox
from lumichy_agent.tools.builtins import read_file
from lumichy_agent.tools.registry import get_tool, schemas


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox, "_ACTIVE_BACKEND", None)
    monkeypatch.setattr(get_tool("bash"), "description", get_tool("bash").description)
    sandbox.enable_code_execution("local", str(tmp_path))
    return sandbox._ACTIVE_BACKEND


def test_code_tools_are_offered_only_when_enabled(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox, "_ACTIVE_BACKEND", None)
    monkeypatch.setattr(get_tool("bash"), "description", "")
    assert not {"execute_python", "bash"} & {s["name"] for s in schemas()}
    sandbox.enable_code_execution("local", str(tmp_path))
    offered = {s["name"]: s["description"] for s in schemas()}
    assert {"execute_python", "bash"} <= set(offered)
    assert ("cmd.exe" in offered["bash"]) == (os.name == "nt")


def test_python_output_and_cleanup(local, tmp_path):
    assert local.run_python("print(sum(range(1, 101)))\nprint('日本語 ✅')") == "5050\n日本語 ✅"
    assert "ZeroDivisionError" in local.run_python("1/0")
    assert "EOFError" in local.run_python("input()")  # does not read the chat's stdin
    assert list(tmp_path.iterdir()) == []  # the temporary script is removed


def test_shell_output_in_utf8_or_code_page(local):
    assert local.run_bash("echo 日本語") == "日本語"
    assert local.run_bash(f'"{sys.executable}" -X utf8 -c "print(chr(0x3042) + chr(0x2705))"') == "あ✅"


def test_timeout_also_stops_child_processes(local):
    # The shell starts a child; killing only the shell would wait for the child.
    started = time.monotonic()
    out = local.run_bash(f'"{sys.executable}" -c "import time; time.sleep(20)"', timeout=1)
    assert "timed out" in out
    assert time.monotonic() - started < 8


def test_file_tools_behave_the_same_with_local_execution(local, tmp_path):
    ctx = type("C", (), {"cwd": str(tmp_path)})()
    (tmp_path / "u16.txt").write_bytes("こんにちは".encode("utf-16"))
    assert read_file("u16.txt", ctx=ctx) == "こんにちは"
    assert read_file("nope.txt", ctx=ctx).startswith("Error reading nope.txt")

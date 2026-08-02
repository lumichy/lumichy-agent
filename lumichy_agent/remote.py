"""Remote agent client (Agent2Agent / HTTP).

Lets Atlas call an external agent exposing a simple JSON HTTP endpoint, mirroring
scratch_agents' RemoteAgent but using a minimal httpx-based client.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional

import httpx


@dataclass
class RemoteAgent:
    name: str
    url: str
    timeout: float = 30.0

    def send(self, message: str, history: Optional[list[dict]] = None) -> str:
        payload = {"message": message, "history": history or []}
        try:
            resp = httpx.post(self.url, json=payload, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            return data.get("reply") or data.get("output") or json.dumps(data)
        except Exception as e:  # noqa: BLE001
            return f"Remote agent error: {e}"


def create_remote_tool(remote: RemoteAgent, description: str = "") -> None:
    """Register a remote agent as a callable tool."""
    from .tools.registry import ToolSpec, register

    def _run(task: str) -> str:
        return remote.send(task)

    spec = ToolSpec(
        name=f"remote_{remote.name}",
        description=description or f"Call the remote {remote.name} agent.",
        func=_run,
        parameters={
            "type": "object",
            "properties": {"task": {"type": "string"}},
            "required": ["task"],
        },
    )
    register(spec)

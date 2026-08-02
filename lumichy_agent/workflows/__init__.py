"""Multi-agent workflow orchestrators.

These compose several Agent instances into higher-level control flows,
equivalent to scratch_agents' workflows but operating on the Atlas Agent API.
"""

from __future__ import annotations

import concurrent.futures
from typing import Callable, Sequence

from ..agent import Agent
from ..types import AgentResult


def run_sequential(agents: Sequence[Agent], task: str) -> list[AgentResult]:
    """Feed the output of each agent as input to the next."""
    results: list[AgentResult] = []
    current = task
    for agent in agents:
        res = agent.run(current)
        results.append(res)
        current = res.output
    return results


def run_parallel(agents: Sequence[Agent], task: str) -> list[AgentResult]:
    """Run the same task across multiple agents concurrently and collect results."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(agents)) as ex:
        futures = [ex.submit(agent.run, task) for agent in agents]
        return [f.result() for f in futures]


def run_loop(agent: Agent, task: str, max_rounds: int = 5) -> AgentResult:
    """Iteratively refine: each round's output becomes the next round's input."""
    res = agent.run(task)
    for _ in range(1, max_rounds):
        if res.tool_calls == 0:
            break
        res = agent.run(res.output)
    return res


def run_with_vote(agents: Sequence[Agent], task: str, judge: Callable[[list[str]], str]) -> str:
    """Run agents in parallel and let a judge function pick/merge the best answer."""
    results = run_parallel(agents, task)
    return judge([r.output for r in results])

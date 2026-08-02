"""Task planning and reflection.

Decomposes a goal into ordered tasks, then reflects after each step to decide
whether to continue, revise the plan, or finish. This is a self-correcting loop
rather than a one-shot plan.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .llm import LlmProvider, LlmRequest
from .types import ContentItem, Message


@dataclass
class Task:
    description: str
    status: str = "pending"  # pending | done | failed
    result: str = ""

    def render(self) -> str:
        mark = {"done": "x", "failed": "!", "pending": " "}[self.status]
        return f"[{mark}] {self.description}"


@dataclass
class Plan:
    goal: str
    tasks: list[Task] = field(default_factory=list)

    def render(self) -> str:
        body = "\n".join(f"{i+1}. {t.render()}" for i, t in enumerate(self.tasks))
        return f"Goal: {self.goal}\nPlan:\n{body}"

    def next_pending(self) -> Optional[Task]:
        for t in self.tasks:
            if t.status == "pending":
                return t
        return None


_PLAN_PROMPT = (
    "Break the user's goal into a numbered list of small, concrete tasks an agent can "
    "accomplish with tools. Output ONLY a JSON array of strings, e.g. [\"task 1\", \"task 2\"]."
)

_REFLECT_PROMPT = (
    "You are reviewing progress on a plan. Given the goal, the plan, and the latest result, "
    "respond with ONLY one of:\n"
    "CONTINUE - proceed to the next pending task\n"
    "REVISE:<new task text> - insert a new task before continuing\n"
    "DONE - the goal is achieved\n"
    "FAIL - the goal cannot be achieved\n"
)


def create_plan(provider: LlmProvider, goal: str) -> Plan:
    req = LlmRequest(messages=[
        Message(role="system", content=[ContentItem.text_item(_PLAN_PROMPT)]),
        Message(role="user", content=[ContentItem.text_item(goal)]),
    ], temperature=0.2)
    resp = provider.complete(req)
    import json
    try:
        arr = json.loads(resp.text().strip())
        tasks = [Task(description=str(d)) for d in arr]
    except Exception:  # noqa: BLE001
        tasks = [Task(description=goal)]
    return Plan(goal=goal, tasks=tasks)


def reflect(provider: LlmProvider, plan: Plan, last_result: str) -> str:
    prompt = (
        f"{_REFLECT_PROMPT}\n\n{plan.render()}\n\nLatest result:\n{last_result}\n\nDecision:"
    )
    req = LlmRequest(messages=[Message(role="user", content=[ContentItem.text_item(prompt)])], temperature=0.1)
    return provider.complete(req).text().strip()


async def acreate_plan(provider: LlmProvider, goal: str) -> Plan:
    """Async variant of :func:`create_plan`."""
    req = LlmRequest(messages=[
        Message(role="system", content=[ContentItem.text_item(_PLAN_PROMPT)]),
        Message(role="user", content=[ContentItem.text_item(goal)]),
    ], temperature=0.2)
    resp = await provider.acomplete(req)
    import json
    try:
        arr = json.loads(resp.text().strip())
        tasks = [Task(description=str(d)) for d in arr]
    except Exception:  # noqa: BLE001
        tasks = [Task(description=goal)]
    return Plan(goal=goal, tasks=tasks)


async def areflect(provider: LlmProvider, plan: Plan, last_result: str) -> str:
    """Async variant of :func:`reflect`."""
    prompt = (
        f"{_REFLECT_PROMPT}\n\n{plan.render()}\n\nLatest result:\n{last_result}\n\nDecision:"
    )
    req = LlmRequest(messages=[Message(role="user", content=[ContentItem.text_item(prompt)])], temperature=0.1)
    return (await provider.acomplete(req)).text().strip()

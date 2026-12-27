"""Self-evaluation harness.

Provides a generic LLM-judge that scores an agent's answer against a reference
or criterion, plus a small batched runner. Mirrors scratch_agents' eval intent
but is provider-agnostic and works on any task/answer pair, not only GAIA.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..llm import LlmProvider, LlmRequest
from ..types import ContentItem, Message


@dataclass
class EvalCase:
    question: str
    reference: Optional[str] = None
    criterion: str = "correctness and completeness"


@dataclass
class EvalScore:
    case: EvalCase
    answer: str
    score: float  # 0..1
    rationale: str


_JUDGE_PROMPT = (
    "You are a strict evaluator. Given a question, an answer, and (optionally) a reference, "
    "rate the answer from 0.0 to 1.0 on: {criterion}. Respond with ONLY JSON: "
    '{"score": <float>, "rationale": "<short reason>"}.'
)


def evaluate(provider: LlmProvider, case: EvalCase, answer: str) -> EvalScore:
    # Not str.format(): the prompt contains literal JSON braces.
    prompt = _JUDGE_PROMPT.replace("{criterion}", case.criterion)
    user = f"Question: {case.question}\nAnswer: {answer}"
    if case.reference:
        user += f"\nReference: {case.reference}"
    req = LlmRequest(messages=[Message(role="user", content=[ContentItem.text_item(prompt + "\n\n" + user)])], temperature=0.0)
    import json
    raw = provider.complete(req).text()
    try:
        obj = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])  # tolerate ``` fences and prose
        score = float(obj.get("score", 0.0))
        rationale = obj.get("rationale", "")
    except Exception:  # noqa: BLE001
        score, rationale = 0.0, "Could not parse judge output."
    return EvalScore(case=case, answer=answer, score=score, rationale=rationale)


def run_suite(provider: LlmProvider, cases: list[EvalCase], answers: list[str]) -> list[EvalScore]:
    return [evaluate(provider, c, a) for c, a in zip(cases, answers)]

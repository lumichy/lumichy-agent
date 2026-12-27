"""Skill discovery and LLM-based selection.

Skills are markdown files with YAML-ish front matter describing when to use them.
Atlas loads skills from a directory and, instead of naive keyword matching on
``triggers``, uses the LLM to *select* the relevant skills for a given query and
then discloses only those skills' full instructions to the agent (Progressive
Disclosure: the model sees a cheap catalog first, and only the chosen skills'
bodies are expanded into the system prompt).

Public API
----------
- ``discover_skills(directory)``            -> list[SkillInfo]
- ``catalog_prompt(skills)``                -> str   (cheap list: name + description + triggers)
- ``select_skills(provider, query, skills)`` -> list[str]  (LLM picks skill names)
- ``build_skills_prompt(query, skills, provider=None)`` -> str
      * provider given  -> LLM selection (Progressive Disclosure)
      * provider None    -> legacy trigger fallback (kept for offline use)

Agent integration (Progressive Disclosure)
------------------------------------------
- ``load_skill_catalog(skills_dir)`` -> list[SkillInfo] | None
      Called at Agent init when a skills directory is provided. Loads each
      skill's name + description + triggers (the cheap catalog). Bodies stay
      unloaded until a query actually needs them.
- ``resolve_skills(query, skills, provider)`` -> str
      Called inside run(): picks relevant skills for ``query`` (LLM-based, with
      trigger fallback) and loads/discloses only those skills' bodies.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Optional

from .types import Message


@dataclass
class SkillInfo:
    name: str
    description: str
    triggers: list[str]
    body: str

    def render(self) -> str:
        return f"### Skill: {self.name}\n{self.description}\n\n{self.body}"


_FRONT_RE = re.compile(r"---\n(.*?)\n---", re.DOTALL)


def _parse(path: str) -> Optional[SkillInfo]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return None
    m = _FRONT_RE.match(text)
    triggers: list[str] = []
    description = ""
    if m:
        for line in m.group(1).splitlines():
            if line.lower().startswith("description:"):
                description = line.split(":", 1)[1].strip()
            elif line.lower().startswith("triggers:"):
                raw = line.split(":", 1)[1].strip()
                triggers = [t.strip() for t in raw.strip("[]").split(",") if t.strip()]
        body = text[m.end():].strip()
    else:
        body = text.strip()
    name = os.path.splitext(os.path.basename(path))[0]
    return SkillInfo(name=name, description=description, triggers=triggers, body=body)


def discover_skills(directory: str) -> list[SkillInfo]:
    if not os.path.isdir(directory):
        return []
    skills = []
    for fn in sorted(os.listdir(directory)):
        if fn.endswith(".md"):
            s = _parse(os.path.join(directory, fn))
            if s:
                skills.append(s)
    return skills


# ---------------------------------------------------------------------------
# Stage 1: cheap catalog (no skill bodies) -> shown to the LLM for selection
# ---------------------------------------------------------------------------

def catalog_prompt(skills: list[SkillInfo]) -> str:
    """Render a compact catalog: one line per skill, body omitted.

    This is what the LLM sees when choosing which skills apply, keeping the
    selection call cheap even with many skills available.
    """
    if not skills:
        return ""
    lines = ["Available skills (name | description | example triggers):"]
    for s in skills:
        trig = ", ".join(s.triggers) if s.triggers else "-"
        lines.append(f"- {s.name} | {s.description} | triggers: {trig}")
    return "\n".join(lines)


_SELECT_SYSTEM = (
    "You are a skill router. Given a user request and a catalog of available "
    "skills, decide which skills (if any) are relevant to fulfilling the "
    "request. Respond ONLY with a JSON object of the form "
    '{"skills": ["skill_name", ...]}. Use an empty list if none apply. '
    "Match by meaning, not just exact keywords."
)


def select_skills(provider, query: str, skills: list[SkillInfo]) -> list[str]:
    """Ask the LLM to pick relevant skill names for ``query``.

    Progressive Disclosure step 1: the model only sees the catalog, never the
    full skill bodies. Returns the chosen skill *names* (validated against the
    known set). On any failure it returns an empty list so callers can fall
    back to the trigger-based heuristic.
    """
    if not skills:
        return []
    try:
        resp = provider.complete(_selection_request(query, skills))
    except Exception:
        return []
    return _parse_selection(resp.text(), {s.name for s in skills})


async def aselect_skills(provider, query: str, skills: list[SkillInfo]) -> list[str]:
    """Async variant of :func:`select_skills`."""
    if not skills:
        return []
    try:
        resp = await provider.acomplete(_selection_request(query, skills))
    except Exception:
        return []
    return _parse_selection(resp.text(), {s.name for s in skills})


def _selection_request(query: str, skills: list[SkillInfo]):
    # No session_id on purpose: this side question is not part of the
    # conversation, and an LLM router would take it for a new user turn.
    from .llm import LlmRequest
    from .types import ContentItem
    return LlmRequest(
        messages=[
            Message(role="system", content=[ContentItem.text_item(_SELECT_SYSTEM)]),
            Message(role="user", content=[ContentItem.text_item(
                f"{catalog_prompt(skills)}\n\nUser request: {query}\n\nReturn the JSON now."
            )]),
        ],
        temperature=0.0,
        max_tokens=512,
    )


def _parse_selection(text: str, known: set[str]) -> list[str]:
    """Extract valid skill names from the LLM's JSON reply."""
    if not text:
        return []
    # Be tolerant: find the first {...} block in case the model adds prose.
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    names = data.get("skills") if isinstance(data, dict) else None
    if not isinstance(names, list):
        return []
    return [n for n in names if n in known]


# ---------------------------------------------------------------------------
# Stage 2: disclose selected skills' full bodies into the system prompt
# ---------------------------------------------------------------------------

def _render_selected(skills: list[SkillInfo], names: list[str]) -> str:
    chosen = [s for s in skills if s.name in set(names)]
    if not chosen:
        return ""
    return "Relevant skills:\n\n" + "\n\n".join(s.render() for s in chosen)


def build_skills_prompt(
    query: str,
    skills: list[SkillInfo],
    provider=None,
) -> str:
    """Build the skill block for the agent's system prompt.

    - If ``provider`` is supplied, uses LLM-based selection (Progressive
      Disclosure): only the chosen skills' bodies are disclosed.
    - If ``provider`` is None, falls back to the legacy trigger substring
      match so the feature works fully offline.
    """
    if not skills:
        return ""
    if provider is not None:
        names = select_skills(provider, query, skills)
        if names:
            return _render_selected(skills, names)
        # Fall through to trigger heuristic if the LLM picked nothing, so we
        # never lose a clearly-keyworded skill.
    return generate_skills_prompt(query, skills)


def generate_skills_prompt(query: str, skills: list[SkillInfo]) -> str:
    """Legacy trigger-based matcher (offline fallback)."""
    q = query.lower()
    matched = [s for s in skills if any(t.lower() in q for t in s.triggers)]
    if not matched:
        return ""
    return _render_selected(matched, [s.name for s in matched])


# ---------------------------------------------------------------------------
# Agent integration: catalog at init, resolve (load bodies) at run time
# ---------------------------------------------------------------------------

def load_skill_catalog(skills_dir: Optional[str]) -> Optional[list[SkillInfo]]:
    """Load the skill catalog (name + description + triggers) at Agent init.

    Returns ``None`` when no directory is given or it has no skill files, so the
    Agent can skip skill handling entirely. Skill bodies are NOT loaded here --
    that only happens in ``resolve_skills`` when a query needs them.
    """
    if not skills_dir:
        return None
    skills = discover_skills(skills_dir)
    return skills if skills else None


def resolve_skills(query: str, skills: list[SkillInfo], provider) -> str:
    """Pick and load the relevant skills for ``query`` (run time).

    Uses LLM-based selection (Progressive Disclosure) when ``provider`` is
    available, falling back to the trigger heuristic. Only the chosen skills'
    bodies are disclosed and rendered into a prompt block. Returns "" if no
    skill applies.
    """
    if not skills:
        return ""
    if provider is not None:
        names = select_skills(provider, query, skills)
        if names:
            return _render_selected(skills, names)
    # Offline / LLM-picked-nothing fallback: trigger substring match.
    return generate_skills_prompt(query, skills)


async def aresolve_skills(query: str, skills: list[SkillInfo], provider) -> str:
    """Async variant of :func:`resolve_skills`."""
    if not skills:
        return ""
    if provider is not None:
        names = await aselect_skills(provider, query, skills)
        if names:
            return _render_selected(skills, names)
    return generate_skills_prompt(query, skills)

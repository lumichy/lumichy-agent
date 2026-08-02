"""Skill discovery.

Skills are markdown files with a YAML-ish front matter describing when to use
them. Atlas auto-loads skills from a directory and injects matching ones into
the system prompt based on the user query (similar intent to scratch_agents'
skills but with semantic tag matching).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Optional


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


def generate_skills_prompt(query: str, skills: list[SkillInfo]) -> str:
    q = query.lower()
    matched = [s for s in skills if any(t.lower() in q for t in s.triggers)]
    if not matched:
        return ""
    return "Relevant skills:\n\n" + "\n\n".join(s.render() for s in matched)

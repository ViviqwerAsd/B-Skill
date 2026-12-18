"""Shared prompt rendering, XML validation and one-call skill generation."""

from __future__ import annotations

import json
import os
import re
import urllib.request
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
FIELDS = {"name", "description", "trigger", "procedure", "key_checks", "avoid", "finish"}


def parse_skill(text: str) -> dict[str, str]:
    """Accept one plain-text XML record with exactly the seven skill fields."""
    text = text.strip()
    if not text.startswith("<Skill>") or not text.endswith("</Skill>"):
        raise ValueError("Expected a single <Skill>...</Skill> block")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise ValueError("Malformed skill XML") from exc
    if len(root) != len(FIELDS) or {node.tag for node in root} != FIELDS:
        raise ValueError("Expected each of the seven skill fields exactly once")
    if (root.text or "").strip() or any(len(n) or n.attrib or (n.tail or "").strip() for n in root):
        raise ValueError("Skill fields must be plain text")
    fields = {node.tag: (node.text or "").strip() for node in root}
    if not all(fields.values()) or not re.fullmatch("[a-z0-9-]+", fields["name"]):
        raise ValueError("Empty skill field or invalid skill name")
    return fields


@lru_cache(maxsize=2)
def _template(revision: bool) -> tuple[str, str]:
    path = PROMPTS / ("skill_revision.txt" if revision else "skill_creation.txt")
    system, user = path.read_text(encoding="utf-8").strip().split("\n\nUser:\n")
    return system.split("\n", 1)[1], user


def messages_for(trajectory: str, previous_skill: str | None = None) -> list[dict[str, str]]:
    """Use the same prefix for teacher targets, SFT, GRPO and inference."""
    if not trajectory.strip():
        raise ValueError("An input trajectory is required")
    system, user = _template(previous_skill is not None)
    if previous_skill is not None:
        parse_skill(previous_skill)
    user = user.replace("[Existing B-Skill]", "{old}").replace("[Compacted Trajectory]", "{trace}")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user.format(old=previous_skill, trace=trajectory.strip())},
    ]


def generate(
    messages: list[dict[str, str]],
    *,
    api: str,
    model: str,
    temperature: float = 0.4,
    max_tokens: int = 4096,
    timeout: int = 240,
) -> str:
    """Make a single OpenAI-compatible chat request; no selection on test outcomes."""
    body = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {"Content-Type": "application/json"}
    if key := os.getenv("BSKILL_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(api, data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        message = json.load(response)["choices"][0]["message"]
    text = (message["content"] or "").strip()
    parse_skill(text)
    return text

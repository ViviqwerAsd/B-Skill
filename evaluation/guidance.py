"""Frozen guidance: one document per run or a preassigned document per test ID."""

from __future__ import annotations

import json
from pathlib import Path

from bskill.skills import parse_skill


def load_guidance(method: str, path: str | None):
    """For a mapping, fail on missing tasks rather than silently scoring no skill."""
    if method not in {"bskill", "trajectory", "prompted"}:
        if path:
            raise ValueError("--skill-file is only for bskill, trajectory or prompted")
        return lambda task_id: ""
    if not path:
        raise ValueError(f"{method} requires --skill-file")
    file = Path(path)
    text = file.read_text(encoding="utf-8").strip()
    by_id = json.loads(text) if file.suffix == ".json" else {"*": text}
    if not isinstance(by_id, dict) or not by_id:
        raise ValueError("Expected a nonempty JSON map from task IDs to guidance")
    for document in by_id.values():
        if not isinstance(document, str) or not document.strip():
            raise ValueError("Guidance must be a nonempty string")
        if method == "bskill":
            parse_skill(document)
    if file.suffix == ".json":
        return lambda task_id: by_id[str(task_id)]
    return lambda task_id: text


def with_guidance(prompt: str, document: str) -> str:
    if not document:
        return prompt
    return f"## Retrieved Relevant Experience\n\n{document}\n\n## Current Progress\n\n{prompt}"

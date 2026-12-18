"""Create or revise one skill with a served generator checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .skills import generate, messages_for
from .trajectories import compact_appworld, compact_steps, compact_tau2, compact_webshop


def read_trajectory(path: Path, row: int) -> str:
    if path.suffix != ".jsonl":
        return path.read_text(encoding="utf-8")
    with path.open(encoding="utf-8") as stream:
        obj = json.loads(next(line for i, line in enumerate(stream) if i == row))
    if "compacted" in obj:
        return obj["compacted"]
    dataset = obj["dataset"]
    if dataset in ("webshop", "appworld", "tau2-telecom"):
        compactor = {"webshop": compact_webshop, "appworld": compact_appworld, "tau2-telecom": compact_tau2}
        item = compactor[dataset]("source", row, obj)
    else:
        item = compact_steps("source", row, obj, dataset)
    if item is None or obj.get("error"):
        raise ValueError("Cannot generate from a failed model request or environment error")
    return item["compacted"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path, help="Compacted text or a source rollout JSONL")
    parser.add_argument("--row", type=int, default=0, help="Zero-based JSONL line")
    parser.add_argument("--previous-skill", type=Path, help="XML to revise instead of creating a skill")
    parser.add_argument("--preview", action="store_true", help="Print the prompt without calling a model")
    parser.add_argument("--api", default="http://127.0.0.1:8000/v1/chat/completions")
    parser.add_argument("--model", default="bskill", help="Served generator name")
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    old = args.previous_skill.read_text(encoding="utf-8").strip() if args.previous_skill else None
    try:
        trace = read_trajectory(args.trajectory, args.row)
    except StopIteration:
        parser.error("Requested row is outside the trajectory file")
    messages = messages_for(trace, old)
    if args.preview:
        print(json.dumps(messages, ensure_ascii=False, indent=2))
        return
    skill = generate(messages, api=args.api, model=args.model, temperature=args.temperature)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(skill + "\n", encoding="utf-8")
    else:
        print(skill)


if __name__ == "__main__":
    main()

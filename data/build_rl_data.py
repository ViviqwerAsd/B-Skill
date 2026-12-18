#!/usr/bin/env python3
"""Convert mixed B-Skill RL JSONL records to verl parquet files."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from data.generate_skills import read_jsonl


def render_qwen_prefix(messages: list[dict[str, str]]) -> str:
    """Render the chat prefix used by Qwen2.5 during SFT and RL."""
    parts = []
    for message in messages:
        parts.append(f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def normalize(row: dict[str, Any], index: int) -> dict[str, Any]:
    messages = row.get("prompt")
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"row {index} has no prompt messages")
    extra = dict(row.get("extra_info") or {})
    extra["index"] = index
    extra["sft_prompt"] = render_qwen_prefix(messages)
    return {
        "data_source": row.get("data_source", "bskill"),
        "prompt": messages,
        "ability": row.get("ability", "bskill"),
        "reward_model": row.get("reward_model", {"style": "bskill", "ground_truth": None}),
        "extra_info": extra,
    }


def split_contexts(rows: list[dict], validation_rows: int, seed: int):
    """Keep repeated source IDs out of the opposite split."""
    if validation_rows < 1:
        raise ValueError("Expected a positive validation size")
    groups = {}
    for row in rows:
        info = row["extra_info"]
        groups.setdefault((info["dataset"], info["task_id"]), []).append(row)
    if len(groups) < 2:
        raise ValueError("Need at least two distinct RL tasks for train/validation")
    rng = random.Random(seed)
    keys = sorted(groups)
    rng.shuffle(keys)
    limit = min(validation_rows, max(1, len(rows) // 20))
    train, validation = [], []
    for key in keys:
        (validation if len(validation) < limit else train).extend(groups[key])
    if not train:
        raise ValueError("Insufficient source tasks left for training")
    rng.shuffle(train)
    return train, validation


def main() -> None:
    import pandas as pd

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Mixed RL JSONL")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--validation-rows", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260706)
    args = parser.parse_args()

    rows = [normalize(row, index) for index, row in enumerate(read_jsonl(Path(args.input)))]
    train, validation = split_contexts(rows, args.validation_rows, args.seed)

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(train).to_parquet(output / "train.parquet", index=False)
    pd.DataFrame(validation).to_parquet(output / "val.parquet", index=False)
    report = {
        "input_rows": len(rows),
        "train_rows": len(train),
        "validation_rows": len(validation),
        "seed": args.seed,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()

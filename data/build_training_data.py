"""Build mixed SFT messages and verl contexts from teacher-written JSONL."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from bskill.skills import messages_for, parse_skill
from data.generate_skills import read_jsonl


def training_row(row: dict, stage: str) -> dict:
    old = row.get("previous_skill")
    kind = "update" if old is not None else "create"
    if old is not None and str(row["previous_task_id"]) == str(row["task_id"]):
        raise ValueError("Revisions require a new task")
    messages = messages_for(row["compacted"], old)
    if stage == "sft":
        parse_skill(row["skill"])
        return {"messages": messages + [{"role": "assistant", "content": row["skill"]}]}
    if stage != "rl":
        raise ValueError("Expected stage sft or rl")
    # Do not copy teacher targets or their likelihoods into on-policy contexts.
    info = {key: row[key] for key in ("source", "dataset", "record_index", "task_id")}
    info.update(
        task_type=kind,
        task_id=str(row["task_id"]),
        previous_skill=old,
        target_model=row.get("target_model", row["source"]),
        seed=row.get("seed", 0),
    )
    return {
        "data_source": "bskill_" + row["dataset"],
        "prompt": messages,
        "ability": kind,
        "reward_model": {"style": "rule", "ground_truth": ""},
        "extra_info": info,
    }


def build(rows: list[dict], out_dir: Path, sft_ratio: float, seed: int) -> dict:
    # Keep contexts sharing a source task together, across models and methods.
    keys = sorted({(r["dataset"], str(r["task_id"])) for r in rows})
    if not 0 <= sft_ratio <= 1 or not keys:
        raise ValueError("Expected nonempty inputs and an SFT ratio in [0, 1]")
    rng = random.Random(seed)
    rng.shuffle(keys)
    sft_keys = set(keys[: int(len(keys) * sft_ratio)])
    counts = {"sft": Counter(), "rl": Counter()}
    out_dir.mkdir(parents=True, exist_ok=True)
    rng.shuffle(rows)
    with (
        (out_dir / "sft.jsonl").open("w", encoding="utf-8") as sft,
        (out_dir / "rl.jsonl").open("w", encoding="utf-8") as rl,
    ):
        for row in rows:
            stage = "sft" if (row["dataset"], str(row["task_id"])) in sft_keys else "rl"
            task = "update" if row.get("previous_skill") is not None else "create"
            counts[stage][f"{row['dataset']}/{task}"] += 1
            record = training_row(row, stage)
            print(json.dumps(record, ensure_ascii=False), file=sft if stage == "sft" else rl)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True, type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("prepared"))
    parser.add_argument("--sft-ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = [r for path in args.inputs for r in read_jsonl(path)]
    counts = build(rows, args.out_dir, args.sft_ratio, args.seed)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()

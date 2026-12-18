#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def std(values: list[float]) -> float | None:
    return stdev(values) if len(values) > 1 else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    by_seed: dict[tuple[str, str, int], list[dict]] = defaultdict(list)

    for path in run_dir.glob("raw/*/*/seed*/*.jsonl"):
        parts = path.relative_to(run_dir / "raw").parts
        model_key, method, seed_part = parts[:3]
        seed = int(seed_part.replace("seed", ""))
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("method") != method or rec.get("seed") != seed:
                    raise ValueError(f"Method or seed does not match directory: {path}")
                by_seed[(model_key, method, seed)].append(rec)

    if not by_seed:
        parser.error("No records at raw/<model>/<method>/seed<seed>/*.jsonl")
    rows = []
    for (model_key, method, seed), records in sorted(by_seed.items()):
        valid = [r for r in records if "error" not in r]
        if not valid or len({r["task_index"] for r in valid}) != len(valid):
            raise ValueError(f"No valid tasks or duplicate tasks for {model_key}/{method}/seed{seed}")
        rewards = [float(r["final_reward"]) for r in valid]
        score = 100.0 * mean(rewards)
        succ = 100.0 * mean(reward == 1.0 for reward in rewards)
        rows.append(
            {
                "model": model_key,
                "method": method,
                "seed": seed,
                "n_total": len(records),
                "n_valid": len(valid),
                "n_error": len(records) - len(valid),
                "score": score,
                "succ": succ,
            }
        )

    summary = []
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["model"], row["method"])].append(row)

    for (model_key, method), seed_rows in sorted(grouped.items()):
        scores = [r["score"] for r in seed_rows]
        succs = [r["succ"] for r in seed_rows]
        summary.append(
            {
                "model": model_key,
                "method": method,
                "seeds": [r["seed"] for r in seed_rows],
                "n_valid_by_seed": [r["n_valid"] for r in seed_rows],
                "score_mean": mean(scores),
                "score_std": std(scores),
                "succ_mean": mean(succs),
                "succ_std": std(succs),
            }
        )

    print(json.dumps({"per_seed": rows, "summary": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Calibrate a frozen generator and serve its per-candidate SFT compatibility."""

from __future__ import annotations

import argparse
import json
import statistics
from itertools import islice
from pathlib import Path

from bskill.core import sft_compatibility
from data.build_rl_data import render_qwen_prefix
from data.generate_skills import read_jsonl


def calibration_pairs(path: Path, limit: int):
    for row in islice(read_jsonl(path), limit):
        messages = row["messages"]
        if messages[-1]["role"] != "assistant":
            raise ValueError("Calibration requires SFT rows with an assistant target")
        yield render_qwen_prefix(messages[:-1]), messages[-1]["content"]


def load_scorer(model_path: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="auto",
    ).eval()

    @torch.inference_mode()
    def score(prompt: str, candidate: str) -> float:
        # Preserve the generation boundary even if a tokenizer could merge
        # the final prompt token with the first token of the response.
        prefix = tokenizer.encode(prompt, add_special_tokens=False)
        target = tokenizer.encode(candidate, add_special_tokens=False)
        if not prefix or not target:
            raise ValueError("Nonempty prompt and candidate required")
        ids = torch.tensor([prefix + target], device=model.device)
        logits = model(input_ids=ids, use_cache=False).logits[0, len(prefix) - 1 : -1]
        loss = torch.nn.functional.cross_entropy(logits.float(), ids[0, len(prefix) :].to(logits.device))
        return -loss.item()

    return score


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--calibrate", type=Path, help="Estimate statistics from SFT JSONL and exit")
    parser.add_argument("--limit", type=int, default=256)
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument("--epsilon", type=float, default=0.01)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18300)
    args = parser.parse_args()
    score = load_scorer(args.model)
    if args.calibrate:
        values = [score(p, c) for p, c in calibration_pairs(args.calibrate, args.limit)]
        if len(values) < 2:
            parser.error("Calibration needs at least two supervised examples")
        stats = {"mu": statistics.mean(values), "sigma": statistics.pstdev(values), "n": len(values)}
        args.stats.parent.mkdir(parents=True, exist_ok=True)
        args.stats.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        return

    import uvicorn
    from fastapi import FastAPI

    stats = json.loads(args.stats.read_text(encoding="utf-8"))
    app = FastAPI()

    @app.post("/score")
    async def evaluate(request: dict[str, str]) -> dict[str, float]:
        value = score(request["prompt"], request["candidate"])
        eta = sft_compatibility(value, stats["mu"], stats["sigma"], args.epsilon)
        return {"mean_logprob": value, "eta": eta}

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

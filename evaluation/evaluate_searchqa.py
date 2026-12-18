#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from omegaconf import OmegaConf

from evaluation.guidance import load_guidance, with_guidance


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def task_token_usage(steps: list[dict[str, Any]]) -> dict[str, int]:
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    for step in steps:
        usage = step.get("usage") or {}
        step_prompt = int(usage.get("prompt_tokens") or 0)
        step_completion = int(usage.get("completion_tokens") or 0)
        step_total = int(usage.get("total_tokens") or 0)
        prompt_tokens += step_prompt
        completion_tokens += step_completion
        total_tokens += step_total or step_prompt + step_completion
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "num_model_calls": len(steps),
    }


def action_only_prompt(prompt: str) -> str:
    thinking_instruction = (
        "You should first conduct reasoning process. This process MUST be enclosed within <think> </think> tags. \n"
        "After completing your reasoning, choose only one of the following actions (do not perform both):"
    )
    return prompt.replace(
        thinking_instruction,
        "Choose exactly one of the following actions and return only the tagged action:",
    )


def chat_completion(
    api_base: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int,
    temperature: float,
    timeout: float,
    seed: int | None,
    enable_thinking: bool | None,
) -> tuple[str, dict[str, Any]]:
    if enable_thinking is False:
        prompt = action_only_prompt(prompt)
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if seed is not None:
        payload["seed"] = seed
    if enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            response = requests.post(
                api_base.rstrip("/") + "/chat/completions", json=payload, timeout=timeout
            )
            response.raise_for_status()
            data = response.json()
            break
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            if attempt == 2:
                raise
            time.sleep(attempt + 1)
    else:  # pragma: no cover
        raise RuntimeError("chat completion failed") from last_error
    message = data["choices"][0]["message"]
    return message.get("content") or message.get("reasoning") or "", data


def normalize_env_kwargs(value: Any, row: pd.Series) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    reward_model = row.get("reward_model")
    if isinstance(reward_model, dict) and "ground_truth" in reward_model:
        ground_truth = reward_model["ground_truth"]
    else:
        ground_truth = row.get("golden_answers", [])
    return {
        "ground_truth": ground_truth,
        "question": row.get("question") or row.get("extra_info", {}).get("question", ""),
        "data_source": row.get("data_source", "unknown"),
    }


def build_manager(args: argparse.Namespace, batch_size: int):
    from agent_system.environments.env_manager import SearchEnvironmentManager
    from agent_system.environments.env_package.search import (
        build_search_envs,
        search_projection,
    )

    env_config = OmegaConf.create(
        {
            "max_steps": args.max_steps,
            "search": {
                "search_url": args.search_url,
                "topk": args.search_topk,
                "timeout": args.search_timeout,
                "log_requests": False,
            },
        }
    )
    envs = build_search_envs(
        seed=args.seed,
        env_num=batch_size,
        group_n=1,
        is_train=False,
        env_config=env_config,
    )
    cfg_dict: dict[str, Any] = {
        "env": {
            "history_length": args.history_length,
            "use_skills_only_memory": args.method == "skillrl",
        }
    }
    if args.method == "skillrl":
        cfg_dict["env"]["skills_only_memory"] = {
            "skills_json_path": args.skillrl_skills_json,
            "top_k": args.skill_top_k,
            "retrieval_mode": "template",
        }
    config = OmegaConf.create(cfg_dict)
    return SearchEnvironmentManager(envs, search_projection, config)


def call_batch(
    args: argparse.Namespace, prompts: list[str], step_seed_base: int
) -> list[tuple[str, dict[str, Any] | None, str | None]]:
    results: list[tuple[str, dict[str, Any] | None, str | None]] = [("", None, None)] * len(prompts)
    api_bases = [base.strip() for base in args.api_base.split(",") if base.strip()]
    if not api_bases:
        raise ValueError("--api-base must contain at least one endpoint")

    def one(i: int, prompt: str) -> tuple[int, str, dict[str, Any] | None, str | None]:
        try:
            text, raw = chat_completion(
                api_bases[i % len(api_bases)],
                args.model,
                prompt,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                timeout=args.timeout,
                seed=step_seed_base + i,
                enable_thinking=args.enable_thinking,
            )
            return i, text, raw, None
        except Exception as exc:  # noqa: BLE001
            return i, "", None, f"{type(exc).__name__}: {exc}"

    with ThreadPoolExecutor(max_workers=max(1, args.model_concurrency)) as ex:
        futs = [ex.submit(one, i, p) for i, p in enumerate(prompts)]
        for fut in as_completed(futs):
            i, text, raw, err = fut.result()
            results[i] = (text, raw, err)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-base", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--method", choices=["no_skill", "bskill", "trajectory", "prompted", "skillrl"], required=True
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--data-file", required=True)
    parser.add_argument("--split", choices=["train", "dev", "test"], default="test")
    parser.add_argument("--skillrl-skills-json", default="")
    parser.add_argument("--skill-file", help="XML, baseline text, or a JSON map keyed by target ID")
    parser.add_argument("--search-url", default="http://127.0.0.1:8030/retrieve")
    parser.add_argument("--search-topk", type=int, default=3)
    parser.add_argument("--search-timeout", type=float, default=30)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--history-length", type=int, default=4)
    parser.add_argument("--skill-top-k", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=700)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--model-concurrency", type=int, default=8)
    thinking = parser.add_mutually_exclusive_group()
    thinking.add_argument("--enable-thinking", action="store_true", dest="enable_thinking")
    thinking.add_argument("--disable-thinking", action="store_false", dest="enable_thinking")
    parser.set_defaults(enable_thinking=False)
    args = parser.parse_args()
    guidance = load_guidance(args.method, args.skill_file)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(args.data_file)
    end = len(df) if args.limit is None else min(len(df), args.start + args.limit)
    rows = df.iloc[args.start : end]

    with out_path.open("a", encoding="utf-8") as fout:
        offset = 0
        while offset < len(rows):
            batch_df = rows.iloc[offset : offset + args.batch_size]
            env_kwargs = [normalize_env_kwargs(row.get("env_kwargs"), row) for _, row in batch_df.iterrows()]
            current_bs = len(env_kwargs)
            manager = build_manager(args, current_bs)
            records: list[dict[str, Any]] = []
            try:
                obs, _ = manager.reset(env_kwargs)
                dones = [False] * current_bs
                last_rewards = [0.0] * current_bs
                for i, kw in enumerate(env_kwargs):
                    records.append(
                        {
                            "dataset": "search",
                            "split": args.split,
                            "model": args.model,
                            "method": args.method,
                            "seed": args.seed,
                            "row_index": int(args.start + offset + i),
                            "question": kw.get("question", ""),
                            "ground_truth": kw.get("ground_truth"),
                            "data_source": kw.get("data_source", "unknown"),
                            "steps": [],
                        }
                    )
                for step in range(args.max_steps):
                    active_indices = [i for i, done in enumerate(dones) if not done]
                    if not active_indices:
                        break
                    prompts = [
                        with_guidance(obs["text"][i], guidance(records[i]["row_index"]))
                        for i in active_indices
                    ]
                    outputs = call_batch(
                        args, prompts, args.seed * 1000000 + (args.start + offset) * 100 + step * 10
                    )
                    raw_actions = [""] * current_bs
                    for pos, env_i in enumerate(active_indices):
                        text, raw_response, err = outputs[pos]
                        raw_actions[env_i] = text
                        records[env_i]["steps"].append(
                            {
                                "step": step,
                                "prompt": prompts[pos],
                                "raw_model_output": text,
                                "request_error": err,
                                "usage": (raw_response or {}).get("usage", {}),
                            }
                        )
                    next_obs, rewards, step_dones, step_infos = manager.step(raw_actions)
                    for i in active_indices:
                        last_rewards[i] = float(rewards[i])
                        records[i]["steps"][-1].update(
                            {
                                "reward": float(rewards[i]),
                                "done": bool(step_dones[i]),
                                "info": json_safe(step_infos[i]),
                                "parsed_action_valid": bool(step_infos[i].get("is_action_valid", False)),
                            }
                        )
                        if step_dones[i]:
                            dones[i] = True
                    obs = next_obs
                for i, rec in enumerate(records):
                    rec.update(
                        {
                            "final_reward": last_rewards[i],
                            "success": bool(last_rewards[i] >= 1.0),
                            "done": bool(dones[i]),
                            "num_steps": len(rec["steps"]),
                            **task_token_usage(rec["steps"]),
                        }
                    )
                    fout.write(json.dumps(json_safe(rec), ensure_ascii=False) + "\n")
                fout.flush()
            except Exception as exc:  # noqa: BLE001
                error_record = {
                    "dataset": "search",
                    "model": args.model,
                    "method": args.method,
                    "seed": args.seed,
                    "start": int(args.start + offset),
                    "error": type(exc).__name__,
                    "error_message": str(exc),
                }
                fout.write(json.dumps(json_safe(error_record), ensure_ascii=False) + "\n")
                fout.flush()
            finally:
                try:
                    manager.envs.close()
                except Exception:
                    pass
            offset += args.batch_size


if __name__ == "__main__":
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    main()

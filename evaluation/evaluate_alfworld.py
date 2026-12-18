#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests
from omegaconf import OmegaConf

from evaluation.guidance import load_guidance, with_guidance

TASK_TYPES = [
    "pick_and_place",
    "pick_two_obj_and_place",
    "look_at_obj_in_light",
    "pick_heat_then_place_in_recep",
    "pick_cool_then_place_in_recep",
    "pick_clean_then_place_in_recep",
]


def episode_batch_ids(episodes: int, batch_size: int, offset: int = 0) -> list[int]:
    return list(range(offset, offset + math.ceil(episodes / batch_size)))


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
        "You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags. \n"
        "Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags."
    )
    return prompt.replace(
        thinking_instruction,
        "Choose one admissible action for the current step and return only <action>your action</action>.",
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


def classify_gamefile(gamefile: str | None) -> str:
    gamefile = gamefile or ""
    for task_type in TASK_TYPES:
        if task_type in gamefile:
            return task_type
    return "other"


def build_manager(args: argparse.Namespace, batch_size: int, batch_id: int):
    import ray
    from agent_system.environments.env_manager import AlfWorldEnvironmentManager
    from agent_system.environments.env_package.alfworld import (
        alfworld_projection,
        build_alfworld_envs,
    )

    if not ray.is_initialized():
        ray.init(
            num_cpus=max(2, math.ceil(batch_size * args.num_cpus_per_env) + 2),
            include_dashboard=False,
            ignore_reinit_error=True,
            log_to_driver=False,
        )

    repo = Path(args.skillrl_repo)
    alf_config_path = repo / "agent_system/environments/env_package/alfworld/configs/config_tw.yaml"
    env_kwargs = {"eval_dataset": args.eval_dataset}
    resources_per_worker = {"num_cpus": args.num_cpus_per_env, "num_gpus": 0.0}
    envs = build_alfworld_envs(
        str(alf_config_path),
        seed=args.seed + batch_id * args.batch_size,
        env_num=batch_size,
        group_n=1,
        is_train=False,
        env_kwargs=env_kwargs,
        resources_per_worker=resources_per_worker,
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
    projection = alfworld_projection
    if args.enable_thinking is False:

        def projection(actions: list[str], action_pools: list[list[str]]):
            originals = list(actions)
            projected, valids = alfworld_projection(actions, action_pools)
            for i, original in enumerate(originals):
                lowered = original.lower()
                has_action = "<action>" in lowered and "</action>" in lowered
                valids[i] = int(has_action and not re.search(r"[\u4e00-\u9fff]", original))
            return projected, valids

    config = OmegaConf.create(cfg_dict)
    return AlfWorldEnvironmentManager(envs, projection, config)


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
    parser.add_argument("--skillrl-repo", default="")
    parser.add_argument("--skillrl-skills-json", default="")
    parser.add_argument("--skill-file", help="XML, baseline text, or a JSON map keyed by target ID")
    parser.add_argument(
        "--eval-dataset",
        default="eval_in_distribution",
        choices=["eval_in_distribution", "eval_out_of_distribution"],
    )
    parser.add_argument("--episodes", type=int, default=134)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--batch-id-offset", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--history-length", type=int, default=4)
    parser.add_argument("--skill-top-k", type=int, default=6)
    parser.add_argument("--num-cpus-per-env", type=float, default=0.05)
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=512)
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
    batch_ids = episode_batch_ids(args.episodes, args.batch_size, args.batch_id_offset)
    written = 0

    with out_path.open("a", encoding="utf-8") as fout:
        for batch_id in batch_ids:
            current_bs = min(args.batch_size, args.episodes - written)
            if current_bs <= 0:
                break
            manager = build_manager(args, current_bs, batch_id)
            records: list[dict[str, Any]] = []
            try:
                obs, infos = manager.reset({})
                dones = [False] * current_bs
                last_rewards = [0.0] * current_bs
                for i in range(current_bs):
                    gamefile = infos[i].get("extra.gamefile")
                    task = getattr(manager, "tasks", [""] * current_bs)[i]
                    records.append(
                        {
                            "dataset": "alfworld",
                            "model": args.model,
                            "method": args.method,
                            "seed": args.seed,
                            "batch_id": batch_id,
                            "episode_in_batch": i,
                            "eval_dataset": args.eval_dataset,
                            "split": args.eval_dataset,
                            "task": task,
                            "gamefile": gamefile,
                            "task_type": classify_gamefile(gamefile),
                            "steps": [],
                        }
                    )
                for step in range(args.max_steps):
                    active_indices = [i for i, done in enumerate(dones) if not done]
                    if not active_indices:
                        break
                    prompts = [
                        with_guidance(obs["text"][i], guidance(records[i]["gamefile"]))
                        for i in active_indices
                    ]
                    outputs = call_batch(args, prompts, args.seed * 1000000 + batch_id * 10000 + step * 100)
                    raw_actions = ["None"] * current_bs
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
                    won = False
                    if rec["steps"]:
                        won = bool(rec["steps"][-1].get("info", {}).get("won", False))
                    rec.update(
                        {
                            "final_reward": last_rewards[i],
                            "success": won,
                            "done": bool(dones[i]),
                            "num_steps": len(rec["steps"]),
                            **task_token_usage(rec["steps"]),
                        }
                    )
                    fout.write(json.dumps(json_safe(rec), ensure_ascii=False) + "\n")
                    written += 1
                fout.flush()
            except Exception as exc:  # noqa: BLE001
                error_record = {
                    "dataset": "alfworld",
                    "model": args.model,
                    "method": args.method,
                    "seed": args.seed,
                    "batch_id": batch_id,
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
                try:
                    import ray

                    if ray.is_initialized():
                        ray.shutdown()
                except Exception:
                    pass
            time.sleep(0.2)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    main()

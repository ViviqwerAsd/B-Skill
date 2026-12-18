#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import requests

from evaluation.guidance import load_guidance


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
        "You should first reason step-by-step about the current situation, then think carefully which admissible action best advances the shopping goal. "
        "This reasoning process MUST be enclosed within <think> </think> tags.\n"
        "Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags."
    )
    return prompt.replace(
        thinking_instruction,
        "Choose one admissible action for the current step and return only <action>your action</action>.",
    )


def chat_completion(
    api_base: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float,
    timeout: float,
    seed: int | None,
    enable_thinking: bool | None,
) -> tuple[str, dict[str, Any]]:
    if enable_thinking is False:
        messages = [
            {**message, "content": action_only_prompt(message.get("content", ""))} for message in messages
        ]
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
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


def compact_actions(actions: Any) -> dict[str, Any]:
    if isinstance(actions, dict):
        clickables = actions.get("clickables", [])
        return {
            "has_search_bar": bool(actions.get("has_search_bar", False)),
            "clickables": list(clickables)[:100],
            "num_clickables": len(clickables),
        }
    try:
        values = list(actions)
    except TypeError:
        return {"raw": str(actions)}
    return {"values": values[:100], "num_values": len(values)}


def format_available_actions(actions: Any) -> list[str]:
    if isinstance(actions, dict):
        formatted: list[str] = []
        if actions.get("has_search_bar", False):
            formatted.append("search[<your query>]")
        for value in actions.get("clickables", []):
            formatted.append(f"click[{value}]")
        return formatted
    try:
        return [str(value) for value in actions]
    except TypeError:
        return [str(actions)]


def parse_action(text: str, actions: Any, *, require_thinking: bool = True) -> tuple[str, str, bool]:
    original_str = text or ""
    projected = original_str.lower()
    valid = 0

    start_tag = "<action>"
    end_tag = "</action>"
    start_idx = projected.find(start_tag)
    end_idx = projected.find(end_tag)
    try:
        if start_idx == -1 or end_idx == -1:
            projected = projected[-20:]
            return projected, "official_projection", False

        projected = projected[start_idx + len(start_tag) : end_idx].strip().lower()
        valid = 1
    except Exception:
        projected = projected[-20:]

    think_start_idx = original_str.find("<think>")
    think_end_idx = original_str.find("</think>")
    if require_thinking and (think_start_idx == -1 or think_end_idx == -1):
        valid = 0

    if re.search(r"[\u4e00-\u9fff]", original_str):
        valid = 0

    return projected, "official_projection", bool(valid)


class SkillRLRetriever:
    def __init__(self, path: str, top_k: int = 6, task_specific_top_k: int | None = None) -> None:
        with open(path, encoding="utf-8") as f:
            self.skills = json.load(f)
        self.top_k = top_k
        self.task_specific_top_k = task_specific_top_k

    def _detect_task_type(self, task_description: str) -> str:
        task_specific = self.skills.get("task_specific_skills", {})
        goal = task_description.lower()
        if any(
            kw in goal
            for kw in [
                "shirt",
                "dress",
                "jacket",
                "pant",
                "coat",
                "sweater",
                "blouse",
                "clothing",
                "clothes",
                "t-shirt",
            ]
        ):
            return "apparel"
        if any(kw in goal for kw in ["shoe", "boot", "sneaker", "sandal", "heel", "slipper", "footwear"]):
            return "footwear"
        if any(
            kw in goal
            for kw in [
                "laptop",
                "phone",
                "computer",
                "tablet",
                "charger",
                "cable",
                "headphone",
                "speaker",
                "camera",
                "electronic",
            ]
        ):
            return "electronics"
        if any(
            kw in goal
            for kw in [
                "necklace",
                "ring",
                "bracelet",
                "earring",
                "watch",
                "jewelry",
                "bag",
                "purse",
                "wallet",
            ]
        ):
            return "accessories"
        if any(
            kw in goal
            for kw in ["furniture", "lamp", "curtain", "pillow", "bedding", "decor", "candle", "vase", "rug"]
        ):
            return "home_decor"
        if any(
            kw in goal
            for kw in [
                "cream",
                "lotion",
                "shampoo",
                "conditioner",
                "moisturizer",
                "serum",
                "makeup",
                "beauty",
                "vitamin",
                "supplement",
            ]
        ):
            return "beauty_health"
        return "other" if "other" in task_specific else next(iter(task_specific), "unknown")

    def retrieve_text(self, task_description: str) -> str:
        task_type = self._detect_task_type(task_description)
        general = self.skills.get("general_skills", [])[: self.top_k]
        task_skills = self.skills.get("task_specific_skills", {}).get(task_type, [])
        if self.task_specific_top_k is not None:
            task_skills = task_skills[: self.task_specific_top_k]
        mistakes = self.skills.get("common_mistakes", [])[:5]

        sections: list[str] = []
        if general:
            lines = ["### General Principles"]
            for skill in general:
                lines.append(f"- {skill.get('title', '')}: {skill.get('principle', '')}")
            sections.append("\n".join(lines))
        if task_skills:
            lines = [f"### {task_type.replace('_', ' ').title()} Skills"]
            for skill in task_skills:
                line = f"- {skill.get('title', '')}: {skill.get('principle', '')}"
                when = skill.get("when_to_apply", "")
                if when:
                    line += f" Apply when: {when}"
                lines.append(line)
            sections.append("\n".join(lines))
        if mistakes:
            lines = ["### Mistakes to Avoid"]
            for mistake in mistakes:
                desc = mistake.get("description", "")
                fix = mistake.get("how_to_avoid", "")
                if desc:
                    lines.append(f"- Do not: {desc}" + (f" Instead: {fix}" if fix else ""))
            sections.append("\n".join(lines))
        return "\n\n".join(sections)


def load_d2skill_text(path: str | None) -> str:
    if not path:
        raise ValueError("D2Skill requires a trained task/step skillbank JSON path; none was provided.")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, str):
        return data
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        items = data.get("task_skills") or data.get("step_skills") or data.get("skills") or []
    else:
        items = []
    if not items:
        raise ValueError(f"D2Skill skillbank is empty or unsupported: {path}")
    lines = ["### D2Skill Retrieved Skills"]
    for item in items[:20]:
        if isinstance(item, dict):
            title = item.get("title") or item.get("skill_id") or item.get("name") or "skill"
            principle = item.get("principle") or item.get("content") or item.get("description") or ""
            when = item.get("when_to_apply") or item.get("retrieval_obs") or ""
            lines.append(f"- {title}: {principle}" + (f" Apply when: {when}" if when else ""))
        else:
            lines.append(f"- {item}")
    return "\n".join(lines)


def make_prompt(
    instruction: str,
    observation: str,
    actions: Any,
    step_index: int,
    action_history: list[tuple[str, str]],
    history_length: int,
    method: str,
    skill_text: str,
) -> list[dict[str, str]]:
    history_items = action_history[-history_length:]
    history = "\n".join(f"Observation: {obs[:1000]}\nAction: {act}" for obs, act in history_items) or "None"
    available_actions = "\n".join(f"'{action}'," for action in format_available_actions(actions))
    if method == "no_skill":
        content = (
            "You are an expert autonomous agent operating in the WebShop e-commerce environment.\n"
            f"Your task is to: {instruction}.\n"
            f"Prior to this step, you have already taken {step_index} step(s). "
            f"Below are the most recent {len(history_items)} observations and the corresponding actions you took: {history}\n"
            f"You are now at step {step_index + 1} and your current observation is: {observation[:5000]}.\n"
            "Your admissible actions of the current situation are:\n"
            "[\n"
            f"{available_actions}\n"
            "].\n\n"
            "Now it's your turn to take one action for the current step.\n"
            "You should first reason step-by-step about the current situation, then think carefully which admissible action best advances the shopping goal. "
            "This reasoning process MUST be enclosed within <think> </think> tags.\n"
            "Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags."
        )
    else:
        content = (
            "You are an expert autonomous agent operating in the WebShop e-commerce environment.\n"
            f"Your task is to: {instruction}.\n\n"
            "## Retrieved Relevant Experience\n\n"
            f"{skill_text}\n\n"
            "## Current Progress\n\n"
            f"Prior to this step, you have already taken {step_index} step(s). "
            f"Below are the most recent {len(history_items)} observations and the corresponding actions you took: {history}\n"
            f"You are now at step {step_index + 1} and your current observation is: {observation[:5000]}.\n"
            "Your admissible actions of the current situation are:\n"
            "[\n"
            f"{available_actions}\n"
            "].\n\n"
            "Now it's your turn to take one action for the current step.\n"
            "You should first reason step-by-step about the current situation, then think carefully which admissible action best advances the shopping goal. "
            "This reasoning process MUST be enclosed within <think> </think> tags.\n"
            "Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags."
        )

    return [
        {"role": "user", "content": content},
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-base", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--method",
        choices=["no_skill", "bskill", "trajectory", "prompted", "skillrl", "d2skill"],
        required=True,
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--skillrl-skills-json")
    parser.add_argument("--skill-file", help="XML, baseline text, or a JSON map keyed by target ID")
    parser.add_argument("--d2skill-skills-json")
    parser.add_argument("--num-products", type=int, default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--max-steps", type=int, default=15)
    parser.add_argument("--history-length", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--timeout", type=float, default=180)
    thinking = parser.add_mutually_exclusive_group()
    thinking.add_argument("--enable-thinking", action="store_true")
    thinking.add_argument("--disable-thinking", action="store_true")
    args = parser.parse_args()
    guidance = load_guidance(args.method, args.skill_file)

    random.seed(args.seed)
    enable_thinking = args.enable_thinking
    skillrl = SkillRLRetriever(args.skillrl_skills_json) if args.method == "skillrl" else None
    static_d2skill = load_d2skill_text(args.d2skill_skills_json) if args.method == "d2skill" else ""

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    from web_agent_site.envs import WebAgentTextEnv

    env = WebAgentTextEnv(observation_mode="text", num_products=args.num_products, human_goals=1)
    total_goals = len(env.server.goals)
    end = total_goals if args.limit is None else min(total_goals, args.start + args.limit)

    with out_path.open("a", encoding="utf-8") as fout:
        for task_index in range(args.start, end):
            started = time.time()
            record: dict[str, Any] = {
                "dataset": "webshop",
                "model": args.model,
                "method": args.method,
                "seed": args.seed,
                "task_index": task_index,
                "split": "test" if task_index < 500 else "dev" if task_index < 1500 else "train",
                "total_goals": total_goals,
                "steps": [],
            }
            try:
                observation, _ = env.reset(session=task_index)
                instruction = env.instruction_text
                session = env.server.user_sessions[env.session]
                goal = session.get("goal", {})
                skill_text = guidance(task_index)
                if skillrl is not None:
                    skill_text = skillrl.retrieve_text(instruction)
                elif args.method == "d2skill":
                    skill_text = static_d2skill
                record.update({"instruction": instruction, "goal_asin": goal.get("asin"), "goal": goal})

                done = False
                reward = 0.0
                action_history: list[tuple[str, str]] = []
                for step_index in range(args.max_steps):
                    actions = env.get_available_actions()
                    messages = make_prompt(
                        instruction,
                        str(observation),
                        actions,
                        step_index,
                        action_history,
                        args.history_length,
                        args.method,
                        skill_text,
                    )
                    raw_text, raw_response = chat_completion(
                        args.api_base,
                        args.model,
                        messages,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        timeout=args.timeout,
                        seed=args.seed + task_index * 1000 + step_index,
                        enable_thinking=enable_thinking,
                    )
                    action, action_source, action_valid = parse_action(
                        raw_text,
                        actions,
                        require_thinking=enable_thinking is not False,
                    )
                    next_observation, reward, done, info = env.step(action)
                    record["steps"].append(
                        {
                            "step": step_index,
                            "observation": str(observation),
                            "available_actions": compact_actions(actions),
                            "raw_model_output": raw_text,
                            "action": action,
                            "action_source": action_source,
                            "parsed_action_valid": action_valid,
                            "reward": reward,
                            "done": done,
                            "usage": raw_response.get("usage", {}),
                            "info": info,
                        }
                    )
                    action_history.append((str(observation), action))
                    observation = next_observation
                    if done:
                        break
                record.update(
                    {
                        "final_reward": float(reward),
                        "success": bool(done and float(reward) == 1.0),
                        "done": bool(done),
                    }
                )
            except Exception as exc:
                record.update({"error": type(exc).__name__, "error_message": str(exc)})
            record.update(task_token_usage(record["steps"]))
            record["elapsed_seconds"] = round(time.time() - started, 3)
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()

    env.close()


if __name__ == "__main__":
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    main()

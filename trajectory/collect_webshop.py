#!/usr/bin/env python3
import argparse
import json
import os
import time
from pathlib import Path

from evaluation.guidance import load_guidance
from training.webshop_feedback_server import (
    compact_actions,
    make_prompt,
    parse_action,
    post_chat,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--api-base", required=True, help="OpenAI-compatible base URL, e.g. http://127.0.0.1:8010/v1"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--skill-file", help="Use the current skill for iterative updates")
    parser.add_argument("--num-products", type=int, default=None)
    parser.add_argument("--start", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--temperature", type=float, default=0.6)
    thinking_group = parser.add_mutually_exclusive_group()
    thinking_group.add_argument("--enable-thinking", action="store_true")
    thinking_group.add_argument("--disable-thinking", action="store_true")
    args = parser.parse_args()
    if args.start < 1500:
        parser.error("Source tasks must be in the WebShop training split (start >= 1500)")
    from web_agent_site.envs import WebAgentTextEnv

    guidance = load_guidance("bskill" if args.skill_file else "no_skill", args.skill_file)
    enable_thinking = True if args.enable_thinking else False if args.disable_thinking else None

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    env = WebAgentTextEnv(
        observation_mode="text",
        num_products=args.num_products,
        human_goals=1,
    )
    total_goals = len(env.server.goals)
    end = total_goals if args.limit is None else min(total_goals, args.start + args.limit)

    with out_path.open("a", encoding="utf-8") as fout:
        for task_index in range(args.start, end):
            task_start = time.time()
            record = {
                "dataset": "webshop",
                "model": args.model,
                "seed": args.seed,
                "split": "train",
                "task_index": task_index,
                "total_goals": total_goals,
                "steps": [],
            }
            try:
                observation, _ = env.reset(session=task_index)
                instruction = env.instruction_text
                session = env.server.user_sessions[env.session]
                goal = session.get("goal", {})
                record.update(
                    {
                        "instruction": instruction,
                        "goal_asin": goal.get("asin"),
                        "goal": goal,
                    }
                )
                done = False
                reward = 0.0
                for step_index in range(args.max_steps):
                    actions = env.get_available_actions()
                    messages = make_prompt(
                        instruction, str(observation), actions, step_index, guidance(task_index)
                    )
                    raw_text, raw_response = post_chat(
                        api_base=args.api_base,
                        model=args.model,
                        messages=messages,
                        seed=args.seed + 1000 * task_index + step_index,
                        top_p=args.top_p,
                        timeout=180,
                        max_tokens=160,
                        temperature=args.temperature,
                        enable_thinking=enable_thinking,
                    )
                    action, action_source = parse_action(raw_text, actions)
                    next_observation, reward, done, info = env.step(action)
                    step = {
                        "step": step_index,
                        "observation": str(observation),
                        "available_actions": compact_actions(actions),
                        "raw_model_output": raw_text,
                        "action": action,
                        "action_source": action_source,
                        "usage": raw_response.get("usage", {}),
                        "reward": reward,
                        "done": done,
                        "info": info,
                    }
                    record["steps"].append(step)
                    observation = next_observation
                    if done:
                        break
                record.update(
                    {
                        "final_reward": reward,
                        "success": bool(done and float(reward) == 1.0),
                        "done": bool(done),
                    }
                )
            except Exception as exc:
                record.update({"error": type(exc).__name__, "error_message": str(exc)})
            record["elapsed_seconds"] = round(time.time() - task_start, 3)
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()

    env.close()


if __name__ == "__main__":
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    main()

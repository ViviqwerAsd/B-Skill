#!/usr/bin/env python3
import argparse
import json
import os
import re
import time
from pathlib import Path

import requests

from evaluation.guidance import load_guidance, with_guidance


def chat_completion(
    api_base,
    model,
    messages,
    max_tokens=900,
    temperature=0.0,
    timeout=240,
    enable_thinking=None,
):
    url = api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
    response = requests.post(url, json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    message = data["choices"][0]["message"]
    return message.get("content") or message.get("reasoning") or "", data


def parse_code(text):
    fenced = re.findall(r"```(?:python)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        return fenced[-1].strip(), "fenced"
    return text.strip(), "raw"


def make_prompt(task, output, step_index):
    app_descriptions = json.dumps(task.app_descriptions, ensure_ascii=False, indent=2)
    return [
        {
            "role": "system",
            "content": (
                "You are an AppWorld coding agent. You solve tasks by writing Python code "
                "that will be executed inside AppWorld with an `apis` object available. "
                "Use `apis.api_docs.show_app_descriptions()`, "
                "`apis.api_docs.show_api_descriptions(app_name=...)`, and "
                "`apis.api_docs.show_api_doc(app_name=..., api_name=...)` when you need docs. "
                "When the task is complete, call `apis.supervisor.complete_task()`. "
                "Return only one Python code block for the next action."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Task instruction:\n{task.instruction}\n\n"
                f"Supervisor user:\n{task.supervisor}\n\n"
                f"Available apps:\n{app_descriptions}\n\n"
                f"Step: {step_index}\n"
                f"Last execution output:\n{output[-5000:] if output else '<none>'}\n\n"
                "Write the next Python code block."
            ),
        },
    ]


def evaluation_to_dict(world):
    try:
        return world.evaluate().to_dict()
    except Exception as exc:
        return {"error": type(exc).__name__, "error_message": str(exc)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-base", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--splits", default="train")
    parser.add_argument(
        "--method", choices=["no_skill", "bskill", "trajectory", "prompted"], default="no_skill"
    )
    parser.add_argument("--skill-file")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--experiment-prefix", default="skill_rollout")
    thinking_group = parser.add_mutually_exclusive_group()
    thinking_group.add_argument("--enable-thinking", action="store_true")
    thinking_group.add_argument("--disable-thinking", action="store_true")
    args = parser.parse_args()
    from appworld import AppWorld, load_task_ids

    guidance = load_guidance(args.method, args.skill_file)
    enable_thinking = True if args.enable_thinking else False if args.disable_thinking else None

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    splits = [split.strip() for split in args.splits.split(",") if split.strip()]
    task_pairs = []
    for split in splits:
        for task_id in load_task_ids(split):
            task_pairs.append((split, task_id))
    if args.limit is not None:
        task_pairs = task_pairs[: args.limit]

    experiment_name = f"{args.experiment_prefix}_{re.sub(r'[^A-Za-z0-9_.-]+', '_', args.model)}"
    with out_path.open("a", encoding="utf-8") as fout:
        for split, task_id in task_pairs:
            task_start = time.time()
            record = {
                "dataset": "appworld",
                "model": args.model,
                "method": args.method,
                "split": split,
                "task_id": task_id,
                "experiment_name": experiment_name,
                "steps": [],
            }
            try:
                with AppWorld(task_id=task_id, experiment_name=experiment_name) as world:
                    record["instruction"] = world.task.instruction
                    output = ""
                    completed = False
                    for step_index in range(args.max_steps):
                        messages = make_prompt(world.task, output, step_index)
                        messages[-1]["content"] = with_guidance(messages[-1]["content"], guidance(task_id))
                        raw_text, raw_response = chat_completion(
                            args.api_base,
                            args.model,
                            messages,
                            max_tokens=900,
                            temperature=args.temperature,
                            enable_thinking=enable_thinking,
                        )
                        code, code_source = parse_code(raw_text)
                        execution_output = world.execute(code)
                        completed = bool(world.task_completed())
                        record["steps"].append(
                            {
                                "step": step_index,
                                "last_output": output,
                                "raw_model_output": raw_text,
                                "code": code,
                                "code_source": code_source,
                                "execution_output": str(execution_output),
                                "completed": completed,
                                "usage": raw_response.get("usage", {}),
                            }
                        )
                        output = str(execution_output)
                        if completed:
                            break
                    record["task_completed"] = completed
                    record["evaluation"] = evaluation_to_dict(world)
                    record["success"] = bool(record["evaluation"]["success"])
            except Exception as exc:
                record.update({"error": type(exc).__name__, "error_message": str(exc)})
            record["elapsed_seconds"] = round(time.time() - task_start, 3)
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()


if __name__ == "__main__":
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    main()

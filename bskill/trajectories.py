"""Deterministic compaction of training or source trajectories, without a model call."""

from __future__ import annotations

import json
import pathlib
import re
from collections import Counter
from collections.abc import Iterable
from typing import Any

IMPORTANT_RE = re.compile(
    r"(error|failed|failure|invalid|not found|exception|traceback|timeout|"
    r"success|done|reward|stop|verify|confirm|selected|purchased|bought|"
    r"tool|api|execution|wrong|repeat|loop|max steps|too_many_errors|"
    r"no connection|disabled|enabled|speed test|status bar|airplane|vpn|roaming|apn|network)",
    re.I,
)

IMPORTANT_JSON_KEYS = {
    "error",
    "message",
    "status",
    "result",
    "success",
    "reward",
    "score",
    "done",
    "account_status",
    "line_status",
    "price",
    "asin",
    "title",
    "name",
    "category",
    "query",
    "answer",
    "output",
}


def shorten(value: Any, limit: int = 420) -> str:
    if value is None:
        return ""
    text = str(value)
    text = re.sub(r"<\|channel\>thought\s*<channel\|>", "", text)
    text = re.sub(r"<\|[^>]+?\|>", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        return text[: limit - 15].rstrip() + " ...[truncated]"
    return text


def compact_json(value: Any, limit: int = 480) -> str:
    if isinstance(value, str):
        try:
            return compact_json(json.loads(value), limit)
        except json.JSONDecodeError:
            return shorten(value, limit)
    if isinstance(value, dict):
        picked = {str(k): v for k, v in value.items() if str(k).lower() in IMPORTANT_JSON_KEYS}
        if not picked:
            picked = {"keys": list(value.keys())[:10]}
        return shorten(json.dumps(picked, ensure_ascii=False, sort_keys=True), limit)
    if isinstance(value, list):
        parts = [compact_json(v, 160) for v in value[:5]]
        if len(value) > 5:
            parts.append(f"... {len(value) - 5} more")
        return shorten("[" + "; ".join(parts) + "]", limit)
    return shorten(value, limit)


def parse_tau2_task_id(task_id: str) -> dict[str, str]:
    match = re.match(
        r"\[(?P<domain>[^\]]+)\](?P<body>.*?)(?:\[PERSONA:(?P<persona>[^\]]+)\])?$", task_id or ""
    )
    if not match:
        return {"domain": "", "conditions": task_id or "", "persona": ""}
    return {
        "domain": match.group("domain") or "",
        "conditions": ", ".join(part for part in (match.group("body") or "").split("|") if part),
        "persona": match.group("persona") or "",
    }


def choose_events(events: list[str], max_events: int = 32) -> list[str]:
    selected: list[str] = []
    selected.extend(events[:4])
    selected.extend(event for event in events if IMPORTANT_RE.search(event))
    selected.extend(events[-18:])
    out: list[str] = []
    seen = set()
    for event in selected:
        if event and event not in seen:
            seen.add(event)
            out.append(event)
    if len(out) <= max_events:
        return out
    head = out[:4]
    tail = out[-(max_events - len(head)) :]
    return head + [event for event in tail if event not in set(head)]


def first_user_message(messages: list[dict[str, Any]]) -> str:
    for message in messages:
        if message.get("role") == "user" and message.get("content"):
            return shorten(message.get("content"), 520)
    return ""


def tau2_events(messages: list[dict[str, Any]]) -> tuple[list[str], list[str], list[str]]:
    events: list[str] = []
    errors: list[str] = []
    calls: list[str] = []
    for idx, message in enumerate(messages, 1):
        role = message.get("role", "unknown")
        tool_calls = message.get("tool_calls") or []
        if tool_calls:
            for call in tool_calls:
                name = call.get("name") or call.get("function", {}).get("name") or "unknown_tool"
                args = call.get("arguments")
                if args is None and isinstance(call.get("function"), dict):
                    args = call["function"].get("arguments")
                label = (
                    "AGENT_TOOL_CALL"
                    if role == "assistant" or call.get("requestor") == "assistant"
                    else "USER_OBSERVATION_CALL"
                )
                line = f"{idx}. {label}: {name}({compact_json(args, 280)})"
                events.append(line)
                calls.append(name)
            continue
        if role == "tool":
            text = compact_json(message.get("content"), 520)
            label = (
                "TOOL_ERROR"
                if re.search(r"error|not found|failed|invalid|unable", text, re.I)
                else "TOOL_RESULT"
            )
            line = f"{idx}. {label}: {text}"
            events.append(line)
            if label == "TOOL_ERROR":
                errors.append(line)
            continue
        text = shorten(message.get("content"), 520)
        if text:
            events.append(f"{idx}. {role.upper()}: {text}")
    return events, calls, errors


def compact_tau2(source: str, index: int, sim: dict[str, Any]) -> dict[str, Any] | None:
    termination = sim.get("termination_reason") or "unknown"
    if termination in {"timeout", "infrastructure_error"}:
        return None
    task_id = sim.get("task_id") or sim.get("id") or f"{source}:{index}"
    task = parse_tau2_task_id(str(task_id))
    messages = sim.get("messages") or []
    events, calls, errors = tau2_events(messages)
    repeated = [f"{name}: called {count} times" for name, count in Counter(calls).most_common() if count >= 2]
    reward = (sim.get("reward_info") or {}).get("reward")
    if reward is None:
        raise ValueError("A telecom trajectory needs a verifier reward")
    outcome = "success" if float(reward) == 1.0 else "failure"
    lines = [
        "Dataset: tau2-telecom",
        f"Task id: {task_id}",
        f"Task domain: {task['domain']}",
        f"Task conditions: {task['conditions']}",
        f"Persona: {task['persona']}",
        f"Outcome: {outcome}",
        f"Termination reason: {termination}",
        f"Reward info: {compact_json(sim.get('reward_info'), 360)}",
        "",
        "User goal:",
        first_user_message(messages) or "Not found.",
        "",
        "Critical trajectory:",
        *choose_events(events),
        "",
        "Tool calls and errors:",
    ]
    lines.extend(f"- {item}" for item in repeated[:10])
    lines.extend(f"- {item}" for item in errors[:10])
    if not repeated and not errors:
        lines.append("- No repeated tool calls or explicit tool errors detected.")
    if outcome == "success":
        lines.extend(
            [
                "",
                "Outcome evidence:",
                "The verifier recorded success. Preserve the shortest successful path and final verification signal.",
            ]
        )
    else:
        hint = {
            "too_many_errors": "The model accumulated too many execution errors. Avoid repeated invalid calls or brittle retries.",
            "max_steps": "The model exhausted the step budget. Prefer a shorter path, a clear stopping rule, or escalation.",
        }.get(termination, "The trajectory failed. Avoid the behavior pattern near failure.")
        lines.extend(["", "Failure pattern:", hint])
    return {
        "source": source,
        "record_index": index,
        "dataset": "tau2-telecom",
        "task_id": task_id,
        "outcome": outcome,
        "termination_reason": termination,
        "compacted": length_guard("\n".join(lines)),
    }


def compact_webshop(source: str, index: int, obj: dict[str, Any]) -> dict[str, Any] | None:
    steps = obj.get("steps") or []
    if obj.get("error") or obj.get("final_reward") is None:
        raise ValueError("Missing WebShop outcome or failed execution")
    success = float(obj["final_reward"]) == 1.0
    outcome = "success" if success else "failure"
    instruction = obj.get("instruction") or obj.get("goal", {}).get("instruction_text") or ""
    task_id = str(obj.get("task_index", index))
    events = []
    for step in steps:
        sid = step.get("step")
        obs = shorten(step.get("observation"), 520)
        raw = shorten(step.get("raw_model_output"), 360)
        action = shorten(step.get("action"), 240)
        reward = step.get("reward")
        done = step.get("done")
        info = compact_json(step.get("info"), 240) if step.get("info") is not None else ""
        events.append(f"{sid}. OBSERVATION: {obs}")
        events.append(f"{sid}. MODEL_OUTPUT: {raw}")
        events.append(
            f"{sid}. ACTION: {action} | reward={reward} | done={done}" + (f" | info={info}" if info else "")
        )
    goal = obj.get("goal") if isinstance(obj.get("goal"), dict) else {}
    lines = [
        "Dataset: WebShop",
        f"Task id: {task_id}",
        f"Outcome: {outcome}",
        f"Final reward: {obj.get('final_reward')}",
        "",
        "User goal:",
        shorten(instruction or compact_json(goal, 520), 700),
        "",
        "Critical trajectory:",
        *choose_events(events, max_events=34),
    ]
    if outcome == "success":
        lines.extend(
            [
                "",
                "Outcome evidence:",
                "The trajectory reached done=True with success=True. Preserve the product search and selection behavior that led to the reward.",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "Failure pattern:",
                "The shopping trajectory failed or ended without success. Avoid repeating the search, filtering, or selection pattern that missed the target constraints.",
            ]
        )
    return {
        "source": source,
        "record_index": index,
        "dataset": "webshop",
        "task_id": task_id,
        "outcome": outcome,
        "termination_reason": "success" if success else "failure",
        "compacted": length_guard("\n".join(lines)),
    }


def compact_appworld(source: str, index: int, obj: dict[str, Any]) -> dict[str, Any] | None:
    steps = obj.get("steps") or []
    completed = obj["evaluation"]["success"]
    outcome = "success" if completed else "failure"
    task_id = obj.get("task_id") or str(index)
    events = []
    errors = []
    for step in steps:
        sid = step.get("step")
        last = shorten(step.get("last_output"), 420)
        code = shorten(step.get("code") or step.get("raw_model_output"), 640)
        output = shorten(step.get("execution_output"), 640)
        events.append(f"{sid}. LAST_OUTPUT: {last}")
        events.append(f"{sid}. CODE_OR_ACTION: {code}")
        events.append(f"{sid}. EXECUTION_OUTPUT: {output} | completed={step.get('completed')}")
        if re.search(r"failed|traceback|error|not allowed|exception|invalid", output, re.I):
            errors.append(f"{sid}. EXECUTION_ERROR: {output}")
    lines = [
        "Dataset: AppWorld",
        f"Task id: {task_id}",
        f"Outcome: {outcome}",
        f"Evaluation: {compact_json(obj.get('evaluation'), 500)}",
        "",
        "User goal:",
        shorten(obj.get("instruction"), 700),
        "",
        "Critical trajectory:",
        *choose_events(events, max_events=34),
        "",
        "Tool calls and errors:",
    ]
    lines.extend(f"- {err}" for err in errors[:12])
    if not errors:
        lines.append("- No explicit execution errors detected.")
    if outcome == "success":
        lines.extend(
            [
                "",
                "Outcome evidence:",
                "The trajectory completed the AppWorld task. Preserve the API use and verification pattern that led to completion.",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "Failure pattern:",
                "The trajectory failed the AppWorld task. Avoid the invalid code, API misuse, or unverified assumption near failure.",
            ]
        )
    return {
        "source": source,
        "record_index": index,
        "dataset": "appworld",
        "task_id": task_id,
        "outcome": outcome,
        "termination_reason": "success" if completed else "failure",
        "compacted": length_guard("\n".join(lines)),
    }


def length_guard(text: str, limit: int = 9000) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 80].rstrip() + "\n...[compacted trace truncated by deterministic length guard]"


def load_source(source: dict[str, Any]) -> Iterable[dict[str, Any]]:
    name = source["name"]
    path = pathlib.Path(source["path"])
    kind = source["kind"]
    if not path.is_file():
        raise FileNotFoundError(path)
    if kind == "jsonl":
        dataset = source.get("dataset", "")

        def gen_jsonl() -> Iterable[dict[str, Any]]:
            with open(path, encoding="utf-8", errors="strict") as fh:
                for idx, line in enumerate(fh):
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    if obj.get("error"):
                        raise ValueError(f"Execution error in {path} row {idx}")
                    if obj.get("split", source.get("split")) != "train":
                        raise ValueError(f"Expected a training trajectory in {path} row {idx}")
                    if dataset == "webshop":
                        if int(obj["task_index"]) < 1500:
                            raise ValueError("WebShop test/dev instructions cannot be used for training")
                        item = compact_webshop(name, idx, obj)
                    elif dataset == "appworld":
                        item = compact_appworld(name, idx, obj)
                    elif dataset in ("nq", "hotpotqa", "alfworld"):
                        item = compact_steps(name, idx, obj, dataset)
                    else:
                        raise ValueError(f"Unknown jsonl dataset: {dataset}")
                    if item:
                        item["target_model"] = obj.get("model") or name
                        item["seed"] = int(obj.get("seed", 0))
                        yield item

        return gen_jsonl()
    if kind == "tau2":
        data = json.loads(path.read_text(encoding="utf-8"))
        sims = data.get("simulations", []) or data.get("results", []) or []
        return (item for idx, sim in enumerate(sims) if (item := compact_tau2(name, idx, sim)))
    raise ValueError(f"Unknown source kind: {kind}")


def compact_steps(source: str, index: int, obj: dict, dataset: str) -> dict:
    """Read the action records emitted by the ALFWorld and SearchQA adapters."""
    task = obj.get("question") or obj.get("task")
    if not task or "success" not in obj or not obj.get("steps"):
        raise ValueError(f"Incomplete {dataset} trajectory at index {index}")
    if any(step.get("request_error") for step in obj["steps"]):
        raise ValueError(f"Model request failed at index {index}")
    outcome = "success" if obj["success"] else "failure"
    events = []
    for step in obj["steps"]:
        events.append("OBSERVATION: " + shorten(step.get("prompt", "")[-900:], 900))
        events.append("ACTION: " + shorten(step["raw_model_output"], 420))
    lines = [f"Dataset: {dataset}", f"Task: {task}", f"Outcome: {outcome}", *choose_events(events)]
    return {
        "source": source,
        "record_index": index,
        "dataset": dataset,
        "task_id": str(obj.get("task_id") or obj.get("gamefile") or obj.get("row_index", index)),
        "outcome": outcome,
        "compacted": length_guard("\n".join(lines)),
    }

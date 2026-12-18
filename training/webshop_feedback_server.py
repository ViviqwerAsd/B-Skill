#!/usr/bin/env python3
"""Batched WebShop outcome evaluator for B-Skill reward experiments."""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def compact_actions(actions: Any) -> dict[str, Any]:
    if isinstance(actions, dict):
        clickables = actions.get("clickables", [])
        return {
            "has_search_bar": bool(actions.get("has_search_bar", False)),
            "clickables": list(clickables)[:80],
            "num_clickables": len(clickables),
        }
    try:
        values = list(actions)
    except TypeError:
        return {"raw": str(actions)}
    return {"values": values[:80], "num_values": len(values)}


def parse_action(text: str, actions: Any) -> tuple[str, str]:
    candidates = re.findall(r"(?:search|click)\[[^\]\n]{1,300}\]", text or "", flags=re.IGNORECASE)
    clickables: list[str] = []
    has_search = False
    if isinstance(actions, dict):
        clickables = [str(x).lower() for x in actions.get("clickables", [])]
        has_search = bool(actions.get("has_search_bar", False))

    for candidate in candidates:
        name, arg = candidate.split("[", 1)
        name = name.lower()
        arg = arg[:-1].strip()
        normalized = f"{name}[{arg}]"
        if name == "search" and has_search and arg:
            return normalized, "model"
        if name == "click" and arg.lower() in clickables:
            return normalized, "model"

    if has_search:
        query = re.sub(r"^Instruction:\s*", "", (text or "").strip(), flags=re.IGNORECASE)
        query = re.sub(r"[^A-Za-z0-9 ,.'\"/-]+", " ", query)
        query = re.sub(r"\s+", " ", query).strip()[:120]
        if query:
            return f"search[{query}]", "fallback_search_from_model_text"
        return "search[product]", "fallback_search"
    if clickables:
        return f"click[{clickables[0]}]", "fallback_click_first"
    return "click[back to search]", "fallback_no_action"


def make_prompt(
    instruction: str, observation: str, actions: Any, step_index: int, skill: str
) -> list[dict[str, str]]:
    action_view = compact_actions(actions)
    skill_text = (skill or "").strip()
    return [
        {
            "role": "system",
            "content": (
                "You are controlling the WebShop text environment. "
                "Use the provided B-Skill if it is relevant. "
                "Choose exactly one valid action. The only valid action formats are "
                "search[keywords] or click[visible option]. Return only the action, no explanation."
            ),
        },
        {
            "role": "user",
            "content": (
                f"B-Skill:\n{skill_text}\n\n"
                f"Task instruction:\n{instruction}\n\n"
                f"Current step: {step_index}\n"
                f"Current observation:\n{observation[:5000]}\n\n"
                f"Available actions JSON:\n{json.dumps(action_view, ensure_ascii=False)}\n\n"
                "Return one action now."
            ),
        },
    ]


def completion_tokens(response: dict[str, Any]) -> int:
    usage = response.get("usage") if isinstance(response, dict) else None
    if isinstance(usage, dict):
        value = usage.get("completion_tokens")
        if isinstance(value, int) and value > 0:
            return value
    raise ValueError("Feedback endpoint must report usage.completion_tokens")


def post_chat(
    *,
    api_base: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    timeout: float,
    enable_thinking: bool | None,
) -> tuple[str, dict[str, Any]]:
    import requests

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "max_tokens": max_tokens,
    }
    if enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
    response = requests.post(api_base.rstrip("/") + "/chat/completions", json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    message = data["choices"][0]["message"]
    return message.get("content") or message.get("reasoning") or "", data


def split_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def pick(items: list[str], index: int, default: str) -> str:
    if not items:
        return default
    return items[index % len(items)]


@dataclass
class CaseState:
    index: int
    env: Any
    skill: str
    extra_info: dict[str, Any]
    task_id: int
    target_model: str
    api_base: str
    model: str
    enable_thinking: bool | None
    instruction: str
    observation: Any
    reward: float = 0.0
    done: bool = False
    total_tokens: int = 0
    steps: list[dict[str, Any]] | None = None
    error: str = ""
    started: float = 0.0


class BatchedEvaluator:
    def __init__(self, args: argparse.Namespace) -> None:
        from web_agent_site.envs import WebAgentTextEnv

        self.args = args
        self.lock = threading.Lock()
        self.qwen_endpoints = split_csv(args.qwen_api_bases or args.qwen_api_base)
        self.qwen_models = split_csv(args.qwen_models or args.qwen_model)
        self.gemma_endpoints = split_csv(args.gemma_api_bases or args.gemma_api_base)
        self.gemma_models = split_csv(args.gemma_models or args.gemma_model)
        self.envs = []
        print(f"loading {args.env_slots} WebShop env slots", flush=True)
        for _ in range(args.env_slots):
            self.envs.append(
                WebAgentTextEnv(
                    observation_mode="text",
                    num_products=args.num_products,
                    human_goals=1,
                )
            )
        goals = len(self.envs[0].server.goals) if self.envs else 0
        print(f"batched WebShop env ready: slots={len(self.envs)} goals={goals}", flush=True)

    def endpoint_for(self, target_model: str, index: int) -> tuple[str, str, bool | None]:
        normalized = (target_model or "").lower()
        if "gemma" in normalized or target_model in self.gemma_models:
            return (
                pick(self.gemma_endpoints, index, self.args.gemma_api_base),
                pick(self.gemma_models, index, self.args.gemma_model),
                False if self.args.disable_thinking else None,
            )
        if "qwen" not in normalized and target_model not in self.qwen_models:
            raise ValueError(f"Unknown feedback model {target_model!r}")
        return (
            pick(self.qwen_endpoints, index, self.args.qwen_api_base),
            pick(self.qwen_models, index, self.args.qwen_model),
            False if self.args.disable_thinking else None,
        )

    def _init_case(self, item: dict[str, Any], index: int) -> CaseState:
        extra_info = item.get("extra_info") if isinstance(item.get("extra_info"), dict) else {}
        dataset = str(extra_info.get("dataset", "")).lower()
        if dataset and dataset != "webshop":
            raise ValueError(f"unsupported dataset for this evaluator: {dataset}")
        task_id = int(extra_info["task_id"])
        if task_id < 1500:
            raise ValueError("Feedback is limited to WebShop training tasks (ID >= 1500)")
        target_model = str(extra_info.get("target_model") or extra_info.get("source") or "")
        api_base, model, enable_thinking = self.endpoint_for(target_model, index)
        env = self.envs[index]
        # WebShop keeps purchases and visited items in the server across resets.
        env.server.user_sessions.pop(str(task_id), None)
        observation, _ = env.reset(session=task_id)
        return CaseState(
            index=index,
            env=env,
            skill=str(item.get("skill") or ""),
            extra_info=extra_info,
            task_id=task_id,
            target_model=target_model,
            api_base=api_base,
            model=model,
            enable_thinking=enable_thinking,
            instruction=env.instruction_text,
            observation=observation,
            steps=[],
            started=time.time(),
        )

    def evaluate_batch(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not self.envs:
            raise ValueError("no WebShop env slots are available")
        results: list[dict[str, Any]] = []
        with self.lock:
            for offset in range(0, len(items), len(self.envs)):
                chunk = items[offset : offset + len(self.envs)]
                # Re-execute the old guidance instead of using the outcome of a
                # different task from which the previous skill was learned.
                reference = [
                    {**item, "skill": item["extra_info"].get("previous_skill") or ""} for item in chunk
                ]
                old = self._evaluate_chunk_locked(reference)
                new = self._evaluate_chunk_locked(chunk)
                for i, after in enumerate(new):
                    before = old[i]
                    if before["error"] or after["error"]:
                        raise RuntimeError(before["error"] or after["error"])
                    after.update(old_success=before["success"], old_tokens=before["tokens"])
                    results.append(after)
        return results

    def _evaluate_chunk_locked(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        states = [self._init_case(item, index) for index, item in enumerate(items)]
        for step_index in range(self.args.max_steps):
            active = [state for state in states if not state.done and not state.error]
            if not active:
                break
            self._run_action_batch(active, step_index)
        return [self._finish(state) for state in states]

    def _run_action_batch(self, states: list[CaseState], step_index: int) -> None:
        calls = []
        for state in states:
            actions = state.env.get_available_actions()
            messages = make_prompt(
                state.instruction, str(state.observation), actions, step_index, state.skill
            )
            calls.append((state, actions, messages))

        workers = min(len(calls), self.args.model_batch_workers)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_call = {
                executor.submit(
                    post_chat,
                    api_base=state.api_base,
                    model=state.model,
                    messages=messages,
                    max_tokens=self.args.action_max_tokens,
                    temperature=self.args.temperature,
                    top_p=self.args.top_p,
                    seed=int(state.extra_info.get("seed", 0)) + 1000 * state.task_id + step_index,
                    timeout=self.args.model_timeout,
                    enable_thinking=state.enable_thinking,
                ): (state, actions)
                for state, actions, messages in calls
            }
            for future in as_completed(future_to_call):
                state, actions = future_to_call[future]
                try:
                    raw_text, raw_response = future.result()
                    tokens = completion_tokens(raw_response)
                    state.total_tokens += tokens
                    action, action_source = parse_action(raw_text, actions)
                    next_observation, reward, done, info = state.env.step(action)
                    assert state.steps is not None
                    state.steps.append(
                        {
                            "step": step_index,
                            "raw_model_output": raw_text,
                            "action": action,
                            "action_source": action_source,
                            "reward": reward,
                            "done": done,
                            "completion_tokens": tokens,
                            "info": info,
                        }
                    )
                    state.observation = next_observation
                    state.reward = float(reward)
                    state.done = bool(done)
                except Exception as exc:
                    state.error = f"{type(exc).__name__}: {exc}"

    def _finish(self, state: CaseState) -> dict[str, Any]:
        # WebShop reserves reward 1.0 for full task success. Partial scores are
        # reported for evaluation but are not treated as successful RL outcomes.
        success = bool(state.done and state.reward == 1.0)
        return {
            "success": success,
            "correct": success,
            "done": bool(state.done),
            "final_reward": float(state.reward),
            "tokens": int(state.total_tokens),
            "skill_tokens": int(state.total_tokens),
            "steps": len(state.steps or []),
            "dataset": "webshop",
            "task_id": state.task_id,
            "target_model": state.target_model,
            "model": state.model,
            "elapsed_seconds": round(time.time() - state.started, 3),
            "error": state.error,
            "trajectory": state.steps if self.args.return_steps else [],
        }


class Handler(BaseHTTPRequestHandler):
    evaluator: BatchedEvaluator

    def do_GET(self) -> None:  # noqa: N802
        if self.path.rstrip("/") == "/health":
            self.respond(200, {"ok": True, "env_slots": len(self.evaluator.envs)})
            return
        self.respond(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("payload must be a JSON object")
            path = self.path.rstrip("/")
            started = time.time()
            if path == "/evaluate_skill":
                result = self.evaluator.evaluate_batch(
                    [
                        {
                            "skill": str(payload.get("skill") or ""),
                            "extra_info": payload.get("extra_info")
                            if isinstance(payload.get("extra_info"), dict)
                            else {},
                        }
                    ]
                )[0]
                self.respond(200, result)
                return
            if path == "/evaluate_skill_batch":
                raw_items = payload.get("items")
                if not isinstance(raw_items, list):
                    raise ValueError("payload.items must be a list")
                items = [item if isinstance(item, dict) else {} for item in raw_items]
                results = self.evaluator.evaluate_batch(items)
                self.respond(
                    200,
                    {
                        "ok": True,
                        "batch_size": len(results),
                        "elapsed_seconds": round(time.time() - started, 3),
                        "results": results,
                    },
                )
                return
            self.respond(404, {"error": "not found"})
        except Exception as exc:
            self.respond(500, {"error": type(exc).__name__, "message": str(exc)})

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"{self.address_string()} - {fmt % args}", flush=True)

    def respond(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18200)
    parser.add_argument("--num-products", type=int, default=None)
    parser.add_argument("--env-slots", type=int, default=1)
    parser.add_argument("--model-batch-workers", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--action-max-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--model-timeout", type=float, default=120.0)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--return-steps", action="store_true")
    parser.add_argument(
        "--qwen-api-base", default=os.getenv("BSKILL_QWEN_ENDPOINT", "http://127.0.0.1:8010/v1")
    )
    parser.add_argument("--qwen-model", default=os.getenv("BSKILL_QWEN_MODEL", "Qwen3.6-27B"))
    parser.add_argument("--qwen-api-bases", default=os.getenv("BSKILL_QWEN_ENDPOINTS", ""))
    parser.add_argument("--qwen-models", default=os.getenv("BSKILL_QWEN_MODELS", ""))
    parser.add_argument(
        "--gemma-api-base", default=os.getenv("BSKILL_GEMMA_ENDPOINT", "http://127.0.0.1:8011/v1")
    )
    parser.add_argument("--gemma-model", default=os.getenv("BSKILL_GEMMA_MODEL", "gemma-4-31B-it"))
    parser.add_argument("--gemma-api-bases", default=os.getenv("BSKILL_GEMMA_ENDPOINTS", ""))
    parser.add_argument("--gemma-models", default=os.getenv("BSKILL_GEMMA_MODELS", ""))
    return parser.parse_args()


def main() -> None:
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    args = parse_args()
    Handler.evaluator = BatchedEvaluator(args)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"serving batched WebShop outcome evaluator on {args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

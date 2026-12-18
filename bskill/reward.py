"""verl reward hook with local replay and live paired-execution backends."""

from __future__ import annotations

import json
import math
import os
import time
import urllib.request
from typing import Any

from bskill.core import bayesian_reward, paired_evidence, sft_compatibility
from bskill.skills import parse_skill

MODES = {"full", "outcome", "no_failure_penalty", "no_token_reward"}


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    if hasattr(value, "tolist"):
        try:
            return _json_safe(value.tolist())
        except Exception:
            pass
    return str(value)


def _post_json(url: str, payload: dict[str, Any], timeout: float, retries: int) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            body = json.dumps(_json_safe(payload), allow_nan=False).encode("utf-8")
            request = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("outcome evaluator must return a JSON object")
            return data
        except Exception as exc:
            last_error = exc
            if attempt >= retries:
                break
            time.sleep(min(4.0, 0.5 * (2**attempt)))
    assert last_error is not None
    raise last_error


def _prior(skill: str, info: dict, **kwargs: Any) -> float:
    if info.get("sft_prior_p") is not None:
        return float(info["sft_prior_p"])
    if info.get("sft_prior_score") is not None:
        return sft_compatibility(
            info["sft_prior_score"],
            kwargs["prior_mu"],
            kwargs["prior_sigma"],
            kwargs.get("prior_epsilon", 0.01),
        )
    url = kwargs.get("sft_url") or os.environ["BSKILL_SFT_SCORE_URL"]
    response = _post_json(
        url,
        {"prompt": info["sft_prompt"], "candidate": skill},
        kwargs.get("timeout", 120),
        kwargs.get("retries", 0),
    )
    return float(response["eta"])


def _score(skill: str, info: dict, pair: dict, **kwargs: Any) -> dict[str, float]:
    if pair.get("error"):
        raise RuntimeError(f"Feedback execution failed: {pair['error']}")
    mode = kwargs.get("mode", "full")
    if mode not in MODES:
        raise ValueError(f"Unknown reward mode: {mode}")
    nu = float(kwargs.get("nu", os.getenv("BSKILL_PRIOR_STRENGTH", "0.2")))
    # Prefer a matched replay of the old skill. A cached reference must describe
    # the same source task, seed, model and old skill as the candidate.
    y0 = pair.get("old_success", info.get("old_success"))
    y1 = pair["success"]
    t0 = pair.get("old_tokens", info.get("old_tokens"))
    t1 = pair.get("tokens")
    if y0 == y1 == 1 and mode not in ("no_token_reward", "outcome") and (t0 is None or t1 is None):
        raise ValueError("Both successful rollouts require completion-token counts")
    w = paired_evidence(
        y0,
        y1,
        t0 or 0,
        t1 or 0,
        failure_penalty=0.0 if mode == "no_failure_penalty" else 0.25,
        token_weight=0.0 if mode == "no_token_reward" else 0.25,
    )
    eta = _prior(skill, info, **kwargs) if nu != 0 and mode != "outcome" else 0.5
    score = float(y1) if mode == "outcome" else bayesian_reward(eta, w, nu)
    return {
        "score": score,
        "w_evidence": w,
        "p_prior": eta,
        "format_valid": 1.0,
        "y0": float(y0),
        "y1": float(y1),
    }


def _invalid(kwargs: dict) -> dict[str, float]:
    penalty = float(kwargs.get("invalid_penalty", 1.0))
    if not math.isfinite(penalty) or penalty <= 0:
        raise ValueError("Invalid-format penalty must be positive")
    return {"score": -penalty, "w_evidence": 0.0, "p_prior": 0.5, "format_valid": 0.0, "y0": 0.0, "y1": 0.0}


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any = None,
    extra_info: dict[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, float]:
    """Score a generated skill, not an executor response. Invalid XML never runs."""
    del data_source, ground_truth
    try:
        parse_skill(solution_str)
    except ValueError:
        return _invalid(kwargs)
    info = extra_info or {}
    pair = info.get("skill_eval")
    if pair is None:
        url = kwargs.get("eval_url") or os.environ["BSKILL_OUTCOME_EVAL_URL"]
        pair = _post_json(
            url,
            {"skill": solution_str, "extra_info": info},
            kwargs.get("timeout", 600),
            kwargs.get("retries", 0),
        )
    return _score(solution_str, info, pair, **kwargs)


def compute_score_batched(
    data_sources: list[str],
    solution_strs: list[str],
    ground_truths: list[Any],
    extra_infos: list[dict[str, Any] | None],
    **kwargs: Any,
) -> list[dict[str, float]]:
    """Optional batch client. Preserve original order across invalid XML and local pairs."""
    batch_url = kwargs.get("batch_url") or os.getenv("BSKILL_OUTCOME_EVAL_BATCH_URL")
    results = {}
    pending = {}
    inputs = zip(data_sources, solution_strs, ground_truths, extra_infos, strict=True)
    for i, (source, skill, truth, extra) in enumerate(inputs):
        info = extra or {}
        if not batch_url or info.get("skill_eval") is not None:
            results[i] = compute_score(source, skill, truth, info, **kwargs)
            continue
        try:
            parse_skill(skill)
        except ValueError:
            results[i] = _invalid(kwargs)
            continue
        pending[i] = {"skill": skill, "extra_info": info}
    if pending:
        response = _post_json(
            batch_url, {"items": list(pending.values())}, kwargs.get("timeout", 600), kwargs.get("retries", 0)
        )
        for (i, item), pair in zip(pending.items(), response["results"], strict=True):
            results[i] = _score(item["skill"], item["extra_info"], pair, **kwargs)
    return [results[i] for i in range(len(solution_strs))]

"""Paper-aligned B-Skill reward components."""

from __future__ import annotations

import math


def clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def sft_compatibility(mean_logprob: float, mu: float, sigma: float, epsilon: float = 0.01) -> float:
    """Map a candidate's fixed-SFT mean log probability to eta in (0, 1)."""
    if not all(map(math.isfinite, (mean_logprob, mu, sigma, epsilon))) or sigma < 0 or epsilon <= 0:
        raise ValueError("Expected finite statistics, sigma >= 0 and epsilon > 0")
    z = (mean_logprob - mu) / (sigma + epsilon)
    # Log probabilities can be many standard deviations below the mean.
    exp = math.exp(-abs(z))
    return 1.0 / (1.0 + exp) if z >= 0 else exp / (1.0 + exp)


def paired_evidence(
    old_success: float,
    candidate_success: float,
    old_tokens: float,
    candidate_tokens: float,
    *,
    failure_penalty: float = 0.25,
    token_weight: float = 0.25,
) -> float:
    """Compute paired evidence. Inputs are binary, not partial task scores."""
    if old_success not in (0, 1) or candidate_success not in (0, 1):
        raise ValueError("Expected binary outcomes")
    if not all(math.isfinite(n) and n >= 0 for n in (old_tokens, candidate_tokens)):
        raise ValueError("Expected nonnegative token counts")
    if candidate_success != old_success:
        return float(candidate_success)
    if not old_success:
        return 0.5 - failure_penalty
    saving = clip((old_tokens - candidate_tokens) / max(old_tokens, 1.0), -1.0, 1.0)
    return 0.5 + token_weight * saving


def bayesian_reward(eta: float, evidence: float, nu: float = 0.2) -> float:
    """Log odds of the posterior mean, not a probability of task success."""
    if not 0.0 <= eta <= 1.0:
        raise ValueError("eta must lie in [0, 1]")
    if not 0.0 <= evidence <= 1.0:
        raise ValueError("evidence must lie in [0, 1]")
    if not 0.0 <= nu < 1.0:
        raise ValueError("nu must lie in [0, 1)")
    alpha = 1.0 + nu * eta + evidence
    beta = 2.0 + nu - nu * eta - evidence
    return math.log(alpha / beta)

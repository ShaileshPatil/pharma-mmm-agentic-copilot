"""
Responsible-AI governance layer: "Ensure all AI tools and solutions are
explainable, auditable... continuously monitor outputs for bias and
incorporate human-in-the-loop mechanisms... maintain model documentation,
transparency, and lineage from data -> model -> insight -> recommendation"
from the JD.

This module doesn't do anything mysterious: it just assembles a plain,
serializable audit record of what happened at each pipeline stage, and
centralizes the human-in-the-loop trigger logic so it's in exactly one
place (not scattered/duplicated across agent nodes).
"""
import datetime
import numpy as np


def _to_native(value):
    if isinstance(value, dict):
        return {k: _to_native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_native(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def build_audit_trail(state):
    """Builds a JSON-serializable lineage record: data -> model -> insight -> recommendation."""
    return {
        "generated_at_utc": datetime.datetime.utcnow().isoformat(),
        "data_lineage": {
            "n_weeks": state["n_weeks"],
            "channels": list(state["spend"].keys()),
        },
        "model_lineage": {
            "model_type": "Bayesian linear MMM (fixed adstock/saturation priors, MCMC-sampled linear coefficients)",
            "map_theta": _to_native(dict(zip(
                ["intercept", "trend", "season"] + list(state["spend"].keys()),
                state["theta_map"],
            ))),
            "rhat": _to_native(state["rhat"]),
            "mcmc_accept_rates": _to_native(state["accept_rates"]),
        },
        "insight_lineage": {
            "descriptive_summary": _to_native(state["descriptive_summary"]),
            "root_cause": _to_native(state["root_cause"]),
            "roi": _to_native(state["roi"]),
        },
        "recommendation_lineage": {
            "recommendation": state["recommendation"],
            "mode": state["recommendation_mode"],
            "grounding_sources": state["kb_context"]["sources"],
        },
    }


def human_review_flags(rhat, proposed_shift_pct, rhat_threshold=1.10, reallocation_cap_pct=15.0):
    """Centralized human-in-the-loop trigger logic. Returns (flag, reasons)."""
    reasons = []
    max_rhat = max(rhat.values())
    if max_rhat > rhat_threshold:
        reasons.append(f"MCMC max R-hat {max_rhat:.3f} exceeds convergence threshold {rhat_threshold}")
    if proposed_shift_pct > reallocation_cap_pct:
        reasons.append(f"Proposed reallocation {proposed_shift_pct}% exceeds brand guideline cap {reallocation_cap_pct}%")
    return bool(reasons), reasons

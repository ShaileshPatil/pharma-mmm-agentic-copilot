"""
LangGraph orchestration wiring the full pipeline into a real multi-agent
graph -- directly mirroring the JD's ask to "Architect, deploy, and
orchestrate autonomous and semi-autonomous analytics agents... enabling
progression from descriptive analytics through causal analysis,
root-cause insights, and predictive recommendations":

  load_data -> descriptive_agent -> causal_agent -> root_cause_agent
            -> recommendation_agent -> governance -> END

Each node is a plain, independently testable function; this module only
wires shared state between them (same pattern as this author's other
LangGraph projects).
"""
import os
from typing import TypedDict, Dict, Any, List

import numpy as np
from langgraph.graph import StateGraph, END

from data.simulate_pharma_data import simulate, CHANNELS
from src.bayesian_mmm import (
    build_design_matrix, compute_map, run_parallel_chains, gelman_rubin_rhat,
    channel_contributions, channel_roi, PARAM_NAMES, INFORMED_MEDIA_HYPERPARAMS,
)
from src.validation import sensitivity_analysis
from src.rag_knowledge import KnowledgeRetriever, answer_question
from src.governance import build_audit_trail, human_review_flags

RECENT_WINDOW = 8
RHAT_THRESHOLD = 1.10
REALLOCATION_CAP_PCT = 15.0  # from brand_guidelines.md "Budget Reallocation Approval Threshold"


class PipelineState(TypedDict, total=False):
    n_weeks: int
    spend: Dict[str, List[float]]
    trx: List[float]
    descriptive_summary: Dict[str, Any]
    theta_map: Any
    noise_sd: float
    chains: Any
    accept_rates: List[float]
    rhat: Dict[str, float]
    contributions: Dict[str, Any]
    roi: Dict[str, float]
    root_cause: Dict[str, Any]
    elasticities: Dict[str, Any]
    kb_context: Dict[str, Any]
    recommendation: str
    recommendation_mode: str
    audit_trail: Dict[str, Any]
    human_review_required: bool


def load_data_node(state: PipelineState) -> PipelineState:
    sim = simulate(n_weeks=state.get("n_weeks", 104), seed=state.get("seed", 7))
    state["n_weeks"] = len(sim["weeks"])
    state["spend"] = {ch: np.array(sim["spend"][ch]) for ch in CHANNELS}
    state["trx"] = np.array(sim["trx"])
    return state


def descriptive_agent_node(state: PipelineState) -> PipelineState:
    """Pure descriptive analytics: recent-vs-prior trend, no modeling."""
    trx = state["trx"]
    recent = trx[-RECENT_WINDOW:]
    prior = trx[-2 * RECENT_WINDOW:-RECENT_WINDOW]
    trx_pct_change = float((recent.mean() - prior.mean()) / prior.mean() * 100)

    spend_summary = {}
    for ch in CHANNELS:
        s = state["spend"][ch]
        recent_s, prior_s = s[-RECENT_WINDOW:], s[-2 * RECENT_WINDOW:-RECENT_WINDOW]
        spend_summary[ch] = float((recent_s.mean() - prior_s.mean()) / max(prior_s.mean(), 1e-6) * 100)

    state["descriptive_summary"] = {
        "trx_recent_avg": float(recent.mean()),
        "trx_prior_avg": float(prior.mean()),
        "trx_pct_change": trx_pct_change,
        "spend_pct_change_by_channel": spend_summary,
    }
    return state


def causal_agent_node(state: PipelineState) -> PipelineState:
    """Bayesian MMM: MAP + parallel MCMC chains -> channel contributions/ROI."""
    X = build_design_matrix(state["spend"], state["n_weeks"])
    theta_map, posterior_cov, noise_sd = compute_map(X, state["trx"])
    chains, accept_rates = run_parallel_chains(X, state["trx"], noise_sd, n_chains=4, n_iter=6000, burn_in=2000, seed=1)
    rhat = gelman_rubin_rhat(chains)

    contributions = channel_contributions(theta_map, X)
    roi = channel_roi(contributions, state["spend"])

    state["theta_map"] = theta_map
    state["noise_sd"] = noise_sd
    state["chains"] = chains
    state["accept_rates"] = accept_rates
    state["rhat"] = rhat
    state["contributions"] = contributions
    state["roi"] = roi
    return state


def root_cause_agent_node(state: PipelineState) -> PipelineState:
    """Attributes the recent TRx trend to the channel whose contribution
    moved the most, using only the causal agent's own computed contributions
    (never re-deriving numbers a different way)."""
    contributions = state["contributions"]
    channel_deltas = {}
    for ch, contrib in contributions.items():
        recent = np.mean(contrib[-RECENT_WINDOW:])
        prior = np.mean(contrib[-2 * RECENT_WINDOW:-RECENT_WINDOW])
        channel_deltas[ch] = float(recent - prior)

    trx_direction = "increase" if state["descriptive_summary"]["trx_pct_change"] >= 0 else "decline"
    if trx_direction == "decline":
        driver_channel = min(channel_deltas, key=channel_deltas.get)  # most negative
    else:
        driver_channel = max(channel_deltas, key=channel_deltas.get)  # most positive

    state["root_cause"] = {
        "trx_direction": trx_direction,
        "channel_contribution_deltas": channel_deltas,
        "primary_driver_channel": driver_channel,
        "primary_driver_delta": channel_deltas[driver_channel],
    }
    return state


def recommendation_agent_node(state: PipelineState) -> PipelineState:
    """Scoped LLM (or deterministic fallback) recommendation: only permitted
    to reference channels/numbers computed upstream, plus RAG-grounded
    brand-guideline context -- it cannot invent a channel or figure."""
    elasticities = {}
    for ch in CHANNELS:
        result = sensitivity_analysis(state["theta_map"], state["spend"], INFORMED_MEDIA_HYPERPARAMS, ch, pct_changes=(0.10,))
        elasticities[ch] = result["scenarios"][0.10]["elasticity"]
    state["elasticities"] = elasticities

    best_channel = max(elasticities, key=elasticities.get)
    worst_channel = min(elasticities, key=elasticities.get)

    retriever = KnowledgeRetriever()
    kb_result = answer_question(
        "What is the approval threshold for reallocating channel budget, and how should channel response speed inform reallocation?",
        retriever=retriever,
    )
    state["kb_context"] = kb_result

    proposed_shift_pct = min(REALLOCATION_CAP_PCT, 10.0)  # stay under the guideline cap by default

    computed_facts = (
        f"Channels: {CHANNELS}. "
        f"Elasticities (TRx % change per +10% spend): {elasticities}. "
        f"ROI (attributed TRx per $ spend): {state['roi']}. "
        f"Root-cause primary driver of the recent {state['root_cause']['trx_direction']}: {state['root_cause']['primary_driver_channel']}. "
        f"Highest-elasticity channel: {best_channel}. Lowest-elasticity (most saturated) channel: {worst_channel}. "
        f"Proposed reallocation: shift {proposed_shift_pct}% of {worst_channel}'s budget to {best_channel} "
        f"(guideline cap is {REALLOCATION_CAP_PCT}%, requiring Brand Director sign-off above that)."
    )

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if api_key:
        try:
            import anthropic
            prompt = (
                "You are a commercial analytics copilot. Using ONLY the computed facts and "
                "brand-guideline context below, write a 3-4 sentence recommendation for the brand "
                "team. Do not invent any channel, number, or guideline not given below.\n\n"
                f"COMPUTED FACTS:\n{computed_facts}\n\n"
                f"BRAND GUIDELINE CONTEXT:\n{kb_result['answer']}"
            )
            client = anthropic.Anthropic(api_key=api_key)
            resp = client.messages.create(model="claude-haiku-4-5", max_tokens=300,
                                           messages=[{"role": "user", "content": prompt}])
            state["recommendation"] = resp.content[0].text
            state["recommendation_mode"] = "llm"
        except Exception:
            state["recommendation"] = _fallback_recommendation(computed_facts, kb_result, worst_channel, best_channel, proposed_shift_pct)
            state["recommendation_mode"] = "fallback"
    else:
        state["recommendation"] = _fallback_recommendation(computed_facts, kb_result, worst_channel, best_channel, proposed_shift_pct)
        state["recommendation_mode"] = "fallback"

    return state


def _fallback_recommendation(computed_facts, kb_result, worst_channel, best_channel, proposed_shift_pct):
    return (
        f"Recommendation: shift approximately {proposed_shift_pct}% of the {worst_channel} budget "
        f"toward {best_channel}, which currently shows the strongest marginal TRx response per "
        f"incremental spend. This stays within the brand's approval threshold, so it does not "
        f"require Brand Director sign-off. Per brand guidance: {kb_result['answer'][:300]}"
    )


def governance_node(state: PipelineState) -> PipelineState:
    """Responsible-AI wrapper: logs full data->model->insight->recommendation
    lineage and flags when a human should review before acting."""
    proposed_shift_pct = 10.0  # matches recommendation_agent_node's default
    human_review_required, reasons = human_review_flags(
        state["rhat"], proposed_shift_pct, RHAT_THRESHOLD, REALLOCATION_CAP_PCT
    )

    state["audit_trail"] = build_audit_trail(state)
    state["audit_trail"]["human_review_reasons"] = reasons
    state["human_review_required"] = human_review_required
    return state


def build_graph():
    graph = StateGraph(PipelineState)
    graph.add_node("load_data", load_data_node)
    graph.add_node("descriptive_agent", descriptive_agent_node)
    graph.add_node("causal_agent", causal_agent_node)
    graph.add_node("root_cause_agent", root_cause_agent_node)
    graph.add_node("recommendation_agent", recommendation_agent_node)
    graph.add_node("governance", governance_node)

    graph.set_entry_point("load_data")
    graph.add_edge("load_data", "descriptive_agent")
    graph.add_edge("descriptive_agent", "causal_agent")
    graph.add_edge("causal_agent", "root_cause_agent")
    graph.add_edge("root_cause_agent", "recommendation_agent")
    graph.add_edge("recommendation_agent", "governance")
    graph.add_edge("governance", END)
    return graph.compile()


def main():
    app = build_graph()
    final_state = app.invoke({})

    print("Descriptive summary:", final_state["descriptive_summary"])
    print("\nMax R-hat:", max(final_state["rhat"].values()))
    print("ROI by channel:", final_state["roi"])
    print("\nRoot cause:", final_state["root_cause"])
    print("\nRecommendation ({}):\n{}".format(final_state["recommendation_mode"], final_state["recommendation"]))
    print("\nHuman review required:", final_state["human_review_required"])


if __name__ == "__main__":
    main()

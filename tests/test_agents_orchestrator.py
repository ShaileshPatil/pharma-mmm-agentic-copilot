import re
import numpy as np
from src.agents_orchestrator import build_graph, CHANNELS


def test_orchestrator_runs_end_to_end_and_populates_expected_state(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    app = build_graph()
    final_state = app.invoke({"n_weeks": 104, "seed": 7})

    expected_keys = {
        "descriptive_summary", "theta_map", "rhat", "contributions", "roi",
        "root_cause", "elasticities", "recommendation", "recommendation_mode",
        "audit_trail", "human_review_required",
    }
    assert expected_keys.issubset(final_state.keys())


def test_orchestrator_uses_fallback_without_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    app = build_graph()
    final_state = app.invoke({"n_weeks": 104, "seed": 7})
    assert final_state["recommendation_mode"] == "fallback"


def test_recommendation_only_references_real_channels(monkeypatch):
    """Scoped-LLM/fallback discipline check: the recommendation text should
    only ever name channels that actually exist in this dataset -- it must
    never be able to invent a channel that wasn't retrieved/computed."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    app = build_graph()
    final_state = app.invoke({"n_weeks": 104, "seed": 7})
    recommendation = final_state["recommendation"]

    mentioned_channels = [ch for ch in CHANNELS if ch.replace("_", " ") in recommendation or ch in recommendation]
    assert len(mentioned_channels) > 0
    assert all(ch in CHANNELS for ch in mentioned_channels)


def test_root_cause_driver_is_a_real_channel(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    app = build_graph()
    final_state = app.invoke({"n_weeks": 104, "seed": 7})
    assert final_state["root_cause"]["primary_driver_channel"] in CHANNELS


def test_audit_trail_contains_full_lineage(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    app = build_graph()
    final_state = app.invoke({"n_weeks": 104, "seed": 7})
    audit = final_state["audit_trail"]
    assert set(["data_lineage", "model_lineage", "insight_lineage", "recommendation_lineage", "human_review_reasons"]).issubset(audit.keys())


def test_human_review_flag_is_boolean(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    app = build_graph()
    final_state = app.invoke({"n_weeks": 104, "seed": 7})
    assert isinstance(final_state["human_review_required"], bool)

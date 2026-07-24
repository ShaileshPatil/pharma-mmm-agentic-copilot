import numpy as np
from data.simulate_pharma_data import simulate, CHANNELS, TRUE_PARAMS


def test_simulate_shapes_and_no_nans():
    sim = simulate(n_weeks=104, seed=1)
    assert len(sim["weeks"]) == 104
    assert set(sim["spend"].keys()) == set(CHANNELS)
    trx = np.array(sim["trx"])
    assert not np.any(np.isnan(trx))
    assert np.all(trx >= 0)
    for ch in CHANNELS:
        spend = np.array(sim["spend"][ch])
        assert not np.any(np.isnan(spend))
        assert np.all(spend >= 0)


def test_simulate_is_deterministic_given_seed():
    sim1 = simulate(n_weeks=52, seed=42)
    sim2 = simulate(n_weeks=52, seed=42)
    assert sim1["trx"] == sim2["trx"]


def test_different_seeds_give_different_data():
    sim1 = simulate(n_weeks=52, seed=1)
    sim2 = simulate(n_weeks=52, seed=2)
    assert sim1["trx"] != sim2["trx"]


def test_trx_correlates_with_total_true_contribution():
    """Statistical sanity check: the synthetic data must actually contain a
    learnable signal (TRx should track the sum of true channel contributions),
    not just be pure noise around a flat baseline."""
    sim = simulate(n_weeks=104, seed=7)
    trx = np.array(sim["trx"])
    total_contribution = np.zeros(104)
    for ch in CHANNELS:
        total_contribution += np.array(sim["true_contributions"][ch])
    corr = np.corrcoef(trx, total_contribution)[0, 1]
    assert corr > 0.3


def test_higher_spend_channel_has_higher_true_beta_ordering_is_sane():
    # HCP detailing is deliberately the strongest direct-to-prescriber lever
    betas = {ch: TRUE_PARAMS["channels"][ch]["beta"] for ch in CHANNELS}
    assert betas["HCP_Detailing"] > betas["Congress"]

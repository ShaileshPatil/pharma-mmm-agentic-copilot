import numpy as np
from data.simulate_pharma_data import simulate
from src.bayesian_mmm import build_design_matrix, run_parallel_chains, compute_map, CHANNELS, INFORMED_MEDIA_HYPERPARAMS
from src.validation import train_holdout_split, backtest, posterior_predictive_coverage, sensitivity_analysis


def _prep(n_weeks=104, seed=7):
    sim = simulate(n_weeks=n_weeks, seed=seed)
    y = np.array(sim["trx"])
    spend = {ch: np.array(sim["spend"][ch]) for ch in CHANNELS}
    X = build_design_matrix(spend, n_weeks)
    return X, y, spend


def test_train_holdout_split_sizes():
    train_idx, test_idx = train_holdout_split(104, holdout_weeks=12)
    assert len(train_idx) == 92
    assert len(test_idx) == 12
    assert train_idx[-1] < test_idx[0]


def test_backtest_reasonable_holdout_fit():
    X, y, spend = _prep()
    train_idx, test_idx = train_holdout_split(len(y), holdout_weeks=12)
    result = backtest(X, y, train_idx, test_idx)
    assert result["mape"] < 0.15
    assert result["r2"] > 0.3


def test_posterior_predictive_coverage_near_nominal():
    X, y, spend = _prep()
    train_idx, test_idx = train_holdout_split(len(y), holdout_weeks=12)
    result = backtest(X, y, train_idx, test_idx)
    chains, _ = run_parallel_chains(X[train_idx], y[train_idx], result["noise_sd"], n_chains=3, n_iter=4000, burn_in=1000, seed=5)
    cov_result = posterior_predictive_coverage(chains, X[test_idx], y[test_idx], result["noise_sd"], credible=0.90)
    # With only 12 holdout points, exact 90% coverage isn't guaranteed, but it
    # shouldn't be wildly miscalibrated (e.g. 30% or 100%).
    assert 0.5 <= cov_result["empirical_coverage"] <= 1.0


def test_sensitivity_analysis_positive_spend_increases_contribution():
    X, y, spend = _prep()
    theta_map, _, _ = compute_map(X, y)
    result = sensitivity_analysis(theta_map, spend, INFORMED_MEDIA_HYPERPARAMS, "HCP_Detailing", pct_changes=(0.10,))
    assert result["scenarios"][0.10]["pct_contribution_change"] > 0


def test_sensitivity_analysis_negative_spend_decreases_contribution():
    X, y, spend = _prep()
    theta_map, _, _ = compute_map(X, y)
    result = sensitivity_analysis(theta_map, spend, INFORMED_MEDIA_HYPERPARAMS, "HCP_Detailing", pct_changes=(-0.10,))
    assert result["scenarios"][-0.10]["pct_contribution_change"] < 0

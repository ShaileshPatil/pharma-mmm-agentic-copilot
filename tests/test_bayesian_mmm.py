import numpy as np
from data.simulate_pharma_data import simulate, TRUE_PARAMS
from src.bayesian_mmm import (
    build_design_matrix, compute_map, run_parallel_chains, gelman_rubin_rhat,
    channel_contributions, channel_roi, PARAM_NAMES, CHANNELS,
)


def _fit(seed=7, n_weeks=104):
    sim = simulate(n_weeks=n_weeks, seed=seed)
    y = np.array(sim["trx"])
    spend = {ch: np.array(sim["spend"][ch]) for ch in CHANNELS}
    X = build_design_matrix(spend, n_weeks)
    theta_map, posterior_cov, noise_sd = compute_map(X, y)
    return X, y, spend, theta_map, posterior_cov, noise_sd


def test_map_recovers_true_channel_betas_within_tolerance():
    X, y, spend, theta_map, posterior_cov, noise_sd = _fit()
    theta_by_name = dict(zip(PARAM_NAMES, theta_map))
    for ch in CHANNELS:
        true_beta = TRUE_PARAMS["channels"][ch]["beta"]
        recovered = theta_by_name[ch]
        assert abs(recovered - true_beta) < 15.0, f"{ch}: recovered={recovered}, true={true_beta}"


def test_mcmc_posterior_mean_agrees_with_closed_form_map():
    """The custom MCMC sampler's posterior mean should agree with the
    closed-form conjugate MAP, within a few posterior standard deviations
    (a flat absolute tolerance isn't meaningful here since parameters like
    the intercept have a far wider posterior than tightly-identified
    channel betas)."""
    X, y, spend, theta_map, posterior_cov, noise_sd = _fit()
    chains, accept_rates = run_parallel_chains(X, y, noise_sd, n_chains=3, n_iter=6000, burn_in=2000, seed=2)
    posterior_mean = chains.reshape(-1, chains.shape[-1]).mean(axis=0)
    posterior_sd = np.sqrt(np.diag(posterior_cov))
    diffs_in_sd_units = np.abs(posterior_mean - theta_map) / posterior_sd
    assert np.all(diffs_in_sd_units < 0.3), diffs_in_sd_units


def test_mcmc_chains_converge_rhat_near_one():
    X, y, spend, theta_map, posterior_cov, noise_sd = _fit()
    chains, accept_rates = run_parallel_chains(X, y, noise_sd, n_chains=4, n_iter=6000, burn_in=2000, seed=3)
    rhat = gelman_rubin_rhat(chains)
    for name, value in rhat.items():
        assert value < 1.10, f"{name} R-hat={value} did not converge"


def test_mcmc_acceptance_rate_is_well_tuned():
    """A well-tuned random-walk Metropolis sampler should have an acceptance
    rate roughly in the 15-45% range, not <5% (too rejective) or >60% (too timid)."""
    X, y, spend, theta_map, posterior_cov, noise_sd = _fit()
    chains, accept_rates = run_parallel_chains(X, y, noise_sd, n_chains=4, n_iter=6000, burn_in=2000, seed=4)
    for rate in accept_rates:
        assert 0.10 < rate < 0.55


def test_channel_contributions_and_roi_are_positive_and_finite():
    X, y, spend, theta_map, posterior_cov, noise_sd = _fit()
    contributions = channel_contributions(theta_map, X)
    roi = channel_roi(contributions, spend)
    for ch in CHANNELS:
        assert np.all(np.isfinite(contributions[ch]))
        assert np.isfinite(roi[ch])
        assert roi[ch] > 0

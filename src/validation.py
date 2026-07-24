"""
Model validation framework: backtesting, calibration checks, and
sensitivity analysis -- the "implement model validation frameworks,
back-testing routines, calibration checks, and sensitivity analyses"
responsibility from the JD.
"""
import numpy as np

from src.bayesian_mmm import build_design_matrix, compute_map, CHANNELS


def train_holdout_split(n_weeks, holdout_weeks=12):
    split = n_weeks - holdout_weeks
    return np.arange(0, split), np.arange(split, n_weeks)


def backtest(X, y, train_idx, test_idx):
    """Fits MAP on the training window only, evaluates predictive accuracy
    on the held-out window. Returns MAPE and R^2 on the holdout."""
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    theta_map, posterior_cov, noise_sd = compute_map(X_train, y_train)
    y_pred = X_test @ theta_map

    mape = float(np.mean(np.abs((y_test - y_pred) / np.clip(y_test, 1e-6, None))))
    ss_res = np.sum((y_test - y_pred) ** 2)
    ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

    return {"mape": mape, "r2": r2, "theta_map": theta_map, "posterior_cov": posterior_cov, "noise_sd": noise_sd, "y_pred": y_pred, "y_test": y_test}


def posterior_predictive_coverage(chains, X_test, y_test, noise_sd, credible=0.90, seed=0):
    """For each holdout week, draws predictive samples y_hat = X_test @ theta + noise
    across posterior samples, then checks what fraction of actual y_test values
    fall inside the [lower, upper] credible interval. A well-calibrated model
    should show empirical coverage close to `credible`."""
    rng = np.random.default_rng(seed)
    flat_samples = chains.reshape(-1, chains.shape[-1])
    # subsample posterior draws for speed
    idx = rng.choice(len(flat_samples), size=min(500, len(flat_samples)), replace=False)
    thetas = flat_samples[idx]

    preds = X_test @ thetas.T  # (n_test, n_draws)
    preds = preds + rng.normal(0, noise_sd, size=preds.shape)

    lower_q = (1 - credible) / 2
    upper_q = 1 - lower_q
    lower = np.quantile(preds, lower_q, axis=1)
    upper = np.quantile(preds, upper_q, axis=1)

    covered = (y_test >= lower) & (y_test <= upper)
    empirical_coverage = float(np.mean(covered))
    return {"empirical_coverage": empirical_coverage, "target_coverage": credible, "lower": lower, "upper": upper}


def sensitivity_analysis(theta, spend, media_hyperparams, channel, pct_changes=(-0.20, -0.10, 0.10, 0.20)):
    """Re-simulates each channel's contribution under +/- spend perturbations
    to estimate marginal elasticity -- 'what happens to TRx if we shift budget?'"""
    n_weeks = len(spend[channel])
    results = {}
    base_X = build_design_matrix(spend, n_weeks, media_hyperparams)
    ch_idx = 3 + CHANNELS.index(channel)
    base_contribution = float(np.sum(theta[ch_idx] * base_X[:, ch_idx]))

    for pct in pct_changes:
        perturbed_spend = dict(spend)
        perturbed_spend[channel] = spend[channel] * (1 + pct)
        pert_X = build_design_matrix(perturbed_spend, n_weeks, media_hyperparams)
        pert_contribution = float(np.sum(theta[ch_idx] * pert_X[:, ch_idx]))
        pct_contribution_change = (pert_contribution - base_contribution) / base_contribution if base_contribution else 0.0
        elasticity = pct_contribution_change / pct if pct != 0 else 0.0
        results[pct] = {
            "contribution": pert_contribution,
            "pct_contribution_change": pct_contribution_change,
            "elasticity": elasticity,
        }
    return {"channel": channel, "base_contribution": base_contribution, "scenarios": results}

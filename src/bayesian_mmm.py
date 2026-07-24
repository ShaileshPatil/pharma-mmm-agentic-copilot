"""
Bayesian Marketing Mix Model.

Scope (deliberate, documented in README): adstock decay and saturation
shape parameters (k, s) are treated as fixed, domain-informed priors --
exactly the kind of "informed priors" a commercial analytics team would
set from historical category knowledge before a model ever sees data.
Given those, the model is a Bayesian *linear* regression in the remaining
coefficients (intercept, trend, seasonality, one beta per channel), with
Gaussian priors on each coefficient. This keeps the sampler small, fast,
fully custom (no external probabilistic-programming dependency), and
gives a closed-form MAP estimate we can use to sanity-check the custom
MCMC sampler.

Implements:
  - MAP estimate (closed-form, conjugate Gaussian posterior)
  - Custom Metropolis-Hastings MCMC sampler
  - Parallel-chain orchestration from dispersed starting points
  - Gelman-Rubin R-hat convergence diagnostic
  - Channel contribution / ROI extraction from posterior samples
"""
import numpy as np

from src.transforms import geometric_adstock, hill_saturation

PARAM_NAMES = ["intercept", "trend", "season", "TV", "Digital", "HCP_Detailing", "Sampling", "Congress"]

# Informed priors: mean reflects category knowledge (e.g. HCP detailing has
# historically driven the strongest per-dollar TRx lift in this category;
# congress spend is high-visibility but lower marginal TRx impact), sd
# reflects how confident we are before seeing this brand's own data.
INFORMED_PRIORS = {
    "intercept":      {"mean": 800.0, "sd": 150.0},
    "trend":          {"mean": 0.0,   "sd": 1.0},
    "season":         {"mean": 0.0,   "sd": 60.0},
    "TV":             {"mean": 45.0,  "sd": 25.0},
    "Digital":        {"mean": 45.0,  "sd": 25.0},
    "HCP_Detailing":  {"mean": 60.0,  "sd": 30.0},
    "Sampling":       {"mean": 30.0,  "sd": 20.0},
    "Congress":       {"mean": 20.0,  "sd": 15.0},
}

# Fixed, informed adstock/saturation hyperparameters (see module docstring).
INFORMED_MEDIA_HYPERPARAMS = {
    "TV":            {"decay": 0.50, "k": 900.0, "s": 1.5},
    "Digital":       {"decay": 0.30, "k": 500.0, "s": 1.7},
    "HCP_Detailing": {"decay": 0.20, "k": 250.0, "s": 2.0},
    "Sampling":      {"decay": 0.15, "k": 150.0, "s": 2.0},
    "Congress":      {"decay": 0.60, "k": 120.0, "s": 1.4},
}

CHANNELS = list(INFORMED_MEDIA_HYPERPARAMS.keys())


def build_design_matrix(spend, n_weeks, media_hyperparams=None):
    """Builds the design matrix X (n_weeks x 8): [intercept, trend, season, TV, Digital, HCP_Detailing, Sampling, Congress].
    Channel columns are saturation(adstock(spend)) * 100, scaled to match the generative process in data/simulate_pharma_data.py.
    """
    media_hyperparams = media_hyperparams or INFORMED_MEDIA_HYPERPARAMS
    weeks = np.arange(n_weeks)
    cols = [
        np.ones(n_weeks),
        weeks.astype(float),
        np.sin(2 * np.pi * weeks / 52.0),
    ]
    for ch in CHANNELS:
        hp = media_hyperparams[ch]
        adstocked = geometric_adstock(spend[ch], hp["decay"])
        sat = hill_saturation(adstocked, hp["k"], hp["s"])
        cols.append(sat * 100.0)
    return np.column_stack(cols)


def _prior_vectors():
    mean = np.array([INFORMED_PRIORS[p]["mean"] for p in PARAM_NAMES])
    sd = np.array([INFORMED_PRIORS[p]["sd"] for p in PARAM_NAMES])
    return mean, sd


def compute_map(X, y, noise_sd=None):
    """Closed-form MAP / posterior mean for a Gaussian-prior, Gaussian-likelihood
    linear model (conjugate, so MAP == posterior mean == this expression)."""
    prior_mean, prior_sd = _prior_vectors()
    if noise_sd is None:
        # quick OLS residual estimate to plug in as the (assumed known) noise level
        beta_ols, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta_ols
        noise_sd = max(np.std(resid), 1e-3)

    prior_precision = np.diag(1.0 / (prior_sd ** 2))
    data_precision = (X.T @ X) / (noise_sd ** 2)
    posterior_cov = np.linalg.inv(data_precision + prior_precision)
    posterior_mean = posterior_cov @ (X.T @ y / (noise_sd ** 2) + prior_precision @ prior_mean)
    return posterior_mean, posterior_cov, noise_sd


def log_posterior(theta, X, y, noise_sd, prior_mean, prior_sd):
    resid = y - X @ theta
    log_lik = -0.5 * np.sum(resid ** 2) / (noise_sd ** 2)
    log_prior = -0.5 * np.sum(((theta - prior_mean) / prior_sd) ** 2)
    return log_lik + log_prior


def run_mcmc_chain(X, y, noise_sd, init_theta, n_iter=4000, proposal_cov=None, seed=0):
    """Custom random-walk Metropolis-Hastings sampler with a multivariate-normal
    proposal. The proposal covariance defaults to the closed-form posterior
    covariance scaled by the Roberts-Rosenthal optimal-scaling constant
    (2.38^2 / d) for random-walk Metropolis on an approximately Gaussian
    target -- this is the standard, well-mixing tuning choice rather than an
    arbitrary step size."""
    rng = np.random.default_rng(seed)
    prior_mean, prior_sd = _prior_vectors()
    n_params = len(init_theta)
    if proposal_cov is None:
        _, posterior_cov, _ = compute_map(X, y, noise_sd)
        proposal_cov = (2.38 ** 2 / n_params) * posterior_cov

    theta = np.array(init_theta, dtype=float)
    current_lp = log_posterior(theta, X, y, noise_sd, prior_mean, prior_sd)

    samples = np.zeros((n_iter, n_params))
    n_accept = 0
    for it in range(n_iter):
        proposal = rng.multivariate_normal(theta, proposal_cov)
        proposal_lp = log_posterior(proposal, X, y, noise_sd, prior_mean, prior_sd)
        log_accept_ratio = proposal_lp - current_lp
        if np.log(rng.random()) < log_accept_ratio:
            theta, current_lp = proposal, proposal_lp
            n_accept += 1
        samples[it] = theta

    return samples, n_accept / n_iter


def run_parallel_chains(X, y, noise_sd, n_chains=4, n_iter=6000, burn_in=2000, seed=0):
    """Runs multiple MCMC chains from dispersed (overdispersed prior-draw)
    starting points -- the 'parallel MCMC chain orchestration' the JD calls for."""
    prior_mean, prior_sd = _prior_vectors()
    rng = np.random.default_rng(seed)
    _, posterior_cov, _ = compute_map(X, y, noise_sd)
    proposal_cov = (2.38 ** 2 / len(prior_mean)) * posterior_cov
    chains = []
    accept_rates = []
    for c in range(n_chains):
        init = rng.normal(prior_mean, prior_sd)  # dispersed start
        samples, accept_rate = run_mcmc_chain(X, y, noise_sd, init, n_iter=n_iter, proposal_cov=proposal_cov, seed=seed + c + 1)
        chains.append(samples[burn_in:])
        accept_rates.append(accept_rate)
    return np.array(chains), accept_rates  # shape (n_chains, n_iter-burn_in, n_params)


def gelman_rubin_rhat(chains):
    """Standard Gelman-Rubin R-hat per parameter. chains: (n_chains, n_samples, n_params).
    R-hat close to 1.0 indicates the chains have converged to the same distribution."""
    n_chains, n_samples, n_params = chains.shape
    chain_means = chains.mean(axis=1)               # (n_chains, n_params)
    overall_mean = chain_means.mean(axis=0)          # (n_params,)

    between = n_samples * np.sum((chain_means - overall_mean) ** 2, axis=0) / (n_chains - 1)
    within = np.mean(np.var(chains, axis=1, ddof=1), axis=0)

    var_hat = ((n_samples - 1) / n_samples) * within + between / n_samples
    rhat = np.sqrt(var_hat / within)
    return dict(zip(PARAM_NAMES, rhat))


def channel_contributions(theta, X):
    """Returns per-channel contribution series (theta_channel * X_channel_column)."""
    contributions = {}
    for idx, ch in enumerate(CHANNELS):
        col_idx = 3 + idx  # after intercept, trend, season
        contributions[ch] = theta[col_idx] * X[:, col_idx]
    return contributions


def channel_roi(contributions, spend):
    """ROI proxy: total attributed TRx contribution per dollar of channel spend."""
    roi = {}
    for ch, contrib in contributions.items():
        total_spend = np.sum(spend[ch])
        roi[ch] = float(np.sum(contrib) / total_spend) if total_spend > 0 else 0.0
    return roi

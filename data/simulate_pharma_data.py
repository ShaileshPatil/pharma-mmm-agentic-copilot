"""
Simulates weekly, brand-level pharma commercial data: media spend across
channels and resulting prescription volume (TRx), generated from KNOWN
ground-truth parameters so the Bayesian MMM's parameter recovery can be
tested against a known answer.

Fully synthetic. No real brand, drug, or company data is used anywhere.
"""
import json
import os
import numpy as np

CHANNELS = ["TV", "Digital", "HCP_Detailing", "Sampling", "Congress"]

# Ground-truth generative parameters. These represent "informed priors" a
# pharma commercial analytics team would plausibly hold going in (e.g. HCP
# detailing has a fast, strong, quickly-saturating effect; TV has a slow
# build and shallow, broad-reach effect) -- and are exactly what the
# Bayesian MMM is asked to recover from data alone.
TRUE_PARAMS = {
    "intercept": 850.0,       # baseline weekly TRx with zero marketing
    "trend_coef": 0.35,       # slow underlying organic growth per week
    "season_amp": 40.0,       # seasonal swing amplitude (e.g. flu-season-adjacent)
    "noise_sd": 22.0,
    "channels": {
        "TV":            {"decay": 0.55, "k": 900.0, "s": 1.6, "beta": 55.0},
        "Digital":       {"decay": 0.35, "k": 500.0, "s": 1.8, "beta": 40.0},
        "HCP_Detailing": {"decay": 0.20, "k": 250.0, "s": 2.2, "beta": 70.0},
        "Sampling":      {"decay": 0.15, "k": 150.0, "s": 2.0, "beta": 35.0},
        "Congress":      {"decay": 0.65, "k": 120.0, "s": 1.4, "beta": 18.0},
    },
}

# Baseline weekly spend level and campaign-burst behavior per channel
SPEND_BASELINE = {"TV": 600, "Digital": 350, "HCP_Detailing": 180, "Sampling": 100, "Congress": 40}
SPEND_BURST_PROB = {"TV": 0.10, "Digital": 0.15, "HCP_Detailing": 0.08, "Sampling": 0.10, "Congress": 0.04}
SPEND_BURST_MULT = {"TV": 2.2, "Digital": 1.8, "HCP_Detailing": 1.6, "Sampling": 1.7, "Congress": 4.0}


def geometric_adstock(spend, decay):
    adstocked = np.zeros_like(spend, dtype=float)
    carry = 0.0
    for t, x in enumerate(spend):
        carry = x + decay * carry
        adstocked[t] = carry
    return adstocked


def hill_saturation(x, k, s):
    x = np.clip(x, 0, None)
    return (x ** s) / (x ** s + k ** s)


def simulate(n_weeks=104, seed=7):
    rng = np.random.default_rng(seed)
    weeks = np.arange(n_weeks)

    spend = {}
    for ch in CHANNELS:
        base = SPEND_BASELINE[ch]
        series = base * (1 + 0.15 * rng.standard_normal(n_weeks))
        series = np.clip(series, 0, None)
        bursts = rng.random(n_weeks) < SPEND_BURST_PROB[ch]
        series[bursts] *= SPEND_BURST_MULT[ch]
        spend[ch] = series

    trend = TRUE_PARAMS["trend_coef"] * weeks
    season = TRUE_PARAMS["season_amp"] * np.sin(2 * np.pi * weeks / 52.0)
    trx = np.full(n_weeks, TRUE_PARAMS["intercept"], dtype=float) + trend + season

    contributions = {}
    for ch in CHANNELS:
        p = TRUE_PARAMS["channels"][ch]
        adstocked = geometric_adstock(spend[ch], p["decay"])
        sat = hill_saturation(adstocked, p["k"], p["s"])
        contribution = p["beta"] * sat * 100.0  # scale to TRx units
        contributions[ch] = contribution
        trx += contribution

    trx += rng.normal(0, TRUE_PARAMS["noise_sd"], n_weeks)
    trx = np.clip(trx, 0, None)

    return {
        "weeks": weeks.tolist(),
        "spend": {ch: spend[ch].tolist() for ch in CHANNELS},
        "trx": trx.tolist(),
        "true_contributions": {ch: contributions[ch].tolist() for ch in CHANNELS},
    }


def save(out_dir=None, n_weeks=104, seed=7):
    out_dir = out_dir or os.path.dirname(__file__)
    sim = simulate(n_weeks=n_weeks, seed=seed)
    with open(os.path.join(out_dir, "pharma_weekly_data.json"), "w") as f:
        json.dump(sim, f)
    with open(os.path.join(out_dir, "true_params.json"), "w") as f:
        json.dump(TRUE_PARAMS, f, indent=2)
    return sim


if __name__ == "__main__":
    sim = save()
    print(f"Simulated {len(sim['weeks'])} weeks across channels: {CHANNELS}")

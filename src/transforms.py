"""
Media transformation functions shared by data simulation and the Bayesian
MMM: geometric adstock (captures carryover/lagged media effect) and Hill
saturation (captures diminishing returns).
"""
import numpy as np


def geometric_adstock(spend, decay):
    """Exponentially-decaying carryover: this week's adstocked value =
    this week's raw spend + decay * last week's adstocked value."""
    spend = np.asarray(spend, dtype=float)
    adstocked = np.zeros_like(spend)
    carry = 0.0
    for t, x in enumerate(spend):
        carry = x + decay * carry
        adstocked[t] = carry
    return adstocked


def hill_saturation(x, k, s):
    """Hill/logistic saturation curve, bounded in [0, 1). k = half-max
    point (spend level at which the effect is 50% of max), s = steepness."""
    x = np.clip(np.asarray(x, dtype=float), 0, None)
    return (x ** s) / (x ** s + k ** s)

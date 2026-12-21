"""Bounds on the gain of a model update.

For one update a on a target batch of size m:
    D   = {i : f0(x_i) != f_a(x_i)}               flip set (observed)
    h_i = 1{y_i = f_a(x_i)} - 1{y_i = f0(x_i)}    in {-1, 0, 1}, zero outside D
    G_T = mean_i h_i                              gain on the batch

G_T = (|D| / m) * mean_{i in D} h_i, so only the law of h on D is unknown.

Gamma-odds model: within stratum s of D, the target law q of h and the
reference law r_s satisfy [q(z)/r_s(z)] / [q(z')/r_s(z')] <= Gamma^2.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import stats


# Population-level sharp bounds (closed form)
def delta_bounds(p_minus: float, p_zero: float, p_plus: float, gamma: float):
    """Sharp interval for E_q[h] under the Gamma-odds model, given the
    reference law r = (p_minus, p_zero, p_plus).

    For 0 < Gamma < 1 the lower end equals the upper bound at 1/Gamma, so it
    is continuous and non-increasing in Gamma on (0, inf).
    """
    g = float(gamma)
    if g <= 0:
        raise ValueError("gamma must be > 0")
    tot = p_minus + p_zero + p_plus
    if tot <= 0:
        return 0.0, 0.0
    pm, p0, pp = p_minus / tot, p_zero / tot, p_plus / tot

    # lower bound: up-weight hurts, down-weight helps
    n_lo = pp / g - g * pm
    c_lo = (1.0 / g) if n_lo < 0 else g
    d_lo = pp / g + g * pm + c_lo * p0
    lo = n_lo / d_lo if d_lo > 0 else 0.0

    # upper bound: up-weight helps, down-weight hurts
    n_hi = g * pp - pm / g
    c_hi = g if n_hi < 0 else (1.0 / g)
    d_hi = g * pp + pm / g + c_hi * p0
    hi = n_hi / d_hi if d_hi > 0 else 0.0
    return lo, hi


def population_robustness_value(p_minus: float, p_plus: float) -> float:
    """Gamma* = sqrt(p_plus / p_minus): one stratum is certified iff
    p_plus / p_minus > Gamma^2."""
    if p_minus <= 0:
        return math.inf
    return math.sqrt(p_plus / p_minus)


# Finite-sample bounds
@lru_cache(maxsize=None)
def _cp_lower(k: int, n: int, delta: float) -> float:
    """One-sided Clopper-Pearson lower bound."""
    if k <= 0 or n <= 0:
        return 0.0
    return float(stats.beta.ppf(delta, k, n - k + 1))


@lru_cache(maxsize=None)
def _cp_upper(k: int, n: int, delta: float) -> float:
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(stats.beta.ppf(1 - delta, k + 1, n - k))


def stratum_lower_bound(counts, gamma: float, delta: float) -> float:
    """Lower bound on delta_bounds(...)[0] for one stratum, valid with
    probability >= 1 - delta over the reference sample.

    counts = (n_minus, n_zero, n_plus). The worst case over the
    Clopper-Pearson region is p_plus = L_plus, p_minus = min(U_minus, 1 - L_plus).
    """
    n_m, n_0, n_p = (int(c) for c in counts)
    n = n_m + n_0 + n_p
    if n == 0:
        return -1.0
    l_p = _cp_lower(n_p, n, delta / 2)
    u_m = _cp_upper(n_m, n, delta / 2)
    p_m = min(u_m, 1.0 - l_p)
    p_0 = max(0.0, 1.0 - l_p - p_m)
    return delta_bounds(p_m, p_0, l_p, gamma)[0]


@dataclass
class GainCertificate:
    lcb: float                 # lower confidence bound on G_T
    plugin: float              # population-level lower bound plugged in, no slack
    flip_rate: float           # |D| / m
    n_flip: int
    m: int
    gamma: float


def transductive_lcb(target_strata: np.ndarray, m: int, ref_counts: dict,
                     gamma: float, delta: float) -> GainCertificate:
    """Lower confidence bound on G_T without target labels.

    target_strata : stratum of each flip point (length |D|)
    m             : batch size
    ref_counts    : {stratum: (n_minus, n_zero, n_plus)}
    P(G_T >= lcb) >= 1 - delta under the Gamma-odds model.
    """
    target_strata = np.asarray(target_strata)
    n_d = int(target_strata.size)
    if n_d == 0:
        return GainCertificate(0.0, 0.0, 0.0, 0, m, gamma)
    strata, n_s = np.unique(target_strata, return_counts=True)
    d_ref = delta / 2
    d_hoef = delta / 2
    k = max(len(strata), 1)
    total, plug = 0.0, 0.0
    for s, ns in zip(strata, n_s):
        c = ref_counts.get(int(s), (0, 0, 0))
        total += ns * stratum_lower_bound(c, gamma, d_ref / k)
        tot = sum(c)
        plug += ns * (delta_bounds(*c, gamma)[0] if tot > 0 else -1.0)
    slack = math.sqrt(2.0 * n_d * math.log(1.0 / d_hoef))  # Hoeffding, h in [-1,1]
    return GainCertificate((total - slack) / m, plug / m, n_d / m, n_d, m, gamma)


def robustness_value(target_strata, m, ref_counts, delta, gamma_max=100.0,
                     tol=1e-3, upper=False) -> float:
    """Largest Gamma with LCB > 0, by bisection on log Gamma.

    Returns 0.0 if LCB <= 0 at Gamma = 1. With upper=True, returns the upper
    end of the final bracket (math.inf if certified at gamma_max), which is the
    value used for calibration."""
    f = lambda g: transductive_lcb(target_strata, m, ref_counts, g, delta).lcb
    if f(1.0) <= 0:
        return 0.0
    if f(gamma_max) > 0:
        return math.inf if upper else gamma_max
    lo, hi = 0.0, math.log(gamma_max)
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if f(math.exp(mid)) > 0:
            lo = mid
        else:
            hi = mid
    return math.exp(hi if upper else lo)


# Labelled regime: k labels drawn from the flip set only
def _eb_lower(x01: np.ndarray, delta: float) -> float:
    """Empirical-Bernstein lower bound (Maurer & Pontil 2009) for [0,1] data."""
    n = x01.size
    if n < 2:
        return 0.0
    v = float(np.var(x01, ddof=1))
    l = math.log(2.0 / delta)
    return float(x01.mean() - math.sqrt(2 * v * l / n) - 7 * l / (3 * (n - 1)))


def targeted_label_lcb(h_labelled: np.ndarray, n_flip: int, m: int,
                       delta: float) -> float:
    """Lower bound on G_T from labels drawn uniformly from the flip set."""
    h = np.asarray(h_labelled, dtype=float)
    lb01 = _eb_lower((h + 1) / 2, delta)
    return (n_flip / m) * (2 * lb01 - 1)


def random_label_lcb(h_labelled: np.ndarray, delta: float) -> float:
    """Lower bound on G_T from labels drawn uniformly from the whole batch."""
    h = np.asarray(h_labelled, dtype=float)
    return 2 * _eb_lower((h + 1) / 2, delta) - 1

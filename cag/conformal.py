"""Calibration of Gamma across labelled shift domains.

Each calibration domain j gets the score

    S_j = max { Gamma*_j(a) : G_j(a) <= 0 }   (0 if no update is harmful),

and Gamma_hat is the ceil((n+1)(1-alpha))-th smallest score. On a new
exchangeable domain, P(deploying a harmful update at Gamma_hat) <= alpha.
The reference sample must be fixed or independent of the calibration and
test domains.
"""
from __future__ import annotations

import math

import numpy as np


def domain_score(gamma_star_upper: dict, gains: dict) -> float:
    """Calibration score of one domain from robustness values (upper=True)
    and true gains."""
    bad = [gamma_star_upper[a] for a in gains if gains[a] <= 0]
    return max(bad) if bad else 0.0


def grid_sup_score(grid, deployed_harmful) -> float:
    """Largest grid value at which the rule deploys a harmful model (0 if
    none). Works for rules that are not monotone in Gamma."""
    bad = [g for g, b in zip(grid, deployed_harmful) if b]
    return float(max(bad)) if bad else 0.0


def grid_gamma(grid, gamma_hat: float):
    """Smallest grid value strictly above gamma_hat, or None (never deploy)."""
    if not np.isfinite(gamma_hat):
        return None
    g = np.asarray(grid, float)
    idx = np.nonzero(g > gamma_hat)[0]
    return float(g[idx[0]]) if idx.size else None


def calibrate_gamma(scores, alpha: float, floor: float = 0.0) -> float:
    """Conformal quantile of the scores; inf (never deploy) if n is too
    small. Values below 1 are allowed."""
    s = np.sort(np.asarray(scores, dtype=float))
    n = s.size
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return math.inf
    return max(floor, float(s[k - 1]))

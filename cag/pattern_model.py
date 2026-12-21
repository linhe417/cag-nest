"""Context-dependent reference law.

A classifier trained on the flip points of labelled reference domains gives
r(x) = P(h = -1, 0, 1 | features of x). The Gamma-tilt is applied per point:

    score_Gamma(a) = (1/m) * sum_{i in D} Delta^-_Gamma(r(x_i)).

Features must not use target labels. Validity comes from the calibration in
cag.conformal; the classifier only affects power.
"""
from __future__ import annotations

import numpy as np


def pointwise_lower(P: np.ndarray, gamma: float) -> np.ndarray:
    """Vectorised Delta^-_Gamma for rows P = (p_hurt, p_both_wrong, p_help)."""
    P = np.asarray(P, float)
    pm, p0, pp = P[:, 0], P[:, 1], P[:, 2]
    g = float(gamma)
    n = pp / g - g * pm
    c = np.where(n < 0, 1.0 / g, g)
    return n / (pp / g + g * pm + c * p0)


def fit_pattern_model(X: np.ndarray, h: np.ndarray, **kw):
    """Gradient-boosted classifier for h in {-1, 0, 1} on reference flip points."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    params = dict(max_iter=200, learning_rate=0.08, random_state=0)
    params.update(kw)
    return HistGradientBoostingClassifier(**params).fit(X, h)


def pattern_probs(model, X: np.ndarray) -> np.ndarray:
    """Probabilities in the order (hurt, both wrong, help); missing classes get 0."""
    P = model.predict_proba(X)
    cols = list(model.classes_)
    return np.column_stack([P[:, cols.index(k)] if k in cols else np.zeros(len(X)) for k in (-1, 0, 1)])


def blend_probs(P_model: np.ndarray, P_strata: np.ndarray, n_ref_domains: int, K: float = 16.0) -> np.ndarray:
    """CAG-blend: lam * P_model + (1 - lam) * P_strata with
    lam = n_ref_domains / (n_ref_domains + K)."""
    lam = n_ref_domains / (n_ref_domains + K)
    return lam * np.asarray(P_model, float) + (1 - lam) * np.asarray(P_strata, float)


def model_score(model, X_flip: np.ndarray, m: int, gamma: float) -> float:
    if len(X_flip) == 0:
        return 0.0
    return float(pointwise_lower(pattern_probs(model, X_flip), gamma).sum() / m)

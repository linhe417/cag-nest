"""Label-free accuracy estimators used as baselines for the update decision.

Each estimator maps the logits of one model on one domain to an accuracy
proxy (higher = more accurate); a baseline compares the proxy of an update
with that of f0.

  aetta    1 - the AETTA error estimate (Lee et al., 2024), computed online
           during adaptation (tta_modern.aetta_batch).
  cot      1 - the COT error estimate (Lu et al., 2023): the optimal
           transport cost, with the L-infinity cost, between the softmax
           vectors of the domain and the one-hot label vectors of the source
           label distribution (uniform unless given). Solved exactly as an
           assignment problem with the source counts rounded to n points.
  mano     MaNo (Xie et al., 2024): ((1/(NK)) sum_ik sigma(q_i)_k^p)^(1/p)
           with p = 4; sigma is the softmax when the mean negative
           log-softmax exceeds eta = 5, otherwise the second-order Taylor
           normalisation (1 + q + q^2 / 2, rows normalised).
  nuclear  nuclear norm of the softmax matrix divided by sqrt(N min(N, K))
           (Deng et al., 2023).
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

NAMES = ["aetta", "cot", "mano", "nuclear"]
MANO_P, MANO_ETA = 4, 5.0


def softmax(q):
    q = q - q.max(1, keepdims=True)
    e = np.exp(q)
    return e / e.sum(1, keepdims=True)


def cot_error(probs, prior=None):
    n, k = probs.shape
    prior = np.full(k, 1.0 / k) if prior is None else np.asarray(prior, float) / np.sum(prior)
    counts = np.floor(prior * n).astype(int)
    rest = n - counts.sum()
    if rest > 0:
        counts[np.argsort(-(prior * n - counts), kind="stable")[:rest]] += 1
    labels = np.repeat(np.arange(k), counts)
    # L-infinity distance between a probability vector p and the one-hot vector of class j:
    # max(1 - p_j, max_{l != j} p_l).
    top2 = np.sort(probs, 1)[:, -2:]
    other_max = np.where(probs == top2[:, 1:2], top2[:, 0:1], top2[:, 1:2])
    cost_by_class = np.maximum(1.0 - probs, other_max)
    cost = cost_by_class[:, labels]
    r, c = linear_sum_assignment(cost)
    return float(cost[r, c].mean())


def mano(logits):
    q = logits.astype(np.float64)
    n, k = q.shape
    lse = np.log(np.exp(q - q.max(1, keepdims=True)).sum(1, keepdims=True)) + q.max(1, keepdims=True)
    phi = float(-(q - lse).mean())
    if phi > MANO_ETA:
        s = softmax(q)
    else:
        v = 1.0 + q + q * q / 2.0
        v = v - v.min(1, keepdims=True) if (v < 0).any() else v
        s = v / v.sum(1, keepdims=True)
    return float(((s ** MANO_P).sum() / (n * k)) ** (1.0 / MANO_P))


def nuclear(probs):
    n, k = probs.shape
    return float(np.linalg.svd(probs, compute_uv=False).sum() / np.sqrt(n * min(n, k)))


def scores(logits, aetta_err, prior=None):
    """Accuracy proxies of one model on one domain (higher = more accurate)."""
    q = np.asarray(logits, np.float32)
    p = softmax(q.astype(np.float64))
    return {"aetta": 1.0 - float(aetta_err), "cot": 1.0 - cot_error(p, prior), "mano": mano(q),
            "nuclear": nuclear(p)}

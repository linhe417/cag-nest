"""Adapt-or-keep decision from black-box predictions and a labelled reference."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .bounds import transductive_lcb, robustness_value


def default_strata(conf0: np.ndarray, edges=(0.5, 0.7, 0.9)) -> np.ndarray:
    """Bins of f0's maximum probability."""
    return np.digitize(conf0, np.asarray(edges))


def consensus_strata(preds: dict, confs: dict, a: str, conf_cut: float = 0.9) -> np.ndarray:
    """Number of other candidates that agree with f_a, crossed with
    1{conf_a > conf_cut}."""
    pa = np.asarray(preds[a])
    agree = sum((np.asarray(preds[b]) == pa).astype(int) for b in preds if b != a)
    return agree * 2 + (np.asarray(confs[a]) > conf_cut).astype(int)


def patterns(y, pred0, preda) -> np.ndarray:
    """h = 1{y = f_a} - 1{y = f0} in {-1, 0, +1}."""
    y = np.asarray(y)
    return (np.asarray(preda) == y).astype(int) - (np.asarray(pred0) == y).astype(int)


def reference_counts(y, pred0, preda, strata) -> dict:
    """Counts (hurt, both wrong, help) per stratum on the flip set."""
    pred0, preda, strata = map(np.asarray, (pred0, preda, strata))
    d = pred0 != preda
    h = patterns(y, pred0, preda)[d]
    s = strata[d]
    out = {}
    for k in np.unique(s):
        hk = h[s == k]
        out[int(k)] = (int((hk == -1).sum()), int((hk == 0).sum()), int((hk == 1).sum()))
    return out


def merge_counts(*dicts) -> dict:
    out: dict = {}
    for d in dicts:
        for k, (a, b, c) in d.items():
            x = out.get(k, (0, 0, 0))
            out[k] = (x[0] + a, x[1] + b, x[2] + c)
    return out


@dataclass
class Decision:
    action: str                      # chosen action, or "keep"
    lcb: dict = field(default_factory=dict)
    robustness: dict = field(default_factory=dict)
    flip_rate: dict = field(default_factory=dict)


def certify(pred0, conf0, preds: dict, refs: dict, gamma: float, alpha: float,
            strata_fn=default_strata, with_robustness: bool = False,
            confs: dict | None = None) -> Decision:
    """Deploy argmax_a LCB_a if it is positive, otherwise keep f0.

    Each LCB is computed at level alpha / |A|, so P(deploying an update with
    G_T <= 0) <= alpha under the Gamma-odds model.
    preds : {action: predictions of f_a on the target batch}
    confs : {action: max probabilities of f_a}; if given, consensus strata
            are used and refs must use the same strata
    refs  : {action: reference_counts(...)}
    """
    pred0 = np.asarray(pred0)
    m = pred0.size
    s_conf0 = strata_fn(np.asarray(conf0))
    delta = alpha / max(len(preds), 1)
    lcbs, rob, fr = {}, {}, {}
    for a, pa in preds.items():
        s_all = consensus_strata(preds, confs, a) if confs is not None else s_conf0
        d = np.asarray(pa) != pred0
        cert = transductive_lcb(s_all[d], m, refs[a], gamma, delta)
        lcbs[a], fr[a] = cert.lcb, cert.flip_rate
        if with_robustness:
            rob[a] = robustness_value(s_all[d], m, refs[a], delta)
    best = max(lcbs, key=lcbs.get) if lcbs else None
    action = best if best is not None and lcbs[best] > 0 else "keep"
    return Decision(action, lcbs, rob, fr)

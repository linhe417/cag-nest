"""Two point-wise baselines on the held-out splits of rules_review.py (protocol_pointwise_baselines.md).

  CDG  confidence-difference gate: use f_a on flips with conf_a - conf_0 > tau,
       choose the update with the largest kept confidence gain, deploy iff it
       is positive; tau calibrated by the conformal step of CAG-Nest.
  GBR  direct gain regression: a gradient-boosted regressor predicts h of each
       flip from the features of the CAG-Nest point law; keep flips with
       predicted h > 0, choose the update with the largest predicted gain,
       deploy iff it exceeds lambda; lambda calibrated the same way.

Splits are rebuilt with prep_cache.split_of from the keys of an existing
results/rules_review_<tag>.json (only keys starting with "heldout").
The worlds are given by EXTRA_WORLDS and SETTINGS as for prep_cache.py.

Usage: python pointwise_baselines.py <rules_review tag>
Output: results/pointwise_baselines_<tag>.json (per test domain: deployed, gain)
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
import pair_point as pp  # noqa: E402
import prep_cache as pc  # noqa: E402
import rules_local as rl  # noqa: E402
import rules_review as rr  # noqa: E402

TAUS_CDG = np.linspace(-0.2, 0.9, 30)
LAMS_GBR = rr.TAUS


def fit_reg(R, menu, seed):
    """Gain regressor on R with out-of-fold transition encodings, as pair_point.fit."""
    fold = np.random.default_rng(list(seed) + [71]).permutation(len(R)) % pp.FOLDS
    Xs, ys = [], []
    for f in range(pp.FOLDS):
        enc = pp.encode([w for w, k in zip(R, fold) if k != f], menu)
        for w, k in zip(R, fold):
            if k != f:
                continue
            for a in menu:
                X, d = pp.feats_v3(w, menu, a, enc)
                Xs.append(X)
                ys.append(pp.patterns(w["y"], w["p0"], w["pa"][a])[d])
    reg = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, max_leaf_nodes=15,
                                        l2_regularization=1.0, random_state=0)
    return pp.encode(R, menu), reg.fit(np.vstack(Xs), np.concatenate(ys).astype(float))


def gbr_domain(w, menu, enc, reg):
    m = len(w["p0"])
    best = (-np.inf, 0.0)
    for a in menu:
        d = w["p0"] != w["pa"][a]
        if not d.any():
            e, g = 0.0, 0.0
        else:
            X, _ = pp.feats_v3(w, menu, a, enc)
            hat = reg.predict(X)
            h = pp.patterns(w["y"], w["p0"], w["pa"][a])[d]
            keep = hat > 0
            e, g = float(hat[keep].sum() / m), float(h[keep].sum() / m)
        if e > best[0]:
            best = (e, g)
    e, g = best
    return [(True, g) if e > lam else (False, 0.0) for lam in LAMS_GBR], (e > 0, g if e > 0 else 0.0)


def cdg_domain(w, menu):
    m = len(w["p0"])
    per = []
    for a in menu:
        d = w["p0"] != w["pa"][a]
        diff = (np.asarray(w["ca"][a], float) - np.asarray(w["c0"], float))[d]
        h = pp.patterns(w["y"], w["p0"], w["pa"][a])[d]
        per.append((diff, h))
    dec = []
    for tau in TAUS_CDG:
        best = (-np.inf, 0.0)
        for diff, h in per:
            keep = diff > tau
            e = float(diff[keep].sum() / m)
            if e > best[0]:
                best = (e, float(h[keep].sum() / m))
        e, g = best
        dec.append((True, g) if e > 0 else (False, 0.0))
    diff_best = (-np.inf, 0.0)
    for diff, h in per:
        keep = diff > 0
        e = float(diff[keep].sum() / m)
        if e > diff_best[0]:
            diff_best = (e, float(h[keep].sum() / m))
    plug = (diff_best[0] > 0, diff_best[1] if diff_best[0] > 0 else 0.0)
    return dec, plug


def evaluate(key):
    kind, setting, a, i = key.split("__")
    R, C, T, menu, seed = pc.split_of(kind, (setting, int(a), int(i)))
    enc, reg = fit_reg(R, menu, seed)
    out = {}
    g = {part: [gbr_domain(w, menu, enc, reg) for w in D] for part, D in [("pc", C), ("pt", T)]}
    out["GBR"] = rl.calibrate_apply([x for x, _ in g["pc"]], [x for x, _ in g["pt"]])
    out["GBR, uncalibrated"] = [p for _, p in g["pt"]]
    c = {part: [cdg_domain(w, menu) for w in D] for part, D in [("pc", C), ("pt", T)]}
    out["CDG"] = rl.calibrate_apply([x for x, _ in c["pc"]], [x for x, _ in c["pt"]])
    out["CDG, uncalibrated"] = [p for _, p in c["pt"]]
    out["_oracle"] = [max(0.0, max(float(np.mean(pp.patterns(w["y"], w["p0"], w["pa"][b]))) for b in menu))
                      for w in T]  # must match "oracle single" of rules_review (same split)
    print(key, flush=True)
    return key, out


def main():
    tag = sys.argv[1]
    src = json.load(open(ROOT / "results" / f"rules_review_{tag}.json"))
    keys = sorted(k for k in src if k.startswith("heldout"))
    if os.environ.get("LIMIT"):
        keys = keys[:int(os.environ["LIMIT"])]
    with Pool(int(os.environ.get("WORKERS", 4))) as pool:
        outs = dict(pool.map(evaluate, keys, chunksize=1))
    res = {k: {n: ([[bool(d), float(g)] for d, g in v] if not n.startswith("_") else v) for n, v in o.items()}
           for k, o in outs.items()}
    name = f"pointwise_baselines_{tag}" + (f"_limit{os.environ['LIMIT']}" if os.environ.get("LIMIT") else "")
    json.dump(res, open(ROOT / "results" / f"{name}.json", "w"))
    print(f"{len(res)} splits -> results/{name}.json")


if __name__ == "__main__":
    main()

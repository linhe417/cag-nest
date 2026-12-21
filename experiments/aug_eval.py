"""Augmentation consistency as a zero-label signal, CIFAR-10-C. alpha = 0.1.

Cache: results/cifar10c_aug_worlds.pkl (aug_build.py).
Point features of the pattern model
    plain   context_model.point_features
    aug     plain + per point: share of augmented views of f_a that keep the
            f_a label, the same for f0, share of f0 views voting for the f_a
            label, share of f_a views voting for the f0 label
Domain features (learned selector and the domain context of the point model)
    plain   meta_eval.evidence_features
    aug     plain + mean view consistency of f_a, of f0, and their difference
Rules, all 5-fold cross-fitted: CAG-blend (K = 16) with plain or aug features;
learned selector (CV-tuned, conformal) with plain or aug features. Alpha sweep
for matched-harm comparisons.
Usage: python aug_eval.py [reps]
"""
import json
import math
import os
import pickle
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
import blend as bl  # noqa: E402
import gridsup as im  # noqa: E402
import context_model as i2  # noqa: E402
import meta_eval as me  # noqa: E402
import head_to_head as hh  # noqa: E402
import strata_calib as sc  # noqa: E402
from cag import patterns  # noqa: E402

ALPHAS = [0.05, 0.1, 0.15, 0.2]
FOLDS = 5
GRID = bl.GRID
MENU = ["bn", "tent", "tent_hi", "pl"]
CACHE = ROOT / "results" / "cifar10c_aug_worlds.pkl"
_W = []


def worlds():
    if not _W:
        _W.extend(pickle.load(open(CACHE, "rb")))
    return _W


def dom_feats(w, menu, a, kind):
    f = list(me.evidence_features(w, menu, a))
    if kind == "aug":
        ca = (w["paaug"][a] == w["pa"][a]).mean()
        c0 = (w["p0aug"] == w["p0"]).mean()
        f += [ca, c0, ca - c0]
    return np.array(f)


def point_feats(w, menu, a, kind):
    p0, pa, c0, ca = w["p0"], w["pa"][a], w["c0"], w["ca"][a]
    d = p0 != pa
    others = [b for b in menu if b != a]
    agree = sum((w["pa"][b] == pa).astype(float) for b in others) / max(len(others), 1)
    coll = me.collapse_flag(p0, pa)
    k = max(10, int(max(p0.max(), pa.max())) + 1)
    ratio = np.log(((np.bincount(pa, minlength=k) + 1.0) / (np.bincount(p0, minlength=k) + 1.0))[pa])
    cols = [agree, ca, c0, coll, ratio]
    if kind == "aug":
        cols += [(w["paaug"][a] == pa).mean(0), (w["p0aug"] == p0).mean(0),
                 (w["p0aug"] == pa).mean(0), (w["paaug"][a] == p0).mean(0)]
    dom = dom_feats(w, menu, a, kind)
    X = np.column_stack(cols + [np.full(len(pa), v) for v in dom])
    return X[d], d


def builder(R, menu, kind):
    refs = {a: me.ref_counts(R, menu, a, "consensus") for a in menu}
    pooled = im.pooled_of(refs)
    Xs, ys = [], []
    for w in R:
        for a in menu:
            X, d = point_feats(w, menu, a, kind)
            Xs.append(X)
            ys.append(patterns(w["y"], w["p0"], w["pa"][a])[d])
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, random_state=0).fit(
        np.vstack(Xs), np.concatenate(ys))
    lam = len(R) / (len(R) + 16)

    def prep(w):
        out = {"m": len(w["y"]), "act": {}, "feats": {a: dom_feats(w, menu, a, kind) for a in menu}}
        for a in menu:
            X, d = point_feats(w, menu, a, kind)
            h = patterns(w["y"], w["p0"], w["pa"][a])[d]
            if len(h):
                s = me.strata_for(w, menu, a, "consensus")[d]
                Ps = np.array([bl.strata_probs(refs[a].get(int(k), pooled[a])) for k in s])
                Pm = model.predict_proba(X)[:, [list(model.classes_).index(k) for k in (-1, 0, 1)]]
                P = lam * Pm + (1 - lam) * Ps
                D = np.stack([i2.dlo_vec(P, g) for g in GRID], 1)
            else:
                D = np.zeros((0, len(GRID)))
            out["act"][a] = dict(D={"b": D}, gain=float(h.sum() / out["m"]))
        return out
    return prep


def xy(P, menu):
    return (np.array([c["feats"][a] for c in P for a in menu]),
            np.array([c["act"][a]["gain"] for c in P for a in menu]))


def lscore(c, reg, menu):
    q = dict(zip(menu, reg.predict(np.array([c["feats"][a] for a in menu]))))
    a = max(q, key=q.get)
    return a, q[a]


def run(lab, T, menu, rng):
    n = len(lab)
    folds = np.array_split(rng.permutation(n), FOLDS)
    out = {"_groups": [sc.true_group(w) for w in T]}
    for kind in ["plain", "aug"]:
        oof, oof_l = [], []
        pall = builder(lab, menu, kind)
        pa = [pall(w) for w in lab]
        Xa, ya = xy(pa, menu)
        ch = hh.cv_choice(Xa, ya, np.repeat(np.arange(n), len(menu)))
        for f in folds:
            fs = set(int(i) for i in f)
            pf = builder([lab[i] for i in range(n) if i not in fs], menu, kind)
            oof += [bl.sup_score(bl.decisions(pf(lab[i]), "b")) for i in f]
            Xf, yf = xy([pa[i] for i in range(n) if i not in fs], menu)
            regf = hh.VARIANTS[ch]().fit(Xf, yf)
            oof_l += [(pa[i], lscore(pa[i], regf, menu)) for i in f]
        pt = [pall(w) for w in T]
        reg = hh.VARIANTS[ch]().fit(Xa, ya)
        for al in ALPHAS:
            g = me.conformal_tau(np.array(oof), al)
            out[f"CAG-blend {kind} a={al}"] = [bl.apply_rule(bl.decisions(c, "b"), g) for c in pt]
            s = [v if c["act"][a]["gain"] <= 0 else -math.inf for c, (a, v) in oof_l]
            tau = me.conformal_tau(np.array(s), al)
            o = []
            for c in pt:
                a, v = lscore(c, reg, menu)
                o.append((v > tau, c["act"][a]["gain"] if v > tau else 0.0))
            out[f"learned {kind} a={al}"] = o
        if kind == "plain":
            out["oracle"] = [(b > 0, max(0.0, b)) for b in [max(v["gain"] for v in c["act"].values()) for c in pt]]
    return out


def job(j):
    kind, n, i = j
    W = worlds()
    if kind == "seen":
        p = np.random.default_rng([n, i, 17]).permutation(len(W))
        return j, run([W[k] for k in p[:n]], [W[k] for k in p[n:]], MENU, np.random.default_rng([n, i, 5]))
    corr = sorted({w["fams"][0] for w in W})[n]
    lab = [w for w in W if w["fams"][0] != corr]
    T = [w for w in W if w["fams"][0] == corr]
    p = np.random.default_rng([n, i, 29]).permutation(len(lab))
    return j, run([lab[k] for k in p], T, MENU, np.random.default_rng([n, i, 5]))


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    jobs = [("seen", n, i) for n in [20, 64, 160] for i in range(reps)]
    jobs += [("heldout", c, 0) for c in range(15)]
    with Pool(int(os.environ.get("WORKERS", os.cpu_count()))) as pool:
        res = pool.map(job, jobs, chunksize=1)
    buckets = defaultdict(list)
    for (kind, n, _), r in res:
        buckets[f"seen|N={n}" if kind == "seen" else "heldout"].append(r)
    report = {"_reps": reps}
    for bk, runs in buckets.items():
        keys = [k for k in runs[0] if not k.startswith("_")]
        report[bk] = {k: sc.summarise(runs, k) for k in keys}
        ref = np.array([100 * np.mean([g for _, g in r["CAG-blend plain a=0.1"]]) for r in runs])
        for k in keys:
            d = np.array([100 * np.mean([x for _, x in r[k]]) for r in runs]) - ref
            report[bk][k]["dgain_vs_blend_plain"] = [float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))]
        print(bk, json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2)) for k, v in report[bk].items()}),
              flush=True)
    json.dump(report, open(ROOT / "results" / "aug_eval.json", "w"), indent=1)


if __name__ == "__main__":
    main()

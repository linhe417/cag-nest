"""Gain against realised harm over a sweep of alpha, zero labels.

Rules (all 5-fold cross-fitted, cross_fit.py convention)
    blend           usual CAG-blend: at every Gamma deploy the update with the
                    largest lower bound; grid-sup calibration
    blend fixed     choose a* = argmax of the Gamma = 1 estimate once, then
                    deploy a* if LCB_Gamma(a*) > 0. Harm is monotone in Gamma,
                    so the conformal score is exact (no sup slack)
    learned_cv      CV-tuned learned selector with a conformal threshold
alpha in {0.03, 0.05, 0.1, 0.15, 0.2}. Gains at matched realised harm are read
off the curves.
Usage: python alpha_curve.py [reps]
"""
import json
import math
import os
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
import blend as bl  # noqa: E402
import meta_eval as me  # noqa: E402
import head_to_head as hh  # noqa: E402
import strata_calib as sc  # noqa: E402
import cf_compare as cc  # noqa: E402

ALPHAS = [0.03, 0.05, 0.1, 0.15, 0.2]
FOLDS = 5
NAME = cc.NAME
GRID = bl.GRID
I1 = int(np.argmin(np.abs(np.log(GRID))))


def dec(c, rule):
    L = {a: v["D"][NAME].sum(0) / c["m"] for a, v in c["act"].items()}
    res = []
    if rule == "blend fixed":
        a = max(L, key=lambda b: L[b][I1])
        for gi in range(len(GRID)):
            d = L[a][gi] > 0
            res.append((d, c["act"][a]["gain"] if d else 0.0))
        return res
    for gi in range(len(GRID)):
        a = max(L, key=lambda b: L[b][gi])
        d = L[a][gi] > 0
        res.append((d, c["act"][a]["gain"] if d else 0.0))
    return res


RULES = ["blend", "blend fixed"]


def run(lab, T, menu, rng):
    n = len(lab)
    folds = np.array_split(rng.permutation(n), FOLDS)
    oof = defaultdict(list)
    pall = cc.builder(lab, menu)
    pa = [pall(w) for w in lab]
    Xa, ya = cc.xy(pa, menu)
    ch = hh.cv_choice(Xa, ya, np.repeat(np.arange(n), len(menu)))
    oof_l = []
    for f in folds:
        fs = set(int(i) for i in f)
        pf = cc.builder([lab[i] for i in range(n) if i not in fs], menu)
        for i in f:
            c = pf(lab[i])
            for r in RULES:
                oof[r].append(bl.sup_score(dec(c, r)))
        Xf, yf = cc.xy([pa[i] for i in range(n) if i not in fs], menu)
        regf = hh.VARIANTS[ch]().fit(Xf, yf)
        oof_l += [(pa[i], cc.learned_score(pa[i], regf, menu)) for i in f]
    pt = [pall(w) for w in T]
    reg = hh.VARIANTS[ch]().fit(Xa, ya)
    out = {"_groups": [sc.true_group(w) for w in T]}
    for al in ALPHAS:
        for r in RULES:
            g = me.conformal_tau(np.array(oof[r]), al)
            out[f"{r} a={al}"] = [bl.apply_rule(dec(c, r), g) for c in pt]
        s = [v if c["act"][a]["gain"] <= 0 else -math.inf for c, (a, v) in oof_l]
        tau = me.conformal_tau(np.array(s), al)
        o = []
        for c in pt:
            a, v = cc.learned_score(c, reg, menu)
            o.append((v > tau, c["act"][a]["gain"] if v > tau else 0.0))
        out[f"learned_cv a={al}"] = o
    best = [max(v["gain"] for v in c["act"].values()) for c in pt]
    out["oracle"] = [(b > 0, max(0.0, b)) for b in best]
    return out


def job(j):
    setting, n, i = j
    src, menu = hh.settings()[setting]
    W = hh.load()[src]
    p = np.random.default_rng([n, i, 17]).permutation(len(W))
    return j, run([W[k] for k in p[:n]], [W[k] for k in p[n:]], menu, np.random.default_rng([n, i, 5]))


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    jobs = [(s, n, i) for s in hh.settings() for n in [64, 160] for i in range(reps)]
    with Pool(int(os.environ.get("WORKERS", os.cpu_count()))) as pool:
        res = pool.map(job, jobs, chunksize=1)
    buckets = defaultdict(list)
    for (s, n, _), r in res:
        buckets[f"{s}|seen|N={n}"].append(r)
    report = {"_reps": reps}
    for bk, runs in buckets.items():
        keys = [k for k in runs[0] if not k.startswith("_")]
        report[bk] = {k: sc.summarise(runs, k) for k in keys}
        print(bk, json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2)) for k, v in report[bk].items()}),
              flush=True)
    json.dump(report, open(ROOT / "results" / "alpha_curve.json", "w"), indent=1)


if __name__ == "__main__":
    main()

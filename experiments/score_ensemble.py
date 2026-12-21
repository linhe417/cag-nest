"""Ensembles of CAG scores with one joint calibration. alpha = 0.1.

Each CAG score gives a lower bound LCB_Gamma^s(a). A combined rule is formed at
every grid value of Gamma and then calibrated as a whole with the grid-sup
rule, so its validity is that of any single score.
    max(...)    LCB(a) = max_s LCB^s(a)   (deploy if any score certifies)
    mean(...)   LCB(a) = mean_s LCB^s(a)
Members: blend = CAG-blend K=16, knn = CAG strata kNN10, model = CAG-model,
strata = CAG strata. Split and 5-fold cross-fitted calibration (cross_fit.py
convention: out-of-fold scores, test decisions from the fit on all N).
Usage: python score_ensemble.py [reps]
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
import context_model as i2  # noqa: E402
import meta_eval as me  # noqa: E402
import head_to_head as hh  # noqa: E402
import strata_calib as sc  # noqa: E402
import frozen_eval as fe  # noqa: E402

ALPHA = 0.1
FOLDS = 5
GRID = bl.GRID
SHORT = {"blend": "CAG-blend K=16", "knn": "CAG strata kNN10", "model": "CAG-model", "strata": "CAG strata"}
fe.SCORES = {v: fe.SCORES[v] for v in SHORT.values()}
RULES = {
    "blend": ("max", ["blend"]),
    "knn": ("max", ["knn"]),
    "max(blend,knn)": ("max", ["blend", "knn"]),
    "max(blend,model)": ("max", ["blend", "model"]),
    "max(blend,knn,model)": ("max", ["blend", "knn", "model"]),
    "mean(blend,knn)": ("mean", ["blend", "knn"]),
    "mean(blend,knn,model)": ("mean", ["blend", "knn", "model"]),
}


def decisions(c, rule):
    how, mem = RULES[rule]
    agg = np.max if how == "max" else np.mean
    L = {a: agg(np.stack([v["D"][SHORT[s]].sum(0) for s in mem]), 0) / c["m"] for a, v in c["act"].items()}
    res = []
    for gi in range(len(GRID)):
        a = max(L, key=lambda b: L[b][gi])
        dep = L[a][gi] > 0
        res.append((dep, c["act"][a]["gain"] if dep else 0.0))
    return res


def builder(R, menu):
    model = i2.fit_pattern_model(R, menu)
    laws = {"consensus": fe.LocalLaw(R, menu, "consensus")}
    return lambda w: fe.prep(w, menu, model, laws, len(R))


def run(lab, T, menu, rng):
    n = len(lab)
    out = {"_groups": [sc.true_group(w) for w in T]}
    pf = builder(lab[:n // 2], menu)
    pc, pt = [pf(w) for w in lab[n // 2:]], [pf(w) for w in T]
    for r in RULES:
        g = me.conformal_tau(np.array([bl.sup_score(decisions(c, r)) for c in pc]), ALPHA)
        out[f"split {r}"] = [bl.apply_rule(decisions(c, r), g) for c in pt]
    oof = defaultdict(list)
    for f in np.array_split(rng.permutation(n), FOLDS):
        fs = set(int(i) for i in f)
        pf = builder([lab[i] for i in range(n) if i not in fs], menu)
        for i in f:
            c = pf(lab[i])
            for r in RULES:
                oof[r].append(bl.sup_score(decisions(c, r)))
    pa = builder(lab, menu)
    pt = [pa(w) for w in T]
    for r in RULES:
        g = me.conformal_tau(np.array(oof[r]), ALPHA)
        out[f"CF {r}"] = [bl.apply_rule(decisions(c, r), g) for c in pt]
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
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    jobs = [(s, n, i) for s in hh.settings() for n in [20, 64, 160] for i in range(reps)]
    with Pool(int(os.environ.get("WORKERS", os.cpu_count()))) as pool:
        res = pool.map(job, jobs, chunksize=1)
    buckets = defaultdict(list)
    for (s, n, _), r in res:
        buckets[f"{s}|seen|N={n}"].append(r)
    report = {"_reps": reps}
    for bk, runs in buckets.items():
        keys = [k for k in runs[0] if not k.startswith("_")]
        report[bk] = {k: sc.summarise(runs, k) for k in keys}
        ref = np.array([100 * np.mean([g for _, g in r["CF blend"]]) for r in runs])
        for k in keys:
            g = np.array([100 * np.mean([x for _, x in r[k]]) for r in runs]) - ref
            report[bk][k]["dgain_vs_CF_blend"] = [float(g.mean()), float(g.std(ddof=1) / math.sqrt(len(g)))]
        print(bk, json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2)) for k, v in report[bk].items()}),
              flush=True)
    json.dump(report, open(ROOT / "results" / "score_ensemble.json", "w"), indent=1)


if __name__ == "__main__":
    main()

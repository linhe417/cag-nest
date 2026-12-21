"""Fold-bagged CAG-blend, zero labels. alpha = 0.1.

Cross-fitting (cross_fit.py) fits F = 5 fold models for the out-of-fold
calibration scores and a sixth model on all N domains for the test decision.
Variants of the test decision:
    CF full     the model fitted on all N (as before)
    CF bag      the mean of the per-point lower bounds of the F fold models
    CF bag+full the mean over the F fold models and the full model
Calibration: out-of-fold grid-sup scores in every case.
Usage: python fold_bag.py [reps]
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

ALPHA = 0.1
FOLDS = 5
NAME = cc.NAME


def mean_prep(preps):
    c0 = preps[0]
    out = {"m": c0["m"], "act": {}}
    for a, v in c0["act"].items():
        D = np.mean([p["act"][a]["D"][NAME] for p in preps], 0)
        out["act"][a] = dict(D={NAME: D}, gain=v["gain"])
    return out


def run(lab, T, menu, rng):
    n = len(lab)
    oof, fold_builders = [], []
    for f in np.array_split(rng.permutation(n), FOLDS):
        fs = set(int(i) for i in f)
        pf = cc.builder([lab[i] for i in range(n) if i not in fs], menu)
        fold_builders.append(pf)
        oof += [bl.sup_score(bl.decisions(pf(lab[i]), NAME)) for i in f]
    g = me.conformal_tau(np.array(oof), ALPHA)
    pall = cc.builder(lab, menu)
    out = {"_groups": [sc.true_group(w) for w in T]}
    full, bag, bagf = [], [], []
    for w in T:
        cf = pall(w)
        fp = [pf(w) for pf in fold_builders]
        full.append(bl.apply_rule(bl.decisions(cf, NAME), g))
        bag.append(bl.apply_rule(bl.decisions(mean_prep(fp), NAME), g))
        bagf.append(bl.apply_rule(bl.decisions(mean_prep(fp + [cf]), NAME), g))
    out["CF full"], out["CF bag"], out["CF bag+full"] = full, bag, bagf
    out["oracle"] = [(b > 0, max(0.0, b)) for b in
                     [max(v["gain"] for v in pall(w)["act"].values()) for w in T]]
    return out


def job(j):
    setting, n, i = j
    src, menu = hh.settings()[setting]
    W = hh.load()[src]
    p = np.random.default_rng([n, i, 17]).permutation(len(W))
    return j, run([W[k] for k in p[:n]], [W[k] for k in p[n:]], menu, np.random.default_rng([n, i, 5]))


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 8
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
        ref = np.array([100 * np.mean([g for _, g in r["CF full"]]) for r in runs])
        for k in keys:
            d = np.array([100 * np.mean([x for _, x in r[k]]) for r in runs]) - ref
            report[bk][k]["dgain_vs_CF_full"] = [float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))]
        print(bk, json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2)) for k, v in report[bk].items()}),
              flush=True)
    json.dump(report, open(ROOT / "results" / "fold_bag.json", "w"), indent=1)


if __name__ == "__main__":
    main()

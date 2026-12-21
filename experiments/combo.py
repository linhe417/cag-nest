"""Combinations of the gain-raising ingredients, on identical splits. alpha = 0.1.

Ingredients
    data use    split (half reference / half calibration) or CF (5-fold cross-fit,
                see cross_fit.py)
    point model v1 (context_model) or v2 deep (rich_point.py)
    score       CAG-blend (K = 16) or CAG-model (lambda = 1)
    selection   lcb (largest lower bound) or point (certify, then the largest
                Gamma = 1 estimate; see select_best.py)
Baselines: CV-tuned learned selector, split and cross-fitted (cf_compare.py).
Usage: python combo.py [reps]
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
import gridsup as im  # noqa: E402
import meta_eval as me  # noqa: E402
import head_to_head as hh  # noqa: E402
import strata_calib as sc  # noqa: E402
import select_best as sb  # noqa: E402
import rich_point as rp  # noqa: E402
import cf_compare as cc  # noqa: E402

ALPHA = 0.1
FOLDS = 5
rp.MODELS = {"v1": rp.MODELS["v1"], "v2 deep": rp.MODELS["v2 deep"]}
SCORES = [f"CAG-{t} {v}" for t in ["blend", "model"] for v in rp.MODELS]
HOWS = ["lcb", "point"]


def builder(R, menu):
    refs = {a: me.ref_counts(R, menu, a, "consensus") for a in menu}
    pooled = im.pooled_of(refs)
    models = {k: rp.fit(R, menu, fn, deep) for k, (fn, deep) in rp.MODELS.items()}
    lam = len(R) / (len(R) + 16)
    return lambda w: rp.prep(w, menu, models, refs, pooled, lam)


def rule_scores(c):
    return {(s, h): bl.sup_score(sb.decisions(c, s, h, None)) for s in SCORES for h in HOWS}


def run(lab, T, menu, rng):
    n = len(lab)
    out = {"_groups": [sc.true_group(w) for w in T]}
    R, C = lab[:n // 2], lab[n // 2:]
    pf = builder(R, menu)
    pc, pt = [pf(w) for w in C], [pf(w) for w in T]
    for s in SCORES:
        for h in HOWS:
            g = me.conformal_tau(np.array([bl.sup_score(sb.decisions(c, s, h, None)) for c in pc]), ALPHA)
            out[f"split | {s} | {h}"] = [bl.apply_rule(sb.decisions(c, s, h, None), g) for c in pt]
    pall = builder(lab, menu)
    pa = [pall(w) for w in lab]
    pt_all = [pall(w) for w in T]
    # learned selector, split and cross-fit (features do not depend on the reference)
    Xr, yr = cc.xy(pa[:n // 2], menu)
    ch = hh.cv_choice(Xr, yr, np.repeat(np.arange(n // 2), len(menu)))
    reg = hh.VARIANTS[ch]().fit(Xr, yr)
    out["split learned_cv"] = cc.learned_rule([(c, cc.learned_score(c, reg, menu)) for c in pa[n // 2:]],
                                              pt_all, reg, menu)
    Xa, ya = cc.xy(pa, menu)
    ch_a = hh.cv_choice(Xa, ya, np.repeat(np.arange(n), len(menu)))
    folds = np.array_split(rng.permutation(n), FOLDS)
    oof = defaultdict(list)
    oof_l = []
    for f in folds:
        fs = set(int(i) for i in f)
        pf = builder([lab[i] for i in range(n) if i not in fs], menu)
        for i in f:
            for k, v in rule_scores(pf(lab[i])).items():
                oof[k].append(v)
        Xf, yf = cc.xy([pa[i] for i in range(n) if i not in fs], menu)
        regf = hh.VARIANTS[ch_a]().fit(Xf, yf)
        oof_l += [(pa[i], cc.learned_score(pa[i], regf, menu)) for i in f]
    for (s, h), sc_ in oof.items():
        g = me.conformal_tau(np.array(sc_), ALPHA)
        out[f"CF | {s} | {h}"] = [bl.apply_rule(sb.decisions(c, s, h, None), g) for c in pt_all]
    out["CF learned_cv"] = cc.learned_rule(oof_l, pt_all, hh.VARIANTS[ch_a]().fit(Xa, ya), menu)
    best = [max(v["gain"] for v in c["act"].values()) for c in pt_all]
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
        for ref in ["CF learned_cv", "split learned_cv"]:
            rg = np.array([100 * np.mean([g for _, g in r[ref]]) for r in runs])
            for k in keys:
                g = np.array([100 * np.mean([x for _, x in r[k]]) for r in runs]) - rg
                report[bk][k][f"dgain_vs_{ref}"] = [float(g.mean()), float(g.std(ddof=1) / math.sqrt(len(g)))]
        print(bk, json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2)) for k, v in report[bk].items()}),
              flush=True)
    json.dump(report, open(ROOT / "results" / "combo.json", "w"), indent=1)


if __name__ == "__main__":
    main()

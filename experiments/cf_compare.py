"""Cross-fitted CAG-blend against a cross-fitted learned selector. alpha = 0.1.

Both methods get the same N labelled domains and the same 5 folds.
    split            half reference (or training) / half calibration, as before
    CF               out-of-fold calibration scores from fold-wise fits; the test
                     decision uses the fit on all N domains (see cross_fit.py)
CAG-blend is used with the usual selection (largest lower bound) and with
"certify, then select" by the Gamma = 1 estimate (see select_best.py).
The learned selector's regressor is chosen by grouped CV on all N domains
(six candidates of head_to_head.py) and then fitted fold-wise and on all N.
Usage: python cf_compare.py [reps]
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
import select_best as sb  # noqa: E402

ALPHA = 0.1
FOLDS = 5
NAME = "CAG-blend K=16"
fe.SCORES = {NAME: fe.SCORES[NAME]}
RULES = {"blend": "lcb", "blend select": "point"}


def builder(R, menu):
    model = i2.fit_pattern_model(R, menu)
    laws = {"consensus": fe.LocalLaw(R, menu, "consensus")}
    return lambda w: fe.prep(w, menu, model, laws, len(R))


def xy(P, menu):
    return (np.array([c["feats"][a] for c in P for a in menu]),
            np.array([c["act"][a]["gain"] for c in P for a in menu]))


def learned_score(c, reg, menu):
    q = dict(zip(menu, reg.predict(np.array([c["feats"][a] for a in menu]))))
    a = max(q, key=q.get)
    return a, q[a]


def learned_rule(cal_pairs, test, reg, menu):
    s = [v if c["act"][a]["gain"] <= 0 else -math.inf for c, (a, v) in cal_pairs]
    tau = me.conformal_tau(np.array(s), ALPHA)
    out = []
    for c in test:
        a, v = learned_score(c, reg, menu)
        out.append((v > tau, c["act"][a]["gain"] if v > tau else 0.0))
    return out


def run(lab, T, menu, rng):
    n = len(lab)
    out = {"_groups": [sc.true_group(w) for w in T]}
    # split versions
    R, C = lab[:n // 2], lab[n // 2:]
    pf = builder(R, menu)
    pr, pc, pt = [pf(w) for w in R], [pf(w) for w in C], [pf(w) for w in T]
    for key, how in RULES.items():
        g = me.conformal_tau(np.array([bl.sup_score(sb.decisions(c, NAME, how, None)) for c in pc]), ALPHA)
        out[f"split {key}"] = [bl.apply_rule(sb.decisions(c, NAME, how, None), g) for c in pt]
    X, y = xy(pr, menu)
    choice = hh.cv_choice(X, y, np.repeat(np.arange(len(pr)), len(menu)))
    reg = hh.VARIANTS[choice]().fit(X, y)
    out["split learned_cv"] = learned_rule([(c, learned_score(c, reg, menu)) for c in pc], pt, reg, menu)
    # cross-fit versions
    folds = np.array_split(rng.permutation(n), FOLDS)
    oof = {key: [] for key in RULES}
    oof_l = []
    pall = builder(lab, menu)
    pa = [pall(w) for w in lab]
    Xa, ya = xy(pa, menu)
    choice_a = hh.cv_choice(Xa, ya, np.repeat(np.arange(n), len(menu)))
    out["_cv_choice"] = [choice, choice_a]
    for f in folds:
        fs = set(int(i) for i in f)
        Rf = [lab[i] for i in range(n) if i not in fs]
        pf = builder(Rf, menu)
        pin = [pf(lab[i]) for i in f]
        for c in pin:
            for key, how in RULES.items():
                oof[key].append(bl.sup_score(sb.decisions(c, NAME, how, None)))
        Pf = [pa[i] for i in range(n) if i not in fs]
        Xf, yf = xy(Pf, menu)
        regf = hh.VARIANTS[choice_a]().fit(Xf, yf)
        for i in f:
            oof_l.append((pa[i], learned_score(pa[i], regf, menu)))
    pt_all = [pall(w) for w in T]
    for key, how in RULES.items():
        g = me.conformal_tau(np.array(oof[key]), ALPHA)
        out[f"CF {key}"] = [bl.apply_rule(sb.decisions(c, NAME, how, None), g) for c in pt_all]
    reg_a = hh.VARIANTS[choice_a]().fit(Xa, ya)
    out["CF learned_cv"] = learned_rule(oof_l, pt_all, reg_a, menu)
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
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 12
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
            rh = np.array([np.mean([d and g <= 0 for d, g in r[ref]]) for r in runs])
            for k in keys:
                g = np.array([100 * np.mean([x for _, x in r[k]]) for r in runs]) - rg
                h = np.array([np.mean([d and x <= 0 for d, x in r[k]]) for r in runs]) - rh
                report[bk][k][f"dgain_vs_{ref}"] = [float(g.mean()), float(g.std(ddof=1) / math.sqrt(len(g)))]
                report[bk][k][f"dharm_vs_{ref}"] = [float(h.mean()), float(h.std(ddof=1) / math.sqrt(len(h)))]
        print(bk, json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2)) for k, v in report[bk].items()}),
              flush=True)
    json.dump(report, open(ROOT / "results" / "cf_compare.json", "w"), indent=1)


if __name__ == "__main__":
    main()

"""Cross-fitted calibration: use every labelled domain both as reference and
as calibration domain. alpha = 0.1.

Split (baseline): N labelled domains, half reference, half calibration.
Cross-fit:        the N domains are split into F = 5 folds. For fold f the
                  reference law (and the point model of CAG-blend) is built from
                  the other folds and the calibration score of every domain in f
                  is computed with it, giving N out-of-fold scores; Gamma-hat is
                  their conformal quantile.
    CF full       test decisions use the reference built from all N domains
                  (cross-validation style; the test reference sees more data than
                  the calibration references, so the guarantee is approximate)
    CF all-folds  deploy only if the rule deploys the same update under every
                  fold reference at Gamma-hat (jackknife+ style, conservative)
Scores: CAG strata, CAG strata kNN10, CAG-blend K=16 (see frozen_eval.py).
Usage: python cross_fit.py [reps]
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
NAMES = ["CAG strata", "CAG strata kNN10", "CAG-blend K=16"]
fe.SCORES = {k: fe.SCORES[k] for k in NAMES}


def build(R, menu):
    model = i2.fit_pattern_model(R, menu)
    laws = {"consensus": fe.LocalLaw(R, menu, "consensus")}
    return lambda w: fe.prep(w, menu, model, laws, len(R))


def deploy_choice(c, name, g_hat):
    if not np.isfinite(g_hat):
        return None
    idx = np.nonzero(bl.GRID > g_hat)[0]
    if not idx.size:
        return None
    gi = idx[0]
    s = {a: float(v["D"][name][:, gi].sum() / c["m"]) for a, v in c["act"].items()}
    a = max(s, key=s.get)
    return a if s[a] > 0 else None


def outcome(c, a):
    return (a is not None, c["act"][a]["gain"] if a is not None else 0.0)


def run(lab, T, menu, rng):
    n = len(lab)
    out = {"_groups": [sc.true_group(w) for w in T]}
    # split baseline
    R, C = lab[:n // 2], lab[n // 2:]
    pf = build(R, menu)
    pc, pt = [pf(w) for w in C], [pf(w) for w in T]
    for name in NAMES:
        g = me.conformal_tau(np.array([bl.sup_score(bl.decisions(c, name)) for c in pc]), ALPHA)
        out[f"split | {name}"] = [outcome(c, deploy_choice(c, name, g)) for c in pt]
    # cross-fit
    folds = np.array_split(rng.permutation(n), FOLDS)
    oof = {name: [] for name in NAMES}
    fold_test = []
    for f in folds:
        Rf = [lab[i] for i in range(n) if i not in set(f)]
        pf = build(Rf, menu)
        for i in f:
            c = pf(lab[i])
            for name in NAMES:
                oof[name].append(bl.sup_score(bl.decisions(c, name)))
        fold_test.append([pf(w) for w in T])
    pf = build(lab, menu)
    full = [pf(w) for w in T]
    for name in NAMES:
        g = me.conformal_tau(np.array(oof[name]), ALPHA)
        out[f"CF full | {name}"] = [outcome(c, deploy_choice(c, name, g)) for c in full]
        res = []
        for j, c in enumerate(full):
            picks = [deploy_choice(ft[j], name, g) for ft in fold_test]
            a = picks[0] if all(p is not None and p == picks[0] for p in picks) else None
            res.append(outcome(c, a))
        out[f"CF all-folds | {name}"] = res
    best = [max(v["gain"] for v in c["act"].values()) for c in full]
    out["oracle"] = [(g > 0, max(0.0, g)) for g in best]
    return out


def job(j):
    setting, n, i = j
    src, menu = hh.settings()[setting]
    W = hh.load()[src]
    rng = np.random.default_rng([n, i, 17])
    p = rng.permutation(len(W))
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
        ref = {name: np.array([100 * np.mean([g for _, g in r[f"split | {name}"]]) for r in runs]) for name in NAMES}
        for k in keys:
            nm = k.split(" | ")[-1]
            if nm in ref:
                dg = np.array([100 * np.mean([g for _, g in r[k]]) for r in runs]) - ref[nm]
                report[bk][k]["dgain_vs_split"] = [float(dg.mean()), float(dg.std(ddof=1) / math.sqrt(len(dg)))]
        print(bk, json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2)) for k, v in report[bk].items()}),
              flush=True)
    json.dump(report, open(ROOT / "results" / "cross_fit.json", "w"), indent=1)


if __name__ == "__main__":
    main()

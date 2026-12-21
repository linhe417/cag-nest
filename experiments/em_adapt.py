"""Batch-adaptive pattern priors by EM, inside CAG-blend. alpha = 0.1.

The blended reference law gives every flip point a posterior P_i over the
patterns (-1, 0, +1). Its implied prior is the reference prior pi_ref (pattern
frequencies on the reference flips of update a). On a new batch the pattern
prior may differ; it is re-estimated without labels by the EM procedure for
prior shift (Saerens et al., 2002):
    q_i  propto  P_i * pi / pi_ref,      pi <- mean_i q_i
and the adjusted posteriors q_i replace P_i in the lower bound.
Variants: EM (to convergence), EM half (pi = geometric mean of pi_ref and the
EM prior), EM 3 (three iterations). Calibration as usual (grid-sup), split and
5-fold cross-fit.
Usage: python em_adapt.py [reps]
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
from cag import patterns  # noqa: E402

ALPHA = 0.1
FOLDS = 5
GRID = bl.GRID
NAMES = ["blend", "blend EM", "blend EM half", "blend EM 3"]


def em(P, pi_ref, iters=200, tol=1e-6):
    pi = pi_ref.copy()
    for _ in range(iters):
        q = P * (pi / pi_ref)
        q /= q.sum(1, keepdims=True)
        new = q.mean(0)
        if np.abs(new - pi).max() < tol:
            pi = new
            break
        pi = new
    q = P * (pi / pi_ref)
    return q / q.sum(1, keepdims=True), pi


def adjust(P, pi_ref, pi):
    q = P * (pi / pi_ref)
    return q / q.sum(1, keepdims=True)


def builder(R, menu):
    model = i2.fit_pattern_model(R, menu)
    law = fe.LocalLaw(R, menu, "consensus")
    lam = len(R) / (len(R) + 16)
    pi_ref = {}
    for a in menu:
        h = np.concatenate([patterns(w["y"], w["p0"], w["pa"][a])[w["p0"] != w["pa"][a]] for w in R])
        cnt = np.array([(h == -1).sum(), (h == 0).sum(), (h == 1).sum()], float) + 1.0
        pi_ref[a] = cnt / cnt.sum()

    def prep(w):
        m = w["y"].size
        L = law.laws(w)
        out = {"m": m, "act": {}}
        for a in menu:
            d = w["p0"] != w["pa"][a]
            h = patterns(w["y"], w["p0"], w["pa"][a])[d]
            D = {}
            if len(h):
                X, _ = i2.point_features(w, menu, a)
                Pm = model.predict_proba(X)[:, [list(model.classes_).index(k) for k in (-1, 0, 1)]]
                Ps = L[a]["pooled"][sc.strata(w, menu, a, "consensus")[d]]
                P = np.clip(lam * Pm + (1 - lam) * Ps, 1e-6, None)
                P /= P.sum(1, keepdims=True)
                Pem, pi = em(P, pi_ref[a])
                Ph = adjust(P, pi_ref[a], np.sqrt(pi * pi_ref[a]) / np.sqrt(pi * pi_ref[a]).sum())
                P3, _ = em(P, pi_ref[a], iters=3)
                for nm, Q in zip(NAMES, [P, Pem, Ph, P3]):
                    D[nm] = np.stack([i2.dlo_vec(Q, g) for g in GRID], 1)
            else:
                for nm in NAMES:
                    D[nm] = np.zeros((0, len(GRID)))
            out["act"][a] = dict(D=D, gain=float(h.sum() / m))
        return out
    return prep


def run(lab, T, menu, rng):
    n = len(lab)
    out = {"_groups": [sc.true_group(w) for w in T]}
    pf = builder(lab[:n // 2], menu)
    pc, pt = [pf(w) for w in lab[n // 2:]], [pf(w) for w in T]
    for nm in NAMES:
        g = me.conformal_tau(np.array([bl.sup_score(bl.decisions(c, nm)) for c in pc]), ALPHA)
        out[f"split {nm}"] = [bl.apply_rule(bl.decisions(c, nm), g) for c in pt]
    oof = defaultdict(list)
    for f in np.array_split(rng.permutation(n), FOLDS):
        fs = set(int(i) for i in f)
        pf = builder([lab[i] for i in range(n) if i not in fs], menu)
        for i in f:
            c = pf(lab[i])
            for nm in NAMES:
                oof[nm].append(bl.sup_score(bl.decisions(c, nm)))
    pa = builder(lab, menu)
    pt = [pa(w) for w in T]
    for nm in NAMES:
        g = me.conformal_tau(np.array(oof[nm]), ALPHA)
        out[f"CF {nm}"] = [bl.apply_rule(bl.decisions(c, nm), g) for c in pt]
    best = [max(v["gain"] for v in c["act"].values()) for c in pt]
    out["oracle"] = [(b > 0, max(0.0, b)) for b in best]
    return out


def job(j):
    if j[0] == "shift":
        _, name, i = j
        src, is_src, is_tgt = sc.SHIFTS[name]
        W = hh.load()[src]
        menu = sc.st.menu_of(name)
        import zlib
        R, C, T = sc.split_source(W, is_src, is_tgt, 0.0, np.random.default_rng([zlib.crc32(name.encode()), 0, i]))
        return j, run(R + C, T, menu, np.random.default_rng([i, 5]))
    setting, n, i = j
    src, menu = hh.settings()[setting]
    W = hh.load()[src]
    p = np.random.default_rng([n, i, 17]).permutation(len(W))
    return j, run([W[k] for k in p[:n]], [W[k] for k in p[n:]], menu, np.random.default_rng([n, i, 5]))


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    jobs = [(s, n, i) for s in hh.settings() for n in [20, 64, 160] for i in range(reps)]
    jobs += [("shift", name, i) for name in sc.SHIFTS for i in range(4)]
    with Pool(int(os.environ.get("WORKERS", os.cpu_count()))) as pool:
        res = pool.map(job, jobs, chunksize=1)
    buckets = defaultdict(list)
    for j, r in res:
        buckets[f"shift|{j[1]}" if j[0] == "shift" else f"{j[0]}|seen|N={j[1]}"].append(r)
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
    json.dump(report, open(ROOT / "results" / "em_adapt.json", "w"), indent=1)


if __name__ == "__main__":
    main()

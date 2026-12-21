"""Certify, then select the best. alpha = 0.1.

The usual rule deploys the update with the largest lower bound at Gamma-hat,
which favours the most conservative certified update rather than the best
one. Here the certified set S(Gamma) = {a : LCB_Gamma(a) > 0} is formed first
and the deployed update is the member of S with the largest estimate of
    lcb      the lower bound itself (the usual rule)
    point    the blended estimate at Gamma = 1 (no robustness margin)
    mid      the bound at Gamma^(1/2) (half of the margin, on the log scale)
    learned  the learned selector's predicted gain
Gamma-hat is calibrated with the grid-sup rule for each selection rule (the
rule is not monotone in Gamma, which the grid version allows).
Scores: CAG-blend (K = 16) and CAG strata kNN10. Baselines: learned selector
(rf and CV-tuned, conformal). Paired differences against learned_cv.
Usage: python select_best.py [reps]
"""
import json
import math
import os
import sys
import zlib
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
NAMES = ["CAG-blend K=16", "CAG strata kNN10"]
fe.SCORES = {k: fe.SCORES[k] for k in NAMES}
GRID = bl.GRID
I1 = int(np.argmin(np.abs(np.log(GRID))))
SELECT = ["lcb", "point", "mid", "learned"]


def decisions(c, name, how, pred):
    L = {a: v["D"][name].sum(0) / c["m"] for a, v in c["act"].items()}
    res = []
    for gi in range(len(GRID)):
        S = [a for a in L if L[a][gi] > 0]
        if not S:
            res.append((False, 0.0))
            continue
        if how == "lcb":
            key = {a: L[a][gi] for a in S}
        elif how == "point":
            key = {a: L[a][I1] for a in S}
        elif how == "mid":
            mi = int(np.argmin(np.abs(np.log(GRID) - 0.5 * np.log(GRID[gi]))))
            key = {a: L[a][mi] for a in S}
        else:
            key = {a: pred[a] for a in S}
        a = max(key, key=key.get)
        res.append((True, c["act"][a]["gain"]))
    return res


def run_split(R, C, T, menu):
    model = i2.fit_pattern_model(R, menu)
    laws = {"consensus": fe.LocalLaw(R, menu, "consensus")}
    pc = [fe.prep(w, menu, model, laws, len(R)) for w in C]
    pt = [fe.prep(w, menu, model, laws, len(R)) for w in T]
    pr = [fe.prep(w, menu, model, laws, len(R)) for w in R]
    X = np.array([c["feats"][a] for c in pr for a in menu])
    y = np.array([c["act"][a]["gain"] for c in pr for a in menu])
    groups = np.repeat(np.arange(len(pr)), len(menu))
    choice = hh.cv_choice(X, y, groups)
    regs = {"learned rf": hh.VARIANTS["rf"]().fit(X, y), "learned_cv": hh.VARIANTS[choice]().fit(X, y)}

    def preds(c, reg):
        return dict(zip(menu, reg.predict(np.array([c["feats"][a] for a in menu]))))
    out = {"_groups": [sc.true_group(w) for w in T]}
    for lname, reg in regs.items():
        s = []
        for c in pc:
            q = preds(c, reg)
            a = max(q, key=q.get)
            s.append(q[a] if c["act"][a]["gain"] <= 0 else -math.inf)
        tau = me.conformal_tau(np.array(s), ALPHA)
        o = []
        for c in pt:
            q = preds(c, reg)
            a = max(q, key=q.get)
            o.append((q[a] > tau, c["act"][a]["gain"] if q[a] > tau else 0.0))
        out[lname] = o
    qc = [preds(c, regs["learned_cv"]) for c in pc]
    qt = [preds(c, regs["learned_cv"]) for c in pt]
    for name in NAMES:
        for how in SELECT:
            g = me.conformal_tau(np.array([bl.sup_score(decisions(c, name, how, q)) for c, q in zip(pc, qc)]),
                                 ALPHA)
            out[f"{name} | {how}"] = [bl.apply_rule(decisions(c, name, how, q), g) for c, q in zip(pt, qt)]
    best = [max(v["gain"] for v in c["act"].values()) for c in pt]
    out["oracle"] = [(b > 0, max(0.0, b)) for b in best]
    return out


def job(j):
    kind, args = j
    if kind == "seen":
        setting, n, i = args
        src, menu = hh.settings()[setting]
        W = hh.load()[src]
        p = np.random.default_rng([n, i, 17]).permutation(len(W))
        lab, T = [W[k] for k in p[:n]], [W[k] for k in p[n:]]
        return j, run_split(lab[:n // 2], lab[n // 2:], T, menu)
    setting, gi, i = args
    src, menu = hh.settings()[setting]
    W = hh.load()[src]
    gname, is_test = hh.heldout_groups(setting)[gi]
    others = [w for w in W if not is_test(w)]
    T = [w for w in W if is_test(w)]
    p = np.random.default_rng([gi, i, 29]).permutation(len(others))
    r = run_split([others[k] for k in p[:len(others) // 2]], [others[k] for k in p[len(others) // 2:]], T, menu)
    r["_hgroup"] = gname
    return j, r


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    jobs = [("seen", (s, n, i)) for s in hh.settings() for n in [20, 64, 160] for i in range(reps)]
    jobs += [("heldout", (s, gi, i)) for s in hh.settings() for gi in range(len(hh.heldout_groups(s)))
             for i in range(2)]
    with Pool(int(os.environ.get("WORKERS", os.cpu_count()))) as pool:
        res = pool.map(job, jobs, chunksize=1)
    buckets = defaultdict(list)
    for (kind, args), r in res:
        buckets[f"{args[0]}|seen|N={args[1]}" if kind == "seen" else f"{args[0]}|heldout"].append(r)
    report = {"_reps": reps}
    for bk, runs in buckets.items():
        keys = [k for k in runs[0] if not k.startswith("_")]
        report[bk] = {k: sc.summarise(runs, k) for k in keys}
        ref = np.array([100 * np.mean([g for _, g in r["learned_cv"]]) for r in runs])
        refh = np.array([np.mean([d and g <= 0 for d, g in r["learned_cv"]]) for r in runs])
        for k in keys:
            g = np.array([100 * np.mean([x for _, x in r[k]]) for r in runs]) - ref
            h = np.array([np.mean([d and x <= 0 for d, x in r[k]]) for r in runs]) - refh
            report[bk][k]["dgain_vs_learned_cv"] = [float(g.mean()), float(g.std(ddof=1) / math.sqrt(len(g)))]
            report[bk][k]["dharm_vs_learned_cv"] = [float(h.mean()), float(h.std(ddof=1) / math.sqrt(len(h)))]
        print(bk, json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2)) for k, v in report[bk].items()}),
              flush=True)
    json.dump(report, open(ROOT / "results" / "select_best.json", "w"), indent=1)


if __name__ == "__main__":
    main()

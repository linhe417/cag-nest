"""Richer point features for the pattern model of CAG-model and CAG-blend. alpha = 0.1.

v1   features of context_model.point_features
v2   v1 + one-hot identity of the update a + for every other update b:
     1{f_b = f_a} and 1{f_b = f0} + fraction of other updates that keep the f0
     label + share of the f_a label in the batch under f_a and under f0
v2 deep   v2 with a larger boosting model (500 iterations, depth-limited leaves)
CAG-model (lambda = 1) and CAG-blend (K = 16, consensus strata) with each
model, on identical splits, against the CV-tuned learned selector.
Usage: python rich_point.py [reps]
"""
import json
import math
import os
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
from cag.pattern_model import pattern_probs  # noqa: E402
from cag import patterns  # noqa: E402

ALPHA = 0.1
GRID = bl.GRID


def feats_v2(w, menu, a):
    X1, d = i2.point_features(w, menu, a)
    p0, pa = w["p0"], w["pa"][a]
    others = [b for b in menu if b != a]
    cols = [np.full(len(pa), float(a == b)) for b in menu]
    for b in others:
        cols.append((w["pa"][b] == pa).astype(float))
        cols.append((w["pa"][b] == p0).astype(float))
    cols.append(sum((w["pa"][b] == p0).astype(float) for b in others) / len(others))
    k = max(10, int(max(p0.max(), pa.max())) + 1)
    fa = np.bincount(pa, minlength=k) / len(pa)
    f0 = np.bincount(p0, minlength=k) / len(p0)
    cols += [fa[pa], f0[pa], fa[p0], f0[p0]]
    X2 = np.column_stack(cols)[d]
    return np.hstack([X1, X2]), d


def fit(R, menu, fn, deep):
    Xs, ys = [], []
    for w in R:
        for a in menu:
            X, d = fn(w, menu, a)
            Xs.append(X)
            ys.append(patterns(w["y"], w["p0"], w["pa"][a])[d])
    kw = dict(max_iter=500, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0) if deep else \
        dict(max_iter=200, learning_rate=0.08)
    return HistGradientBoostingClassifier(random_state=0, **kw).fit(np.vstack(Xs), np.concatenate(ys))


MODELS = {"v1": (i2.point_features, False), "v2": (feats_v2, False), "v2 deep": (feats_v2, True)}


def prep(w, menu, models, refs, pooled, lam):
    m = w["y"].size
    out = {"m": m, "act": {}, "feats": {a: me.evidence_features(w, menu, a) for a in menu}}
    for a in menu:
        d = w["p0"] != w["pa"][a]
        h = patterns(w["y"], w["p0"], w["pa"][a])[d]
        D = {}
        if len(h):
            s = me.strata_for(w, menu, a, "consensus")[d]
            Ps = np.array([bl.strata_probs(refs[a].get(int(k), pooled[a])) for k in s])
            for mname, (fn, _) in MODELS.items():
                model = models[mname]
                X, _ = fn(w, menu, a)
                Pm = pattern_probs(model, X)
                for tag, l in [("model", 1.0), ("blend", lam)]:
                    P = l * Pm + (1 - l) * Ps
                    D[f"CAG-{tag} {mname}"] = np.stack([i2.dlo_vec(P, g) for g in GRID], 1)
        else:
            for mname in MODELS:
                for tag in ["model", "blend"]:
                    D[f"CAG-{tag} {mname}"] = np.zeros((0, len(GRID)))
        out["act"][a] = dict(D=D, gain=float(h.sum() / m))
    return out


def run_split(R, C, T, menu):
    refs = {a: me.ref_counts(R, menu, a, "consensus") for a in menu}
    pooled = im.pooled_of(refs)
    models = {k: fit(R, menu, fn, deep) for k, (fn, deep) in MODELS.items()}
    lam = len(R) / (len(R) + 16)
    pc = [prep(w, menu, models, refs, pooled, lam) for w in C]
    pt = [prep(w, menu, models, refs, pooled, lam) for w in T]
    out = {"_groups": [sc.true_group(w) for w in T]}
    for name in pc[0]["act"][menu[0]]["D"]:
        g = me.conformal_tau(np.array([bl.sup_score(bl.decisions(c, name)) for c in pc]), ALPHA)
        out[name] = [bl.apply_rule(bl.decisions(c, name), g) for c in pt]
    X = np.array([me.evidence_features(w, menu, a) for w in R for a in menu])
    y = np.array([float(patterns(w["y"], w["p0"], w["pa"][a]).mean()) for w in R for a in menu])
    choice = hh.cv_choice(X, y, np.repeat(np.arange(len(R)), len(menu)))
    reg = hh.VARIANTS[choice]().fit(X, y)

    def pick(c):
        q = dict(zip(menu, reg.predict(np.array([c["feats"][a] for a in menu]))))
        a = max(q, key=q.get)
        return a, q[a]
    s = [v if c["act"][a]["gain"] <= 0 else -math.inf for c in pc for a, v in [pick(c)]]
    tau = me.conformal_tau(np.array(s), ALPHA)
    out["learned_cv"] = [(v > tau, c["act"][a]["gain"] if v > tau else 0.0) for c in pt for a, v in [pick(c)]]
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
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 10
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
        ref = np.array([100 * np.mean([g for _, g in r["CAG-blend v1"]]) for r in runs])
        for k in keys:
            g = np.array([100 * np.mean([x for _, x in r[k]]) for r in runs]) - ref
            report[bk][k]["dgain_vs_blend_v1"] = [float(g.mean()), float(g.std(ddof=1) / math.sqrt(len(g)))]
        print(bk, json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2)) for k, v in report[bk].items()}),
              flush=True)
    json.dump(report, open(ROOT / "results" / "rich_point.json", "w"), indent=1)


if __name__ == "__main__":
    main()

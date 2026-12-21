"""CAG-blend: r(x) = lam * r_model(x) + (1 - lam) * r_strata(s(x)),
lam = n_ref / (n_ref + K). Same splits as compare_scores.py.
"""
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
import gridsup as im  # noqa: E402
import context_model as i2  # noqa: E402
import meta_eval as me  # noqa: E402
import cifar10c as cf  # noqa: E402
from cag.pattern_model import pattern_probs  # noqa: E402
from cag import patterns  # noqa: E402

GRID = np.exp(np.linspace(math.log(0.05), math.log(50), 30))
ALPHA = 0.1
rng = np.random.default_rng(123)


def strata_probs(counts):
    c = np.asarray(counts, float) + 0.5
    return c / c.sum()


def prep(w, menu, model, refs, pooled, lams):
    m = w["y"].size
    out = {"m": m, "act": {}, "feats": {a: me.evidence_features(w, menu, a) for a in menu}}
    for a in menu:
        X, d = i2.point_features(w, menu, a)
        h = patterns(w["y"], w["p0"], w["pa"][a])[d]
        s = me.strata_for(w, menu, a, "consensus")[d]
        if len(h):
            Pm = pattern_probs(model, X)
            Ps = np.array([strata_probs(refs[a].get(int(k), pooled[a])) for k in s])
        else:
            Pm = Ps = np.zeros((0, 3))
        D = {}
        for name, lam in lams.items():
            P = lam * Pm + (1 - lam) * Ps
            D[name] = np.stack([i2.dlo_vec(P, g) for g in GRID], 1) if len(h) else np.zeros((0, len(GRID)))
        out["act"][a] = dict(D=D, gain=float(h.sum() / m))
    return out


def decisions(c, name):
    m, res = c["m"], []
    for gi in range(len(GRID)):
        sc = {a: float(v["D"][name][:, gi].sum() / m) for a, v in c["act"].items()}
        a = max(sc, key=sc.get)
        res.append((sc[a] > 0, c["act"][a]["gain"] if sc[a] > 0 else 0.0))
    return res


def sup_score(dec):
    bad = [GRID[i] for i, (dep, g) in enumerate(dec) if dep and g <= 0]
    return max(bad) if bad else 0.0


def apply_rule(dec, g_hat):
    if not np.isfinite(g_hat):
        return False, 0.0
    idx = np.nonzero(GRID > g_hat)[0]
    return dec[idx[0]] if idx.size else (False, 0.0)


def one(worlds, menu, n):
    p = rng.permutation(len(worlds))
    lab, test = [worlds[i] for i in p[:n]], [worlds[i] for i in p[n:]]
    R, C = lab[:n // 2], lab[n // 2:]
    refs = {a: me.ref_counts(R, menu, a, "consensus") for a in menu}
    pooled = im.pooled_of(refs)
    model = i2.fit_pattern_model(R, menu)
    nr = len(R)
    lams = {"strata": 0.0, "model": 1.0, "blend K=16": nr / (nr + 16), "blend K=64": nr / (nr + 64),
            "blend 0.5": 0.5}
    pc = [prep(w, menu, model, refs, pooled, lams) for w in C]
    pt = [prep(w, menu, model, refs, pooled, lams) for w in test]
    out = {}
    for name in lams:
        g_hat = me.conformal_tau(np.array([sup_score(decisions(c, name)) for c in pc]), ALPHA)
        o = [apply_rule(decisions(c, name), g_hat) for c in pt]
        out[name] = dict(harm=float(np.mean([d and g <= 0 for d, g in o])),
                         gain=100 * float(np.mean([g for _, g in o])))
    pr = [prep(w, menu, model, refs, pooled, {"strata": 0.0}) for w in R]
    X = np.array([c["feats"][a] for c in pr for a in menu])
    y = np.array([c["act"][a]["gain"] for c in pr for a in menu])
    rf = RandomForestRegressor(200, min_samples_leaf=3, random_state=0, n_jobs=1).fit(X, y)

    def pick(c):
        q = dict(zip(menu, rf.predict(np.array([c["feats"][a] for a in menu]))))
        a = max(q, key=q.get)
        return a, q[a]
    sc = [v if c["act"][a]["gain"] <= 0 else -math.inf for c in pc for a, v in [pick(c)]]
    tau = me.conformal_tau(np.array(sc), ALPHA)
    o = [(v > tau, c["act"][a]["gain"] if v > tau else 0.0) for c in pt for a, v in [pick(c)]]
    out["learned"] = dict(harm=float(np.mean([d and g <= 0 for d, g in o])),
                          gain=100 * float(np.mean([g for _, g in o])))
    out["oracle"] = dict(harm=0.0, gain=100 * float(np.mean([max(0.0, max(v["gain"] for v in c["act"].values()))
                                                              for c in pt])))
    return out


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    rep = {}
    D = pickle.load(open(ROOT / "results" / "meta_worlds.pkl", "rb"))
    C = pickle.load(open(ROOT / "results" / "cifar10c_worlds.pkl", "rb"))
    for name, worlds, menu in [("cifar", C, cf.MENU), ("digits_tta", D, me.MENUS["tta"]),
                               ("digits_replace", D, me.MENUS["replace"])]:
        for n in [20, 64, 160]:
            runs = [one(worlds, menu, n) for _ in range(reps)]
            key = f"{name}|N={n}"
            rep[key] = {k: {mm: float(np.mean([r[k][mm] for r in runs])) for mm in runs[0][k]} for k in runs[0]}
            rep[key]["_se_gain"] = {k: float(np.std([r[k]["gain"] for r in runs]) / math.sqrt(reps)) for k in runs[0]}
            print(key, json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2))
                                   for k, v in rep[key].items() if not k.startswith("_")}), flush=True)
            json.dump(rep, open(ROOT / "results" / "blend.json", "w"), indent=1)


if __name__ == "__main__":
    main()

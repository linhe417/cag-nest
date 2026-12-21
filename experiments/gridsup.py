"""Grid calibration for Gamma-indexed rules that need not be monotone.

For each labelled domain, S = max{Gamma on grid : rule(Gamma) deploys a
harmful model}, or 0. Deploy at the smallest grid value above the conformal
quantile of S.

Rules:
    cag_lcb      finite-sample lower bound
    cag_plugin   point estimate sum_s n_s Delta^-_Gamma(r_s) / m
    cag_partial  switch only strata with Delta^-_Gamma > 0
    learned      random forest on evidence features, trained on the
                 reference domains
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
sys.path.insert(0, str(ROOT))
import meta_eval as me  # noqa: E402
import cifar10c as cf  # noqa: E402
from cag import delta_bounds, transductive_lcb, patterns  # noqa: E402

ALPHA = 0.1
STRATA = "consensus"
GRID = np.exp(np.linspace(math.log(0.05), math.log(50), 50))
rng = np.random.default_rng(3)


def dlo(counts, g):
    c = np.asarray(counts, float) + 0.5          # Jeffreys smoothing
    return delta_bounds(c[0], c[1], c[2], g)[0]


def prep(w, menu, refs, pooled):
    """Per action: target flip strata, true h on flips, Delta^- per stratum per Gamma."""
    m = w["y"].size
    out = {"m": m, "act": {}}
    for a in menu:
        d = w["p0"] != w["pa"][a]
        s = me.strata_for(w, menu, a, STRATA)[d]
        h = patterns(w["y"], w["p0"], w["pa"][a])[d]
        strata = np.unique(s)
        n = np.array([(s == k).sum() for k in strata])
        hs = np.array([h[s == k].sum() for k in strata])
        ref = [refs[a].get(int(k), pooled[a]) for k in strata]
        D = np.array([[dlo(r, g) for g in GRID] for r in ref]) if len(strata) else np.zeros((0, len(GRID)))
        lcb = np.array([transductive_lcb(s, m, refs[a], g, me.DELTA_IN / len(menu)).lcb for g in GRID])
        out["act"][a] = dict(n=n, hs=hs, D=D, lcb=lcb, gain=float(h.sum() / m))
    out["feats"] = {a: me.evidence_features(w, menu, a) for a in menu}
    return out


def decisions(c):
    """For every grid Gamma: (deployed?, true gain) for each rule."""
    m = c["m"]
    res = {k: [] for k in ["cag_lcb", "cag_plugin", "cag_partial"]}
    for gi in range(len(GRID)):
        lcb = {a: v["lcb"][gi] for a, v in c["act"].items()}
        a = max(lcb, key=lcb.get)
        res["cag_lcb"].append((lcb[a] > 0, c["act"][a]["gain"] if lcb[a] > 0 else 0.0))
        plug = {a: float((v["n"] * v["D"][:, gi]).sum() / m) for a, v in c["act"].items()}
        a = max(plug, key=plug.get)
        res["cag_plugin"].append((plug[a] > 0, c["act"][a]["gain"] if plug[a] > 0 else 0.0))
        part = {}
        for a, v in c["act"].items():
            keep = v["D"][:, gi] > 0
            part[a] = (float((v["n"][keep] * v["D"][keep, gi]).sum() / m), float(v["hs"][keep].sum() / m))
        a = max(part, key=lambda k: part[k][0])
        res["cag_partial"].append((part[a][0] > 0, part[a][1] if part[a][0] > 0 else 0.0))
    return res


def sup_score(dec):
    bad = [GRID[i] for i, (dep, g) in enumerate(dec) if dep and g <= 0]
    return max(bad) if bad else 0.0


def apply_rule(dec, g_hat):
    if not np.isfinite(g_hat):
        return False, 0.0
    idx = np.nonzero(GRID > g_hat)[0]
    if idx.size == 0:
        return False, 0.0
    return dec[idx[0]]


def evaluate(train, cal, test, menu):
    out = {}
    dcal = [decisions(c) for c in cal]
    dtest = [decisions(c) for c in test]
    for rule in ["cag_lcb", "cag_plugin", "cag_partial"]:
        g_hat = me.conformal_tau(np.array([sup_score(d[rule]) for d in dcal]), ALPHA)
        o = [apply_rule(d[rule], g_hat) for d in dtest]
        out[rule] = dict(harm=float(np.mean([dep and g <= 0 for dep, g in o])),
                         gain=100 * float(np.mean([g for _, g in o])), g_hat=float(g_hat))
    X = np.array([c["feats"][a] for c in train for a in menu])
    y = np.array([c["act"][a]["gain"] for c in train for a in menu])
    rf = RandomForestRegressor(200, min_samples_leaf=3, random_state=0, n_jobs=1).fit(X, y)

    def pick(c):
        p = dict(zip(menu, rf.predict(np.array([c["feats"][a] for a in menu]))))
        a = max(p, key=p.get)
        return a, p[a]
    sc = []
    for c in cal:
        a, p = pick(c)
        sc.append(p if c["act"][a]["gain"] <= 0 else -math.inf)
    tau = me.conformal_tau(np.array(sc), ALPHA)
    o = []
    for c in test:
        a, p = pick(c)
        o.append((p > tau, c["act"][a]["gain"] if p > tau else 0.0))
    out["learned"] = dict(harm=float(np.mean([dep and g <= 0 for dep, g in o])),
                          gain=100 * float(np.mean([g for _, g in o])))
    out["oracle"] = dict(harm=0.0, gain=100 * float(np.mean([max(0.0, max(v["gain"] for v in c["act"].values()))
                                                              for c in test])))
    return out


def avg(runs):
    return {k: {m: float(np.mean([r[k][m] for r in runs])) for m in runs[0][k]} for k in runs[0]}


def pooled_of(refs):
    return {a: tuple(int(sum(v[i] for v in r.values())) for i in range(3)) for a, r in refs.items()}


def seen(worlds, menu, n_ref, n_cal, splits):
    p = rng.permutation(len(worlds))
    R = [worlds[i] for i in p[:n_ref]]
    pool = [worlds[i] for i in p[n_ref:]]
    refs = {a: me.ref_counts(R, menu, a, STRATA) for a in menu}
    pooled = pooled_of(refs)
    tr = [prep(w, menu, refs, pooled) for w in R]   # learned trains on the reference domains
    cache = [prep(w, menu, refs, pooled) for w in pool]
    runs = []
    for _ in range(splits):
        q = rng.permutation(len(cache))
        runs.append(evaluate(tr, [cache[i] for i in q[:n_cal]], [cache[i] for i in q[n_cal:]], menu))
    return avg(runs)


def heldout(worlds, menu, key):
    groups = sorted({key(w) for w in worlds})
    runs = []
    for gname in groups:
        others = [w for w in worlds if key(w) != gname]
        tst = [w for w in worlds if key(w) == gname]
        if len(tst) < 5:
            continue
        p = rng.permutation(len(others))
        R = [others[i] for i in p[:len(others) // 2]]
        C = [others[i] for i in p[len(others) // 2:]]
        refs = {a: me.ref_counts(R, menu, a, STRATA) for a in menu}
        pooled = pooled_of(refs)
        runs.append(evaluate([prep(w, menu, refs, pooled) for w in R],
                             [prep(w, menu, refs, pooled) for w in C],
                             [prep(w, menu, refs, pooled) for w in tst], menu))
    return avg(runs)


def show(name, r):
    print(name, json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2)) for k, v in r.items()}), flush=True)


def main():
    report = {}
    C = pickle.load(open(ROOT / "results" / "cifar10c_worlds.pkl", "rb"))
    report["cifar_seen"] = seen(C, cf.MENU, 100, 130, 100); show("cifar seen", report["cifar_seen"])
    report["cifar_heldout"] = heldout(C, cf.MENU, lambda w: w["fams"][0]); show("cifar heldout", report["cifar_heldout"])
    D = pickle.load(open(ROOT / "results" / "meta_worlds.pkl", "rb"))
    for name, menu in me.MENUS.items():
        report[f"digits_{name}"] = seen(D, menu, 100, 200, 100); show(f"digits {name}", report[f"digits_{name}"])
    json.dump(report, open(ROOT / "results" / "gridsup.json", "w"), indent=1)


if __name__ == "__main__":
    main()

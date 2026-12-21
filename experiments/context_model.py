"""CAG-model: reference law predicted per flip point.

Features combine point-level signals (agreement, confidences, collapse flag)
with domain context (batch size, flip rate, entropy and confidence shifts).
Rules: cag_model (whole update) and cag_model_point (per point).
Calibration as in gridsup.py.
"""
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import meta_eval as me  # noqa: E402
import gridsup as im  # noqa: E402
import cifar10c as cf  # noqa: E402
from cag.pattern_model import pattern_probs  # noqa: E402
from cag import patterns  # noqa: E402

GRID = im.GRID
rng = np.random.default_rng(5)


def dlo_vec(P, g):
    """Vectorised Delta^-_Gamma for rows P = (p_minus, p_zero, p_plus)."""
    pm, p0, pp = P[:, 0], P[:, 1], P[:, 2]
    n = pp / g - g * pm
    c = np.where(n < 0, 1.0 / g, g)
    return n / (pp / g + g * pm + c * p0)


def point_features(w, menu, a):
    p0, pa, c0, ca = w["p0"], w["pa"][a], w["c0"], w["ca"][a]
    d = p0 != pa
    others = [b for b in menu if b != a]
    agree = sum((w["pa"][b] == pa).astype(float) for b in others) / max(len(others), 1)
    coll = me.collapse_flag(p0, pa)
    k = max(10, int(max(p0.max(), pa.max())) + 1)
    f0 = np.bincount(p0, minlength=k) + 1.0
    fa = np.bincount(pa, minlength=k) + 1.0
    ratio = np.log((fa / f0)[pa])
    dom = me.evidence_features(w, menu, a)          # domain context
    X = np.column_stack([agree, ca, c0, coll, ratio] + [np.full(len(pa), v) for v in dom])
    return X[d], d


def fit_pattern_model(R, menu):
    Xs, ys = [], []
    for w in R:
        for a in menu:
            X, d = point_features(w, menu, a)
            h = patterns(w["y"], w["p0"], w["pa"][a])[d]
            Xs.append(X); ys.append(h)
    X, y = np.vstack(Xs), np.concatenate(ys)
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, random_state=0).fit(X, y)


def prep(w, menu, model):
    m = w["y"].size
    out = {"m": m, "act": {}, "feats": {a: me.evidence_features(w, menu, a) for a in menu}}
    for a in menu:
        X, d = point_features(w, menu, a)
        h = patterns(w["y"], w["p0"], w["pa"][a])[d]
        if len(h):
            P = pattern_probs(model, X)
            D = np.stack([dlo_vec(P, g) for g in GRID], 1)   # points x grid
        else:
            D = np.zeros((0, len(GRID)))
        out["act"][a] = dict(h=h, D=D, gain=float(h.sum() / m))
    return out


def decisions(c):
    m = c["m"]
    res = {"cag_model": [], "cag_model_point": []}
    for gi in range(len(GRID)):
        whole = {a: float(v["D"][:, gi].sum() / m) for a, v in c["act"].items()}
        a = max(whole, key=whole.get)
        res["cag_model"].append((whole[a] > 0, c["act"][a]["gain"] if whole[a] > 0 else 0.0))
        part = {}
        for a, v in c["act"].items():
            k = v["D"][:, gi] > 0
            part[a] = (float(v["D"][k, gi].sum() / m), float(v["h"][k].sum() / m))
        a = max(part, key=lambda z: part[z][0])
        res["cag_model_point"].append((part[a][0] > 0, part[a][1] if part[a][0] > 0 else 0.0))
    return res


def evaluate(train, cal, test, menu):
    out = {}
    dcal = [decisions(c) for c in cal]
    dtest = [decisions(c) for c in test]
    for rule in ["cag_model", "cag_model_point"]:
        g_hat = me.conformal_tau(np.array([im.sup_score(d[rule]) for d in dcal]), im.ALPHA)
        o = [im.apply_rule(d[rule], g_hat) for d in dtest]
        out[rule] = dict(harm=float(np.mean([dep and g <= 0 for dep, g in o])),
                         gain=100 * float(np.mean([g for _, g in o])), g_hat=float(g_hat))
    ref = im.evaluate(train, cal, test, menu)   # learned + oracle on the same split
    out["learned"] = ref["learned"]; out["oracle"] = ref["oracle"]
    return out


def prep_both(w, menu, model, refs, pooled):
    a = prep(w, menu, model)
    b = im.prep(w, menu, refs, pooled)
    for k in menu:                       # im.evaluate needs act[a]['gain'] and the lcb path
        a["act"][k].update(n=b["act"][k]["n"], hs=b["act"][k]["hs"], lcb=b["act"][k]["lcb"],
                           D_strata=b["act"][k]["D"])
    return a


def seen(worlds, menu, n_ref, n_cal, splits):
    p = rng.permutation(len(worlds))
    R = [worlds[i] for i in p[:n_ref]]
    pool = [worlds[i] for i in p[n_ref:]]
    model = fit_pattern_model(R, menu)
    tr = [prep(w, menu, model) for w in R]
    cache = [prep(w, menu, model) for w in pool]
    runs = []
    for _ in range(splits):
        q = rng.permutation(len(cache))
        runs.append(evaluate_lite(tr, [cache[i] for i in q[:n_cal]], [cache[i] for i in q[n_cal:]], menu))
    return im.avg(runs)


def evaluate_lite(train, cal, test, menu):
    """cag_model rules + learned selector + oracle (learned part copied from im.evaluate)."""
    out = {}
    dcal = [decisions(c) for c in cal]
    dtest = [decisions(c) for c in test]
    for rule in ["cag_model", "cag_model_point"]:
        g_hat = me.conformal_tau(np.array([im.sup_score(d[rule]) for d in dcal]), im.ALPHA)
        o = [im.apply_rule(d[rule], g_hat) for d in dtest]
        out[rule] = dict(harm=float(np.mean([dep and g <= 0 for dep, g in o])),
                         gain=100 * float(np.mean([g for _, g in o])))
    from sklearn.ensemble import RandomForestRegressor
    X = np.array([c["feats"][a] for c in train for a in menu])
    y = np.array([c["act"][a]["gain"] for c in train for a in menu])
    rf = RandomForestRegressor(200, min_samples_leaf=3, random_state=0, n_jobs=1).fit(X, y)

    def pick(c):
        pr = dict(zip(menu, rf.predict(np.array([c["feats"][a] for a in menu]))))
        a = max(pr, key=pr.get)
        return a, pr[a]
    sc = [p if c["act"][a]["gain"] <= 0 else -math.inf for c in cal for a, p in [pick(c)]]
    tau = me.conformal_tau(np.array(sc), im.ALPHA)
    o = [(p > tau, c["act"][a]["gain"] if p > tau else 0.0) for c in test for a, p in [pick(c)]]
    out["learned"] = dict(harm=float(np.mean([d and g <= 0 for d, g in o])),
                          gain=100 * float(np.mean([g for _, g in o])))
    out["oracle"] = dict(harm=0.0, gain=100 * float(np.mean([max(0.0, max(v["gain"] for v in c["act"].values()))
                                                              for c in test])))
    return out


def heldout(worlds, menu, key):
    runs = []
    for gname in sorted({key(w) for w in worlds}):
        others = [w for w in worlds if key(w) != gname]
        tst = [w for w in worlds if key(w) == gname]
        if len(tst) < 5:
            continue
        p = rng.permutation(len(others))
        R = [others[i] for i in p[:len(others) // 2]]
        C = [others[i] for i in p[len(others) // 2:]]
        model = fit_pattern_model(R, menu)
        runs.append(evaluate_lite([prep(w, menu, model) for w in R], [prep(w, menu, model) for w in C],
                                  [prep(w, menu, model) for w in tst], menu))
    return im.avg(runs)


def main():
    report = {}
    C = pickle.load(open(ROOT / "results" / "cifar10c_worlds.pkl", "rb"))
    report["cifar_seen"] = seen(C, cf.MENU, 100, 130, 100); im.show("cifar seen", report["cifar_seen"])
    report["cifar_heldout"] = heldout(C, cf.MENU, lambda w: w["fams"][0]); im.show("cifar heldout", report["cifar_heldout"])
    D = pickle.load(open(ROOT / "results" / "meta_worlds.pkl", "rb"))
    for name, menu in me.MENUS.items():
        report[f"digits_{name}"] = seen(D, menu, 100, 200, 100); im.show(f"digits {name}", report[f"digits_{name}"])
    json.dump(report, open(ROOT / "results" / "context_model.json", "w"), indent=1)


if __name__ == "__main__":
    main()

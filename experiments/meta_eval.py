"""Meta-shift evaluation on Digits.

R = 100 reference domains, pool = remaining 300.
iid:     500 random splits of the pool into 200 calibration and 100 test domains.
holdout: for each family f, reference and calibration exclude f and the test
         set is every pool domain containing f.
A deployment is harmful if the deployed update has gain <= 0.
"""
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cag import (transductive_lcb, merge_counts, patterns, consensus_strata,  # noqa: E402
                 calibrate_gamma)
from meta_build import FAMILIES, GEOM  # noqa: E402
from cag.bounds import _cp_upper  # noqa: E402

MENUS = {"tta": ["bn", "tent", "tent_hi", "pl"],
         "replace": ["logreg", "svm", "rf", "mlp", "cnn_aug"]}
GRID = np.exp(np.linspace(math.log(0.2), math.log(50), 80))
DELTA_IN = 0.1   # internal per-menu level for the LCB (part of the rule)
N_SPLITS = 500
rng = np.random.default_rng(0)


def collapse_flag(p0, pa, ratio=1.5, k=10):
    """Point-wise collapse signal: the new label is a class that f_a predicts
    much more often in this batch than f0 does (AETTA-style, per point)."""
    k = max(k, int(max(p0.max(), pa.max())) + 1)
    f0 = np.bincount(p0, minlength=k) + 1.0
    fa = np.bincount(pa, minlength=k) + 1.0
    return ((fa / f0)[pa] > ratio).astype(int)


def strata_for(w, menu, a, kind):
    if kind == "consensus":
        return consensus_strata({b: w["pa"][b] for b in menu}, {b: w["ca"][b] for b in menu}, a)
    if kind == "consensus_collapse":
        base = consensus_strata({b: w["pa"][b] for b in menu}, {b: w["ca"][b] for b in menu}, a)
        return base * 2 + collapse_flag(w["p0"], w["pa"][a])
    return np.digitize(w["c0"], [0.5, 0.7, 0.9])


def ref_counts(worlds, menu, a, kind):
    out = []
    for v in worlds:
        d = v["p0"] != v["pa"][a]
        h = patterns(v["y"], v["p0"], v["pa"][a])[d]
        s = strata_for(v, menu, a, kind)[d]
        out.append({int(k): (int((h[s == k] == -1).sum()), int((h[s == k] == 0).sum()),
                             int((h[s == k] == 1).sum())) for k in np.unique(s)})
    return merge_counts(*out)


def world_cache(w, menu, refs, kind):
    """LCB on the Gamma grid, true gains, heuristic estimates."""
    m = w["y"].size
    lcb = {}
    for a in menu:
        d = w["p0"] != w["pa"][a]
        s = strata_for(w, menu, a, kind)[d]
        lcb[a] = np.array([transductive_lcb(s, m, refs[a], g, DELTA_IN / len(menu)).lcb for g in GRID])
    gains = {a: float(patterns(w["y"], w["p0"], w["pa"][a]).mean()) for a in menu}
    conf = {a: float(w["ca"][a].mean() - w["c0"].mean()) for a in menu}
    atc = {a: float((w["ca"][a] > 0.9).mean() - (w["c0"] > 0.9).mean()) for a in menu}
    flips = {a: int((w["p0"] != w["pa"][a]).sum()) for a in menu}
    feats = {a: evidence_features(w, menu, a) for a in menu}
    return dict(lcb=lcb, gains=gains, conf=conf, atc=atc, flips=flips, m=m, feats=feats)


def _marg_entropy(pred, k=10):
    p = np.bincount(pred, minlength=k) / max(len(pred), 1)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def evidence_features(w, menu, a):
    """Features for the learned selector: flip rate, confidence shift,
    prediction-marginal entropy, agreement on flips, batch size."""
    p0, pa, c0, ca = w["p0"], w["pa"][a], w["c0"], w["ca"][a]
    d = p0 != pa
    others = [b for b in menu if b != a]
    agree = sum((w["pa"][b] == pa).astype(float) for b in others) / max(len(others), 1)
    return [d.mean(), c0.mean(), ca.mean(), ca.mean() - c0.mean(),
            (ca > 0.9).mean() - (c0 > 0.9).mean(), _marg_entropy(p0), _marg_entropy(pa),
            _marg_entropy(pa) - _marg_entropy(p0), float(agree[d].mean()) if d.any() else 1.0,
            float(np.log2(w.get("b", 64)))]


def gamma_star_grid(lcb_row):
    """First grid Gamma with LCB <= 0 (0 if not certified at Gamma=1)."""
    if lcb_row[0] <= 0:
        return 0.0
    idx = np.nonzero(lcb_row <= 0)[0]
    return float(GRID[idx[0]]) if idx.size else math.inf


def cag_decide(c, gamma):
    if not np.isfinite(gamma):
        return "keep"
    gi = int(np.searchsorted(GRID, gamma - 1e-12))
    if gi >= len(GRID):
        return "keep"
    vals = {a: c["lcb"][a][gi] for a in c["lcb"]}
    a = max(vals, key=vals.get)
    return a if vals[a] > 0 else "keep"


def heur_decide(c, key, tau):
    est = c[key]
    a = max(est, key=est.get)
    return a if est[a] > tau else "keep"


def cag_score(c):
    bad = [gamma_star_grid(c["lcb"][a]) for a in c["gains"] if c["gains"][a] <= 0]
    return max(bad) if bad else 0.0


def heur_score(c, key):
    """Smallest tau that blocks every harmful update: max est over harmful a."""
    bad = [c[key][a] for a in c["gains"] if c["gains"][a] <= 0]
    return max(bad) if bad else -math.inf


def conformal_tau(scores, alpha):
    s = np.sort(scores); n = s.size; k = math.ceil((n + 1) * (1 - alpha))
    return math.inf if k > n else float(s[k - 1])


def outcome(c, a):
    g = 0.0 if a == "keep" else c["gains"][a]
    return g, (a != "keep") and g <= 0, a != "keep"


def evaluate(cal, test, alpha):
    res = {}
    g_hat = calibrate_gamma([cag_score(c) for c in cal], alpha, floor=float(GRID[0]))
    methods = {f"CAG conformal": lambda c: cag_decide(c, g_hat)}
    for gm in [1.0, 1.5, 2.0]:
        methods[f"CAG fixed G={gm}"] = (lambda gm: lambda c: cag_decide(c, gm))(gm)
    for key in ["conf", "atc"]:
        tau = conformal_tau(np.array([heur_score(c, key) for c in cal]), alpha)
        methods[f"{key} conformal"] = (lambda key, tau: lambda c: heur_decide(c, key, tau))(key, tau)
        methods[f"{key} plug-in"] = (lambda key: lambda c: heur_decide(c, key, 0.0))(key)
    menu = list(cal[0]["gains"])
    best_fixed = max(menu, key=lambda a: np.mean([c["gains"][a] for c in cal]))
    methods["always best-on-cal"] = lambda c: best_fixed

    # Learned selector: random forest regressing the gain on evidence features.
    def fit(rows):
        X = np.array([c["feats"][a] for c in rows for a in menu])
        y = np.array([c["gains"][a] for c in rows for a in menu])
        return RandomForestRegressor(100, min_samples_leaf=3, random_state=0, n_jobs=1).fit(X, y)

    def preds(model, c):
        return dict(zip(menu, model.predict(np.array([c["feats"][a] for a in menu]))))

    # Hybrid: learned selector whose features also include CAG's certificate
    # (LCB at Gamma in {0.5, 1, 2} and log robustness value).
    gi = [int(np.searchsorted(GRID, g)) for g in (0.5, 1.0, 2.0)]

    def hfeat(c, a):
        gs = gamma_star_grid(c["lcb"][a])
        return list(c["feats"][a]) + [c["lcb"][a][i] for i in gi] + [math.log(min(max(gs, 0.1), 60.0))]

    def hfit(rows):
        X = np.array([hfeat(c, a) for c in rows for a in menu])
        y = np.array([c["gains"][a] for c in rows for a in menu])
        return RandomForestRegressor(100, min_samples_leaf=3, random_state=0, n_jobs=1).fit(X, y)

    def hpreds(model, c):
        return dict(zip(menu, model.predict(np.array([hfeat(c, a) for a in menu]))))

    h_a = hfit(cal[:len(cal) // 2])
    hsc = [max([v for a, v in hpreds(h_a, c).items() if c["gains"][a] <= 0], default=-math.inf)
           for c in cal[len(cal) // 2:]]
    tau_h = conformal_tau(np.array(hsc), alpha)
    methods["CAG+learned conformal"] = lambda c: heur_decide({"p": hpreds(h_a, c)}, "p", tau_h)

    rf_all = fit(cal)
    methods["learned selector plug-in"] = lambda c: heur_decide({"p": preds(rf_all, c)}, "p", 0.0)
    half = len(cal) // 2
    rf_a = fit(cal[:half])
    sc = [max([v for a, v in preds(rf_a, c).items() if c["gains"][a] <= 0], default=-math.inf)
          for c in cal[half:]]
    tau_rf = conformal_tau(np.array(sc), alpha)
    methods["learned selector conformal"] = lambda c: heur_decide({"p": preds(rf_a, c)}, "p", tau_rf)

    # DISCERN zero-label tier: certify an update whose disagreement upper
    # bound is below eps (B = 1 for 0-1 loss); pick the largest such change.
    def discern(c, eps=0.01):
        ok = {a: c["flips"][a] for a in menu
              if _cp_upper(c["flips"][a], c["m"], alpha / len(menu)) < eps and c["flips"][a] > 0}
        return max(ok, key=ok.get) if ok else "keep"
    methods["DISCERN zero-label (eps=0.01)"] = discern
    for name, fn in methods.items():
        o = [outcome(c, fn(c)) for c in test]
        res[name] = dict(harm=np.mean([x[1] for x in o]), deploy=np.mean([x[2] for x in o]),
                         gain=100 * np.mean([x[0] for x in o]))
    res["oracle"] = dict(harm=0.0, deploy=np.nan,
                         gain=100 * np.mean([max(0.0, max(c["gains"].values())) for c in test]))
    res["_gamma_hat"] = g_hat
    return res


def average(list_of_res):
    keys = [k for k in list_of_res[0] if not k.startswith("_")]
    out = {k: {m: float(np.nanmean([r[k][m] for r in list_of_res])) for m in ["harm", "deploy", "gain"]}
           for k in keys}
    out["_gamma_hat_median"] = float(np.median([r["_gamma_hat"] for r in list_of_res]))
    return out


def main():
    worlds = pickle.load(open(ROOT / "results" / "meta_worlds.pkl", "rb"))
    R, pool = worlds[:100], worlds[100:]
    report = {}
    for menu_name, menu in MENUS.items():
        for kind in ["consensus", "conf0"]:
            refs = {a: ref_counts(R, menu, a, kind) for a in menu}
            caches = [world_cache(w, menu, refs, kind) for w in pool]
            for alpha in [0.05, 0.1, 0.2]:
                runs = []
                for _ in range(N_SPLITS):
                    perm = rng.permutation(len(pool))
                    runs.append(evaluate([caches[i] for i in perm[:200]],
                                         [caches[i] for i in perm[200:]], alpha))
                report[f"iid|{menu_name}|{kind}|alpha={alpha}"] = average(runs)
                print(menu_name, kind, alpha, json.dumps(
                    {k: v for k, v in report[f"iid|{menu_name}|{kind}|alpha={alpha}"].items()
                     if k in ("CAG conformal", "conf conformal", "atc conformal", "_gamma_hat_median")}),
                    flush=True)
        # family hold-out stress test (consensus strata, alpha = 0.1)
        ho = {}
        for f in FAMILIES:
            Rf = [w for w in R if f not in w["fams"]]
            refs = {a: ref_counts(Rf, menu, a, "consensus") for a in menu}
            cal = [world_cache(w, menu, refs, "consensus") for w in pool if f not in w["fams"]]
            test = [world_cache(w, menu, refs, "consensus") for w in pool if f in w["fams"]]
            if len(test) >= 5:
                ho[f] = evaluate(cal, test, 0.1)
                ho[f]["_n_test"] = len(test)
        report[f"holdout|{menu_name}"] = {
            "per_family": {f: {k: (v if k.startswith("_") else {m: float(x) for m, x in v.items()})
                               for k, v in r.items()} for f, r in ho.items()},
            "mean": {k: {m: float(np.nanmean([r[k][m] for r in ho.values()])) for m in ["harm", "deploy", "gain"]}
                     for k in ho[next(iter(ho))] if not k.startswith("_")}}
        print(menu_name, "holdout mean",
              json.dumps({k: v for k, v in report[f"holdout|{menu_name}"]["mean"].items()
                          if k in ("CAG conformal", "conf conformal", "atc conformal")}), flush=True)
    json.dump(report, open(ROOT / "results" / "meta_eval.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()

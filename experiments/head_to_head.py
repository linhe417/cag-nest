"""Stratified CAG, CAG-model and CAG-blend against tuned learned selectors,
on identical splits.

Learned selector variants (gain regression on evidence features, conformal
threshold on the calibration domains, as in blend.py):
    rf          random forest, 200 trees, min_samples_leaf=3 (used in the paper)
    rf_deep     500 trees, min_samples_leaf=1
    rf_shallow  500 trees, min_samples_leaf=10
    hgb         gradient boosting
    ridge       ridge regression on standardised features
    knn         10-nearest neighbours on standardised features
    learned_cv  variant chosen by grouped cross-validation on the reference
                domains (a legitimate tuning procedure)
    learned_best  best variant on the test domains, chosen after the fact
                  (optimistic upper bound for the baseline)

Protocols:
    seen     N labelled domains (half reference, half calibration), all other
             domains are test; N in {20, 64, 160}.
    heldout  CIFAR-10-C: one corruption is the test set; Digits: every domain
             containing one family is the test set. The remaining domains are
             split at random into reference and calibration halves, 4 times.

Every run stores per-method results so that paired differences can be
reported. Usage: python head_to_head.py [reps]
"""
import json
import math
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
import blend as bl  # noqa: E402
import gridsup as im  # noqa: E402
import context_model as i2  # noqa: E402
import meta_eval as me  # noqa: E402
import cifar10c as cf  # noqa: E402

ALPHA = 0.1
KS = [8, 16, 32, 64]
VARIANTS = {
    "rf": lambda: RandomForestRegressor(200, min_samples_leaf=3, random_state=0, n_jobs=1),
    "rf_deep": lambda: RandomForestRegressor(500, min_samples_leaf=1, random_state=0, n_jobs=1),
    "rf_shallow": lambda: RandomForestRegressor(500, min_samples_leaf=10, random_state=0, n_jobs=1),
    "hgb": lambda: HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=0),
    "ridge": lambda: make_pipeline(StandardScaler(), Ridge(1.0)),
    "knn": lambda: make_pipeline(StandardScaler(), KNeighborsRegressor(10)),
}
DATA = {}


WITH_MODERN = os.environ.get("WITH_MODERN") == "1"
MODERN_MENU = ["bn", "tent", "tent_hi", "pl", "eata", "sar"]


def extra_worlds():
    """EXTRA_WORLDS="name=path:upd1,upd2,...;name2=..." adds world caches as settings (path relative to results/)."""
    out = {}
    for item in filter(None, os.environ.get("EXTRA_WORLDS", "").split(";")):
        name, rest = item.split("=", 1)
        path, menu = rest.rsplit(":", 1)
        path = Path(path) if Path(path).is_absolute() else ROOT / "results" / path
        out[name.strip()] = (path, [a.strip() for a in menu.split(",") if a.strip()])
    return out


def load():
    if not DATA:
        only = settings()
        if any(src == "digits" for src, _ in only.values()):
            DATA["digits"] = pickle.load(open(ROOT / "results" / "meta_worlds.pkl", "rb"))
        if "cifar" in [src for src, _ in only.values()]:
            DATA["cifar"] = pickle.load(open(ROOT / "results" / "cifar10c_worlds.pkl", "rb"))
        modern = ROOT / "results" / "cifar10c_modern_worlds.pkl"
        if "cifar_modern" in [src for src, _ in only.values()] and modern.exists():
            DATA["cifar_modern"] = pickle.load(open(modern, "rb"))
        for name, (path, _) in extra_worlds().items():
            DATA[name] = pickle.load(open(path, "rb"))
    return DATA


def settings():
    """All settings; SETTINGS="a,b" keeps only the named ones."""
    out = {"cifar": ("cifar", cf.MENU), "digits_tta": ("digits", me.MENUS["tta"]),
           "digits_replace": ("digits", me.MENUS["replace"])}
    if WITH_MODERN:
        out["cifar_modern"] = ("cifar_modern", MODERN_MENU)
    for name, (_, menu) in extra_worlds().items():
        out[name] = (name, menu)
    keep = [x.strip() for x in os.environ.get("SETTINGS", "").split(",") if x.strip()]
    return {k: v for k, v in out.items() if k in keep} if keep else out


def summarise(o):
    return dict(harm=float(np.mean([d and g <= 0 for d, g in o])),
                deploy=float(np.mean([d for d, _ in o])),
                gain=100 * float(np.mean([g for _, g in o])))


def learned_rule(model, pr, pc, pt, menu):
    def pick(c):
        q = dict(zip(menu, model.predict(np.array([c["feats"][a] for a in menu]))))
        a = max(q, key=q.get)
        return a, q[a]
    sc = [v if c["act"][a]["gain"] <= 0 else -math.inf for c in pc for a, v in [pick(c)]]
    tau = me.conformal_tau(np.array(sc), ALPHA)
    return summarise([(v > tau, c["act"][a]["gain"] if v > tau else 0.0) for c in pt for a, v in [pick(c)]])


def cv_choice(X, y, groups):
    k = min(5, len(np.unique(groups)))
    err = {}
    for name, make in VARIANTS.items():
        e = []
        for tr, va in GroupKFold(k).split(X, y, groups):
            e.append(np.mean((make().fit(X[tr], y[tr]).predict(X[va]) - y[va]) ** 2))
        err[name] = float(np.mean(e))
    return min(err, key=err.get)


def run_split(R, C, test, menu):
    refs = {a: me.ref_counts(R, menu, a, "consensus") for a in menu}
    pooled = im.pooled_of(refs)
    model = i2.fit_pattern_model(R, menu)
    nr = len(R)
    lams = {"CAG strata": 0.0, "CAG-model": 1.0}
    lams.update({f"CAG-blend K={k}": nr / (nr + k) for k in KS})
    pc = [bl.prep(w, menu, model, refs, pooled, lams) for w in C]
    pt = [bl.prep(w, menu, model, refs, pooled, lams) for w in test]
    out = {}
    for name in lams:
        g_hat = me.conformal_tau(np.array([bl.sup_score(bl.decisions(c, name)) for c in pc]), ALPHA)
        out[name] = summarise([bl.apply_rule(bl.decisions(c, name), g_hat) for c in pt])
    pr = [bl.prep(w, menu, model, refs, pooled, {"CAG strata": 0.0}) for w in R]
    X = np.array([c["feats"][a] for c in pr for a in menu])
    y = np.array([c["act"][a]["gain"] for c in pr for a in menu])
    groups = np.repeat(np.arange(len(pr)), len(menu))
    for name, make in VARIANTS.items():
        out[f"learned {name}"] = learned_rule(make().fit(X, y), pr, pc, pt, menu)
    choice = cv_choice(X, y, groups)
    out["learned_cv"] = dict(out[f"learned {choice}"])
    out["_cv_choice"] = choice
    best = max(VARIANTS, key=lambda v: out[f"learned {v}"]["gain"] - 1e3 * max(0, out[f"learned {v}"]["harm"] - ALPHA))
    out["learned_best"] = dict(out[f"learned {best}"])
    out["oracle"] = dict(harm=0.0, deploy=float("nan"),
                         gain=100 * float(np.mean([max(0.0, max(v["gain"] for v in c["act"].values())) for c in pt])))
    return out


def seen_job(args):
    setting, n, i = args
    src, menu = settings()[setting]
    worlds = load()[src]
    rng = np.random.default_rng([n, i, 17])
    p = rng.permutation(len(worlds))
    lab, test = [worlds[j] for j in p[:n]], [worlds[j] for j in p[n:]]
    return (setting, n, i), run_split(lab[:n // 2], lab[n // 2:], test, menu)


def heldout_groups(setting):
    src, menu = settings()[setting]
    worlds = load()[src]
    if src != "digits":
        names = sorted({str(w["fams"][0]) for w in worlds})
        names = [c for c in cf.CORR if c in names] if set(names) <= set(cf.CORR) else names
        return [(c, lambda w, c=c: w["fams"][0] == c) for c in names]
    from meta_build import FAMILIES
    return [(f, lambda w, f=f: f in w["fams"]) for f in FAMILIES]


def heldout_job(args):
    setting, gi, i = args
    src, menu = settings()[setting]
    worlds = load()[src]
    gname, is_test = heldout_groups(setting)[gi]
    others = [w for w in worlds if not is_test(w)]
    tst = [w for w in worlds if is_test(w)]
    rng = np.random.default_rng([gi, i, 29])
    p = rng.permutation(len(others))
    R = [others[j] for j in p[:len(others) // 2]]
    C = [others[j] for j in p[len(others) // 2:]]
    return (setting, gname, i), run_split(R, C, tst, menu)


def methods_of(r):
    return [k for k in r if not k.startswith("_")]


def aggregate(runs, ref="CAG-blend K=16", groups=None):
    ms = methods_of(runs[0])
    out = {}
    for m in ms:
        g = np.array([r[m]["gain"] for r in runs])
        h = np.array([r[m]["harm"] for r in runs])
        d = np.array([r[m]["deploy"] for r in runs])
        dg = g - np.array([r[ref]["gain"] for r in runs])
        dh = h - np.array([r[ref]["harm"] for r in runs])
        out[m] = dict(harm=float(h.mean()), deploy=float(np.nanmean(d)), gain=float(g.mean()),
                      se_gain=float(g.std(ddof=1) / math.sqrt(len(g))),
                      se_harm=float(h.std(ddof=1) / math.sqrt(len(h))),
                      diff_gain_vs_blend=float(dg.mean()), se_diff_gain=float(dg.std(ddof=1) / math.sqrt(len(dg))),
                      diff_harm_vs_blend=float(dh.mean()), se_diff_harm=float(dh.std(ddof=1) / math.sqrt(len(dh))))
        if groups is not None:
            per = {}
            for gname, r in zip(groups, runs):
                per.setdefault(gname, []).append(r[m]["harm"])
            ph = {k: float(np.mean(v)) for k, v in per.items()}
            out[m]["worst_group_harm"] = max(ph.values())
            out[m]["groups_over_alpha"] = int(sum(v > ALPHA for v in ph.values()))
            out[m]["n_groups"] = len(ph)
    cv = [r["_cv_choice"] for r in runs]
    out["_cv_choice_counts"] = {v: cv.count(v) for v in sorted(set(cv))}
    return out


def show(key, agg):
    keys = ["CAG strata", "CAG-model", "CAG-blend K=16", "CAG-blend K=64", "learned rf", "learned_cv",
            "learned_best", "oracle"]
    print(key, json.dumps({k: (round(100 * agg[k]["harm"], 1), round(agg[k]["gain"], 2)) for k in keys}), flush=True)


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    jobs = [("seen", (s, n, i)) for s in settings() for n in [20, 64, 160] for i in range(reps)]
    jobs += [("heldout", (s, gi, i)) for s in settings() for gi in range(len(heldout_groups(s))) for i in range(4)]
    with Pool(int(os.environ.get("WORKERS", os.cpu_count()))) as pool:
        res = pool.map(lambda_job, jobs, chunksize=1)
    report = {}
    for s in settings():
        for n in [20, 64, 160]:
            runs = [r for (kind, key), r in res if kind == "seen" and key[0] == s and key[1] == n]
            report[f"{s}|seen|N={n}"] = aggregate(runs)
            show(f"{s}|seen|N={n}", report[f"{s}|seen|N={n}"])
        items = [(key, r) for (kind, key), r in res if kind == "heldout" and key[0] == s]
        report[f"{s}|heldout"] = aggregate([r for _, r in items], groups=[k[1] for k, _ in items])
        show(f"{s}|heldout", report[f"{s}|heldout"])
    report["_reps"] = reps
    json.dump(report, open(ROOT / "results" / "head_to_head.json", "w"), indent=1)


def lambda_job(job):
    kind, args = job
    key, r = (seen_job if kind == "seen" else heldout_job)(args)
    return (kind, key), r


if __name__ == "__main__":
    main()

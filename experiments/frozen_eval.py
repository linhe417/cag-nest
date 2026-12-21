"""Frozen evaluation of the CAG variants developed on CIFAR-10-C (4 updates) and
Digits, for use on new caches (more updates, more classes). alpha = 0.1.

Rules (all fixed before any run on a new cache):
    CAG strata            consensus strata, pooled reference law
    CAG strata kNN10      consensus strata, law from the 10 nearest reference domains
                          (standardised label-free domain features), shrunk to the
                          pooled law with kappa = 20
    CAG prop3             strata: fraction of other updates agreeing (3 bins)
                          x 1{conf_a > 0.9}; pooled law
    CAG prop3 kNN10       the same strata with the kNN law
    CAG-model, CAG-blend  as in blend.py (K = 16)
    learned rf, learned_cv    as in head_to_head.py
    X | abstain           support check (beta = 0.1): keep f0 on test domains farther
                          from the calibration domains than the 0.9 quantile of
                          leave-one-out nearest-neighbour distances
    X | mondrian batch    Gamma calibrated separately for batch size >= 64 and < 64
Gamma is calibrated with the grid-sup rule of blend.py for every CAG variant.

Protocols
    seen       N in {20, 64, 160}, half reference / half calibration, rest test
    heldout    one corruption (w["fams"][0]) is the test set; the others are split
               at random into reference and calibration halves
    shift      calibration from part A (+ 0 or 15 % of part B), test on the rest of B:
               prior uniform -> skewed, batch 16 -> 128, batch 128 -> 16,
               severity: two lowest levels -> the others

Usage:
    python frozen_eval.py CACHE.pkl OUT.json --menu bn,tent,tent_hi,pl,eata,sar,deyo
        [--reps 20] [--heldout-splits 4] [--shift-splits 5] [--workers N]
The cache is a list of worlds with keys fams, sev, regime, b, y, p0, c0, pa, ca
(the format of cifar10c_worlds.pkl).
"""
import argparse
import json
import math
import os
import pickle
import sys
import zlib
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blend as bl  # noqa: E402
import gridsup as im  # noqa: E402
import context_model as i2  # noqa: E402
import meta_eval as me  # noqa: E402
import head_to_head as hh  # noqa: E402
import strata_calib as sc  # noqa: E402
import local_reference as lr  # noqa: E402
import support_check as sp  # noqa: E402
from cag import patterns  # noqa: E402

ALPHA = 0.1
GRID = bl.GRID
KAPPA = 20.0
K_NN = 10
BETA = 0.1
W = {}
MENU = []
LOW_SEV = set()


def worlds():
    return W["w"]


class LocalLaw:
    """Per-domain flip-set counts by stratum, for pooled and kNN laws."""

    def __init__(self, R, menu, kind):
        self.kind, self.menu = kind, menu
        self.ns = 2 * len(menu)
        self.C = {a: np.zeros((len(R), self.ns, 3)) for a in menu}
        for i, v in enumerate(R):
            for a in menu:
                d = v["p0"] != v["pa"][a]
                h = patterns(v["y"], v["p0"], v["pa"][a])[d] + 1
                s = sc.strata(v, menu, a, kind)[d]
                np.add.at(self.C[a][i], (s, h), 1)
        Z = np.array([lr.feats(v, menu) for v in R])
        self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-9
        self.Z = (Z - self.mu) / self.sd

    def laws(self, w):
        z = (lr.feats(w, self.menu) - self.mu) / self.sd
        near = np.argsort(((self.Z - z) ** 2).sum(1))[:K_NN]
        out = {}
        for a in self.menu:
            pooled = self.C[a].sum(0)
            pp = (pooled + 0.5) / (pooled.sum(1, keepdims=True) + 1.5)
            loc = self.C[a][near].sum(0)
            out[a] = {"pooled": pp, "knn": (loc + KAPPA * pp) / (loc.sum(1, keepdims=True) + KAPPA)}
        return out


SCORES = {  # name: (strata kind, law, lambda rule)
    "CAG strata": ("consensus", "pooled", "none"),
    "CAG strata kNN10": ("consensus", "knn", "none"),
    "CAG prop3": ("prop3_confa", "pooled", "none"),
    "CAG prop3 kNN10": ("prop3_confa", "knn", "none"),
    "CAG-model": ("consensus", "pooled", "model"),
    "CAG-blend K=16": ("consensus", "pooled", "blend"),
}


def prep(w, menu, model, laws_by_kind, nr):
    m = w["y"].size
    lam = nr / (nr + 16)
    L = {k: obj.laws(w) for k, obj in laws_by_kind.items()}
    out = {"m": m, "act": {}, "b": w["b"], "group": sc.true_group(w),
           "feats": {a: me.evidence_features(w, menu, a) for a in menu}}
    for a in menu:
        d = w["p0"] != w["pa"][a]
        h = patterns(w["y"], w["p0"], w["pa"][a])[d]
        D = {}
        if len(h):
            X, _ = i2.point_features(w, menu, a)
            Pm = model.predict_proba(X)
            Pm = Pm[:, [list(model.classes_).index(k) for k in (-1, 0, 1)]]
            S = {k: sc.strata(w, menu, a, k)[d] for k in laws_by_kind}
        for name, (kind, law, mix) in SCORES.items():
            if not len(h):
                D[name] = np.zeros((0, len(GRID)))
                continue
            Ps = L[kind][a][law][S[kind]]
            P = {"none": Ps, "model": Pm, "blend": lam * Pm + (1 - lam) * Ps}[mix]
            D[name] = np.stack([i2.dlo_vec(P, g) for g in GRID], 1)
        out["act"][a] = dict(D=D, gain=float(h.sum() / m))
    return out


def learned(pr, pc, pt, menu, reg):
    def pick(c):
        q = dict(zip(menu, reg.predict(np.array([c["feats"][a] for a in menu]))))
        a = max(q, key=q.get)
        return a, q[a]
    s = [v if c["act"][a]["gain"] <= 0 else -math.inf for c in pc for a, v in [pick(c)]]
    tau = me.conformal_tau(np.array(s), ALPHA)
    return [(v > tau, c["act"][a]["gain"] if v > tau else 0.0) for c in pt for a, v in [pick(c)]]


def run_split(R, C, T, menu):
    model = i2.fit_pattern_model(R, menu)
    laws = {k: LocalLaw(R, menu, k) for k in ["consensus", "prop3_confa"]}
    pc = [prep(w, menu, model, laws, len(R)) for w in C]
    pt = [prep(w, menu, model, laws, len(R)) for w in T]
    out = {"_groups": [c["group"] for c in pt]}
    for name in SCORES:
        scores = np.array([bl.sup_score(bl.decisions(c, name)) for c in pc])
        g_hat = me.conformal_tau(scores, ALPHA)
        out[name] = [bl.apply_rule(bl.decisions(c, name), g_hat) for c in pt]
        if name in ["CAG strata kNN10", "CAG-blend K=16"]:
            kc = np.array([c["b"] >= 64 for c in pc])
            taus = {k: (me.conformal_tau(scores[kc == k], ALPHA) if (kc == k).any() else math.inf)
                    for k in [False, True]}
            out[f"{name} | mondrian batch"] = [bl.apply_rule(bl.decisions(c, name), taus[c["b"] >= 64])
                                               for c in pt]
    pr = [prep(w, menu, model, laws, len(R)) for w in R]
    X = np.array([c["feats"][a] for c in pr for a in menu])
    y = np.array([c["act"][a]["gain"] for c in pr for a in menu])
    groups = np.repeat(np.arange(len(pr)), len(menu))
    out["learned rf"] = learned(pr, pc, pt, menu, hh.VARIANTS["rf"]().fit(X, y))
    choice = hh.cv_choice(X, y, groups)
    out["learned_cv"] = learned(pr, pc, pt, menu, hh.VARIANTS[choice]().fit(X, y))
    out["_cv_choice"] = choice
    flags = sp.ood_flags(C, T, menu, BETA)
    out["_flag_rate"] = float(flags.mean())
    for name in ["CAG strata kNN10", "CAG-blend K=16", "learned_cv"]:
        out[f"{name} | abstain"] = [(False, 0.0) if f else o for f, o in zip(flags, out[name])]
    best = [max(v["gain"] for v in c["act"].values()) for c in pt]
    out["oracle"] = [(g > 0, max(0.0, g)) for g in best]
    return out


SHIFTS = {
    "prior uniform->skewed": (lambda w: w["regime"] == "uniform", lambda w: w["regime"] == "skewed"),
    "batch 16->128": (lambda w: w["b"] < 64, lambda w: w["b"] >= 64),
    "batch 128->16": (lambda w: w["b"] >= 64, lambda w: w["b"] < 64),
    "severity low->high": (lambda w: w["sev"] in LOW_SEV, lambda w: w["sev"] not in LOW_SEV),
}


def job(j):
    kind, args = j
    Wl = worlds()
    if kind == "seen":
        n, i = args
        p = np.random.default_rng([n, i, 17]).permutation(len(Wl))
        lab, T = [Wl[k] for k in p[:n]], [Wl[k] for k in p[n:]]
        return j, run_split(lab[:n // 2], lab[n // 2:], T, MENU)
    if kind == "heldout":
        corr, i = args
        others = [w for w in Wl if w["fams"][0] != corr]
        T = [w for w in Wl if w["fams"][0] == corr]
        p = np.random.default_rng([zlib.crc32(corr.encode()), i, 29]).permutation(len(others))
        r = run_split([others[k] for k in p[:len(others) // 2]], [others[k] for k in p[len(others) // 2:]], T, MENU)
        r["_hgroup"] = corr
        return j, r
    name, frac, i = args
    is_src, is_tgt = SHIFTS[name]
    rng = np.random.default_rng([zlib.crc32(name.encode()), int(frac * 100), i])
    R, C, T = sc.split_source(Wl, is_src, is_tgt, frac, rng)
    return j, run_split(R, C, T, MENU)


def init(cache, menu):
    W["w"] = pickle.load(open(cache, "rb"))
    MENU[:] = menu
    LOW_SEV.clear()
    LOW_SEV.update(sorted({w["sev"] for w in W["w"]})[:2])


def summarise(runs, key):
    r = sc.summarise(runs, key)
    if "_hgroup" in runs[0]:
        hg = defaultdict(list)
        for x in runs:
            hg[x["_hgroup"]].append(np.mean([d and v <= 0 for d, v in x[key]]))
        r["heldout_groups_over_alpha"] = int(sum(np.mean(v) > ALPHA for v in hg.values()))
        r["heldout_n_groups"] = len(hg)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("out")
    ap.add_argument("--menu", required=True)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--heldout-splits", type=int, default=4)
    ap.add_argument("--shift-splits", type=int, default=5)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--only", default="seen,heldout,shift")
    a = ap.parse_args()
    menu = a.menu.split(",")
    init(a.cache, menu)
    Wl = worlds()
    need = {"fams", "sev", "regime", "b", "y", "p0", "c0", "pa", "ca"}
    missing = need - set(Wl[0])
    assert not missing, f"cache lacks keys {missing}"
    assert all(m in Wl[0]["pa"] for m in menu), "menu entries missing from the cache"
    only = a.only.split(",")
    jobs = []
    if "seen" in only:
        jobs += [("seen", (n, i)) for n in [20, 64, 160] for i in range(a.reps)]
    if "heldout" in only:
        jobs += [("heldout", (c, i)) for c in sorted({w["fams"][0] for w in Wl}) for i in range(a.heldout_splits)]
    if "shift" in only:
        jobs += [("shift", (s, f, i)) for s in SHIFTS for f in [0.0, 0.15] for i in range(a.shift_splits)]
    with Pool(a.workers, initializer=init, initargs=(a.cache, menu)) as pool:
        res = pool.map(job, jobs, chunksize=1)
    buckets = defaultdict(list)
    for (kind, args), r in res:
        key = {"seen": lambda: f"seen|N={args[0]}", "heldout": lambda: "heldout",
               "shift": lambda: f"shift|{args[0]}|support={args[1]}"}[kind]()
        buckets[key].append(r)
    report = {"_cache": str(a.cache), "_menu": menu, "_reps": a.reps, "_alpha": ALPHA}
    for bk, runs in buckets.items():
        keys = [k for k in runs[0] if not k.startswith("_")]
        report[bk] = {k: summarise(runs, k) for k in keys}
        report[bk]["_flag_rate"] = float(np.mean([r["_flag_rate"] for r in runs]))
        cv = [r["_cv_choice"] for r in runs]
        report[bk]["_cv_choice_counts"] = {v: cv.count(v) for v in sorted(set(cv))}
        print(bk, json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2))
                              for k, v in report[bk].items() if not k.startswith("_")}), flush=True)
    json.dump(report, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

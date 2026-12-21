"""Self-tuned nested rule with localised (similarity-weighted) calibration, on the cached splits.

Two changes to the nested rule (rules_v3.nested, v3 pair point model):

1. Self-tuning on the reference domains. The rule is chosen from a family:
   CAG-blend (whole updates, v1 point model) and the nested rule at every
   gate threshold t in TS and discount kappa in KAPPAS (kappa = 1 gives the
   gated candidates no credit). Each member is scored on the out-of-fold
   reference domains: they are split into two halves, the member is
   calibrated on one half and its gain measured on the other, both ways.
   The member with the largest mean gain is used (ties keep the default
   t = -0.1, kappa = 0.5). The choice uses the reference domains only, so the
   calibration step below keeps its guarantee.

2. Localised calibration (two forms). For each test domain the grid-sup scores of the
   calibration domains are weighted by a Gaussian kernel on standardised
   label-free domain features (local_reference.feats; standardised with the
   reference domains), bandwidth = H x the median nearest-neighbour distance
   among reference domains, and the test domain gets weight 1 at score +inf
   (weighted conformal quantile). When the calibration domains near the test
   domain carry too little weight the threshold is +inf and f0 is kept, so
   the support check is built in. H = inf is the usual marginal calibration.
   The gated form keeps the global threshold and only abstains on test
   domains whose kernel mass among calibration domains is below m
   (bandwidths MASS_HS x the same median distance, m in MASSES). The gate is
   a function of label-free features and only removes deployments, so the
   marginal guarantee of the global threshold is kept.

Reports per bucket (alpha = 0.1): harm, gain and paired difference to
CAG-blend with p-value, abstention rate, the largest harm rate over the true
test groups (label prior x batch size, pooled over splits), and how often
each family member was chosen.
Usage: python rules_local.py [key-substring]
"""
import json
import math
import os
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
import blend as bl  # noqa: E402
import local_reference as lr  # noqa: E402
import meta_eval as me  # noqa: E402
import pair_point as pp  # noqa: E402
import point_postgate as ppg  # noqa: E402
import prep_aux as pa  # noqa: E402
import prep_cache as pc  # noqa: E402
import rules_mask as rm  # noqa: E402
import rules_v3 as r3  # noqa: E402

ALPHA = 0.1
TS = [-0.2, -0.1, 0.0]
KAPPAS = [0.0, 0.25, 0.5, 0.75, 1.0]
DEFAULT = "nested t=-0.1 k=0.5"
HS = [3.0, 4.0, 6.0, 8.0]
MASS_HS = [2.0, 3.0, 4.0]
MASSES = [1.0, 3.0, (1 - ALPHA) / ALPHA]


def family(menu):
    fam = {"CAG-blend": lambda z: ppg.decisions(z[0], menu, rm.V1, None)}
    for t in TS:
        for k in KAPPAS:
            fam[f"nested t={t:g} k={k:g}"] = (lambda t, k: lambda z: nested(z, t, k))(t, k)
    return fam


def nested(z, t, kappa):
    c, x, v3, menu = z
    cand = r3.candidates(v3, x, c["m"], menu, t=t, kappa=kappa)
    key = max(cand, key=lambda q: cand[q][0][r3.I1])
    s, g = cand[key]
    return [(True, g) if s[gi] > 0 else (False, 0.0) for gi in range(r3.G)]


def calibrate_apply(cal_dec, test_dec):
    tau = me.conformal_tau(np.array([bl.sup_score(d) for d in cal_dec]), ALPHA)
    return [bl.apply_rule(d, tau) for d in test_dec]


def cross_gain(dec):
    """Gain of a member on the reference domains: calibrate on one half, test on the other, both ways."""
    a, b = dec[0::2], dec[1::2]
    res = calibrate_apply(a, b) + calibrate_apply(b, a)
    return float(np.mean([g for _, g in res]))


def weighted_tau(scores, w):
    """Weighted conformal quantile: calibration scores with weights w, the test point with weight 1 at +inf."""
    order = np.argsort(scores)
    s, p = scores[order], w[order] / (w.sum() + 1.0)
    cum = np.cumsum(p)
    idx = np.nonzero(cum >= 1 - ALPHA - 1e-12)[0]
    return float(s[idx[0]]) if idx.size else math.inf


def local_apply(cal_dec, test_dec, Zc, Zt, h):
    scores = np.array([bl.sup_score(d) for d in cal_dec])
    out = []
    for d, zt in zip(test_dec, Zt):
        w = np.exp(-((Zc - zt) ** 2).sum(1) / (2 * h * h))
        out.append(bl.apply_rule(d, weighted_tau(scores, w)))
    return out


def density(Zc, Zq, h):
    """Kernel mass of the calibration domains around each query point."""
    return np.exp(-((Zq[:, None] - Zc[None]) ** 2).sum(-1) / (2 * h * h)).sum(1)


def mass_apply(cal_dec, test_dec, Zc, Zt, h, m):
    """Global threshold, but abstain when the kernel mass of calibration domains around the test domain is below m."""
    tau = me.conformal_tau(np.array([bl.sup_score(d) for d in cal_dec]), ALPHA)
    dt = density(Zc, Zt, h)
    return [bl.apply_rule(d, tau) if x >= m else (False, 0.0) for d, x in zip(test_dec, dt)]


def evaluate(key):
    kind, setting, a, i = key.split("__")
    R, C, T, menu, _ = pc.split_of(kind, (setting, int(a), int(i)))
    S, A, V = pc.load(key), pa.load(key), pp.load(key)
    assert len(C) == len(S["pc"]) and len(T) == len(S["pt"]) and len(S["oof"]) == len(R)
    z = {part: [(c, x, v, menu) for c, x, v in zip(S[part], A[part], V[part])] for part in ["oof", "pc", "pt"]}
    fam = family(menu)
    dec = {name: {part: [f(q) for q in z[part]] for part in z} for name, f in fam.items()}
    score = {name: cross_gain(d["oof"]) for name, d in dec.items()}
    best = max(score.values())
    chosen = DEFAULT if score[DEFAULT] >= best - 1e-12 else max(score, key=score.get)

    Zr = np.array([lr.feats(w, menu) for w in R])
    mu, sd = Zr.mean(0), Zr.std(0) + 1e-9
    Zr = (Zr - mu) / sd
    Zc = (np.array([lr.feats(w, menu) for w in C]) - mu) / sd
    Zt = (np.array([lr.feats(w, menu) for w in T]) - mu) / sd
    dr = np.sqrt(((Zr[:, None] - Zr[None]) ** 2).sum(-1))
    np.fill_diagonal(dr, np.inf)
    med = float(np.median(dr.min(1)))

    out = {"_groups": S["groups"], "_chosen": chosen}
    for label, name in [("CAG-blend", "CAG-blend"), ("nested", DEFAULT), ("self-tuned", chosen)]:
        out[label] = calibrate_apply(dec[name]["pc"], dec[name]["pt"])
        if label != "CAG-blend":
            for h in HS:
                out[f"{label} | local H={h:g}"] = local_apply(dec[name]["pc"], dec[name]["pt"], Zc, Zt, h * med)
            for h in MASS_HS:
                for m in MASSES:
                    out[f"{label} | mass H={h:g} m={m:g}"] = mass_apply(
                        dec[name]["pc"], dec[name]["pt"], Zc, Zt, h * med, m)
    out["CAG-blend | local H=4"] = local_apply(dec["CAG-blend"]["pc"], dec["CAG-blend"]["pt"], Zc, Zt, 4 * med)
    out["oracle single"] = [(max(c["act"][a]["gain"] for a in menu) > 0,
                             max(0.0, max(c["act"][a]["gain"] for a in menu))) for c in S["pt"]]
    return key, out


def main():
    sub = sys.argv[1] if len(sys.argv) > 1 else ""
    keys = [k for k in pc.keys() if sub in k and (pc.CACHE / f"{k}.v3").exists()
            and (pc.CACHE / f"{k}.aux").exists()]
    with Pool(int(os.environ.get("WORKERS", 4))) as pool:
        outs = pool.map(evaluate, keys, chunksize=1)
    buckets = defaultdict(list)
    for k, o in outs:
        buckets[pc.bucket(k)].append(o)
    report = {}
    for bk, runs in sorted(buckets.items()):
        names = [n for n in runs[0] if not n.startswith("_")]
        ref = np.array([100 * np.mean([g for _, g in r["CAG-blend"]]) for r in runs])
        chosen = Counter(r["_chosen"] for r in runs)
        report[bk] = {"_n": len(runs), "_chosen": dict(chosen)}
        print(f"\n{bk} (n={len(runs)})  chosen: {dict(chosen)}")
        for nm in names:
            h = float(np.mean([np.mean([d and g <= 0 for d, g in r[nm]]) for r in runs]))
            g = np.array([100 * np.mean([g for _, g in r[nm]]) for r in runs])
            dep = float(np.mean([np.mean([d for d, _ in r[nm]]) for r in runs]))
            grp = defaultdict(list)
            for r in runs:
                for gname, (d, v) in zip(r["_groups"], r[nm]):
                    grp[gname].append(d and v <= 0)
            worst = max(float(np.mean(v)) for v in grp.values())
            dd = g - ref
            se = float(dd.std(ddof=1) / math.sqrt(len(dd))) if len(dd) > 1 else 0.0
            report[bk][nm] = {"harm": h, "gain": float(g.mean()), "deploy": dep, "worst_group_harm": worst,
                              "diff": [float(dd.mean()), se], "p": r3.paired_p(dd)}
            print(f"  {nm:30s} {100 * h:5.1f} / {g.mean():5.2f}  ({dd.mean():+.2f} +- {se:.2f})"
                  f"  deploy {100 * dep:5.1f}  worst group {100 * worst:5.1f}")
    json.dump(report, open(ROOT / "results" / f"rules_local{'_' + sub if sub else ''}.json", "w"), indent=1)


if __name__ == "__main__":
    main()

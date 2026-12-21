"""Nested rule with the transition-rate point model (pair_point.py) against the v2 deep model.

Reads the cached splits (prep_cache.py), the flip labels (prep_aux.py) and
the v3 bounds (pair_point.py). Reports CAG-blend on whole updates and the
nested rule ("choose once at Gamma = 1, then certify"; gated candidates at
t = -0.1 with half of their excess bound credited) for both point models,
and the correlation between the Gamma = 1 score and the flip label on T.
Usage: python rules_v3.py [setting-substring]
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
import pair_point as pp  # noqa: E402
import point_postgate as ppg  # noqa: E402
import prep_aux as pa  # noqa: E402
import prep_cache as pc  # noqa: E402
import rules_fast as rf  # noqa: E402
import rules_mask as rm  # noqa: E402

I1 = rf.I1
G = len(bl.GRID)


def paired_p(d):
    """Two-sided p-value of a one-sample t test of the paired differences d."""
    d = np.asarray(d, float)
    if len(d) < 2 or d.std(ddof=1) == 0:
        return float("nan")
    from scipy.stats import ttest_1samp
    return float(ttest_1samp(d, 0.0).pvalue)


def candidates(Dsrc, x, m, menu, t=-0.1, kappa=0.5):
    out = {}
    for a in menu:
        D, h = Dsrc[a], x[a]["h"]
        full = D.sum(0) / m if len(D) else np.zeros(G)
        out[a] = (full, float(h.sum() / m) if len(h) else 0.0)
        if len(D):
            keep = D[:, I1] > t
            xb = D[keep].sum(0) / m
            out[(a, "gate")] = (full + (1 - kappa) * (xb - full), float(h[keep].sum() / m))
    return out


def single(get):
    def dec(z):
        c, x, v3, menu = z
        Dsrc, m = get(c, v3, menu), c["m"]
        res = []
        for gi in range(G):
            s = {a: float(Dsrc[a][:, gi].sum() / m) for a in menu}
            a = max(s, key=s.get)
            res.append((True, float(x[a]["h"].sum() / m)) if s[a] > 0 else (False, 0.0))
        return res
    return dec


def nested(get):
    def dec(z):
        c, x, v3, menu = z
        cand = candidates(get(c, v3, menu), x, c["m"], menu)
        k = max(cand, key=lambda k: cand[k][0][I1])
        s, g = cand[k]
        return [(True, g) if s[gi] > 0 else (False, 0.0) for gi in range(G)]
    return dec


def get_v2(c, v3, menu):
    return {a: c["act"][a]["D"][rm.V2] for a in menu}


def get_v3(c, v3, menu):
    return v3


def evaluate(key):
    S, A, V = pc.load(key), pa.load(key), pp.load(key)
    menu = S["menu"]
    pcz = [(c, x, v, menu) for c, x, v in zip(S["pc"], A["pc"], V["pc"])]
    ptz = [(c, x, v, menu) for c, x, v in zip(S["pt"], A["pt"], V["pt"])]
    out = {"single v1": rf.calibrated(lambda c: ppg.decisions(c, menu, rm.V1, None), S["pc"], S["pt"])}
    for name, get in [("v2 deep", get_v2), ("v3 pair", get_v3)]:
        out[f"single {name}"] = rf.calibrated(single(get), pcz, ptz)
        out[f"nested {name}"] = rf.calibrated(nested(get), pcz, ptz)
    corr = {}
    for name, get in [("v2 deep", get_v2), ("v3 pair", get_v3)]:
        dd, hh = [], []
        for c, x, v, _ in ptz:
            Dsrc = get(c, v, menu)
            for a in menu:
                if len(Dsrc[a]):
                    dd.append(Dsrc[a][:, I1])
                    hh.append(x[a]["h"])
        dd, hh = np.concatenate(dd), np.concatenate(hh)
        corr[name] = float(np.corrcoef(dd, hh)[0, 1])
    out["_corr"] = corr
    return key, out


def main():
    sub = sys.argv[1] if len(sys.argv) > 1 else ""
    keys = [k for k in pc.keys() if sub in k and (pc.CACHE / f"{k}.v3").exists()]
    with Pool(int(os.environ.get("WORKERS", 4))) as pool:
        outs = pool.map(evaluate, keys, chunksize=1)
    buckets = defaultdict(list)
    for k, o in outs:
        buckets[pc.bucket(k)].append(o)
    report = {}
    for bk, runs in sorted(buckets.items()):
        ref = np.array([100 * np.mean([g for _, g in r["single v1"]]) for r in runs])
        corr = {m: float(np.mean([r["_corr"][m] for r in runs])) for m in runs[0]["_corr"]}
        report[bk] = {"_n": len(runs), "_corr": corr}
        print(f"\n{bk} (n={len(runs)})  corr(d, h): " + ", ".join(f"{m} {v:.3f}" for m, v in corr.items()))
        for k in [k for k in runs[0] if not k.startswith("_")]:
            s = rf.summarise(runs, k)
            d = np.array([100 * np.mean([g for _, g in r[k]]) for r in runs]) - ref
            s["diff"] = [float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else 0.0]
            s["p"] = paired_p(d)
            report[bk][k] = s
            print(f"  {k:20s} {100 * s['harm']:5.1f} / {s['gain']:5.2f}  ({s['diff'][0]:+.2f} +- {s['diff'][1]:.2f}, p = {s['p']:.2g})")
    json.dump(report, open(ROOT / "results" / f"rules_v3{'_' + sub if sub else ''}.json", "w"), indent=1)


if __name__ == "__main__":
    main()

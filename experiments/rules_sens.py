"""Sensitivity of the nested rule to its three settings, on the cached splits.

The nested rule (rules_v3.nested with the v3 pair point model) has a gate
threshold t (flips with Gamma = 1 score d <= t are removed from the gated
candidate), a discount kappa (share of the gated candidate's excess bound
that is not credited) and the shrinkage strength M of the transition rates.
Defaults: t = -0.1, kappa = 0.5, M = 10. One setting is varied at a time:
t in TS, kappa in KAPPAS, and M in MS (bounds for M != 10 come from
PAIR_M=<m> python pair_point.py, files <key>.v3m<m>; missing values are
skipped). All rules are calibrated on C at alpha = 0.1.
Reports harm and gain per bucket and the paired difference to CAG-blend.
Usage: python rules_sens.py [key-substring]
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
import pair_point as pp  # noqa: E402
import point_postgate as ppg  # noqa: E402
import prep_aux as pa  # noqa: E402
import prep_cache as pc  # noqa: E402
import rules_fast as rf  # noqa: E402
import rules_mask as rm  # noqa: E402
import rules_v3 as r3  # noqa: E402

I1 = r3.I1
G = r3.G
TS = [-0.3, -0.2, -0.1, 0.0, 0.1]
KAPPAS = [0.0, 0.25, 0.5, 0.75, 1.0]
MS = [2, 5, 10, 20, 50]


def nested(t, kappa):
    def dec(z):
        c, x, v3, menu = z
        cand = r3.candidates(v3, x, c["m"], menu, t=t, kappa=kappa)
        k = max(cand, key=lambda k: cand[k][0][I1])
        s, g = cand[k]
        return [(True, g) if s[gi] > 0 else (False, 0.0) for gi in range(G)]
    return dec


def evaluate(key):
    S, A = pc.load(key), pa.load(key)
    menu = S["menu"]
    out = {"CAG-blend": rf.calibrated(lambda c: ppg.decisions(c, menu, rm.V1, None), S["pc"], S["pt"])}
    for m in MS:
        suffix = ".v3" if m == 10 else f".v3m{m:g}"
        if not (pc.CACHE / f"{key}{suffix}").exists():
            continue
        V = pp.load(key, suffix)
        pcz = [(c, x, v, menu) for c, x, v in zip(S["pc"], A["pc"], V["pc"])]
        ptz = [(c, x, v, menu) for c, x, v in zip(S["pt"], A["pt"], V["pt"])]
        if m == 10:
            for t in TS:
                out[f"t={t:g}"] = rf.calibrated(nested(t, 0.5), pcz, ptz)
            for kp in KAPPAS:
                out[f"kappa={kp:g}"] = rf.calibrated(nested(-0.1, kp), pcz, ptz)
        out[f"M={m:g}"] = rf.calibrated(nested(-0.1, 0.5), pcz, ptz)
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
        names = [n for n in runs[0] if all(n in r for r in runs)]
        ref = np.array([100 * np.mean([g for _, g in r["CAG-blend"]]) for r in runs])
        report[bk] = {"_n": len(runs)}
        print(f"\n{bk} (n={len(runs)})")
        for nm in names:
            h = float(np.mean([np.mean([d and g <= 0 for d, g in r[nm]]) for r in runs]))
            g = np.array([100 * np.mean([g for _, g in r[nm]]) for r in runs])
            d = g - ref
            se = float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else 0.0
            report[bk][nm] = {"harm": h, "gain": float(g.mean()), "diff": [float(d.mean()), se], "p": r3.paired_p(d)}
            print(f"  {nm:12s} {100 * h:5.1f} / {g.mean():5.2f}  ({d.mean():+.2f} +- {se:.2f})")
    json.dump(report, open(ROOT / "results" / f"rules_sens{'_' + sub if sub else ''}.json", "w"), indent=1)


if __name__ == "__main__":
    main()

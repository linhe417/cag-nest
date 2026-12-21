"""Decision rules with arbitrary point-wise masks, on the cached splits (prep_cache.py + prep_aux.py).

A masked candidate (a, M) deploys update a on the flip points in M and keeps
f0 elsewhere. Its bound at grid index g is the sum of the cached D rows in M,
its realised gain the sum of h over M. Masked candidates compete with the
whole updates with a discounted bound
    s = L(f_a) + (1 - kappa) * (L(f_a|M) - L(f_a)),
and every rule is calibrated by the domain-level grid-sup conformal step.
"Fixed" rules choose the candidate once at Gamma = 1 and certify only that
candidate, so the rule is nested in Gamma.
Usage: python rules_mask.py [setting-substring]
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
import point_postgate as ppg  # noqa: E402
import prep_aux as pa  # noqa: E402
import prep_cache as pc  # noqa: E402
import rules_fast as rf  # noqa: E402

I1 = rf.I1
V1, V2 = "CAG-blend v1", "CAG-blend v2 deep"


def masks(c, x, a, n_menu, kinds):
    D2 = c["act"][a]["D"][V2]
    d2 = D2[:, I1] if len(D2) else np.zeros(0)
    out = {}
    for k in kinds:
        if k == "d>-0.1&agree":
            out[k] = (d2 > -0.1) & (x[a]["agree"] >= 1)
        elif k.startswith("d>"):
            out[k] = d2 > float(k[2:])
        elif k.startswith("ens>"):
            d1 = c["act"][a]["D"][V1][:, I1] if len(D2) else np.zeros(0)
            out[k] = (d1 + d2) / 2 > float(k[4:])
        elif k == "agree-all":
            out[k] = x[a]["agree"] == n_menu - 1
    return out


def candidates(c, x, menu, kinds, kappa):
    """Per candidate: discounted bounds over the grid, Gamma = 1 estimate, realised gain."""
    m = c["m"]
    out = {}
    for a in menu:
        D2 = c["act"][a]["D"][V2]
        h = x[a]["h"]
        full = D2.sum(0) / m if len(D2) else np.zeros(len(bl.GRID))
        out[a] = (full, float(full[I1]), c["act"][a]["gain"])
        for k, M in masks(c, x, a, len(menu), kinds).items():
            xb = D2[M].sum(0) / m if len(D2) else np.zeros(len(bl.GRID))
            s = full + (1 - kappa[k] if isinstance(kappa, dict) else 1 - kappa) * (xb - full)
            out[(a, k)] = (s, float(xb[I1]), float(h[M].sum() / m) if len(h) else 0.0)
    return out


def rule(kinds, kappa, choose="bound", fixed=False):
    def dec(cx):
        c, x, menu = cx
        cand = candidates(c, x, menu, kinds, kappa)
        if fixed:
            k = max(cand, key=lambda k: cand[k][0][I1])
            s, _, g = cand[k]
            return [(True, g) if s[gi] > 0 else (False, 0.0) for gi in range(len(bl.GRID))]
        res = []
        for gi in range(len(bl.GRID)):
            ok = [k for k in cand if cand[k][0][gi] > 0]
            if not ok:
                res.append((False, 0.0))
                continue
            key = (lambda k: cand[k][0][gi]) if choose == "bound" else (lambda k: cand[k][1])
            res.append((True, cand[max(ok, key=key)][2]))
        return res
    return dec


RULES = {
    "loose t=-0.1 k=0.5": rule(["d>-0.1"], 0.5),
    "loose fixed": rule(["d>-0.1"], 0.5, fixed=True),
    "loose point-choice": rule(["d>-0.1"], 0.5, choose="est"),
    "loose + strict 0.3 k=0.5": rule(["d>-0.1", "d>0.3"], 0.5),
    "loose + strict 0.3 k=0": rule(["d>-0.1", "d>0.3"], {"d>-0.1": 0.5, "d>0.3": 0.0}),
    "loose + strict 0.3 fixed": rule(["d>-0.1", "d>0.3"], 0.5, fixed=True),
    "loose + agree-all": rule(["d>-0.1", "agree-all"], 0.5),
    "loose + d&agree": rule(["d>-0.1", "d>-0.1&agree"], 0.5),
    "ensemble loose": rule(["ens>-0.1"], 0.5),
    "ensemble loose + strict": rule(["ens>-0.1", "ens>0.3"], 0.5),
}


def evaluate(key):
    S, A = pc.load(key), pa.load(key)
    menu = S["menu"]
    pcx = [(c, x, menu) for c, x in zip(S["pc"], A["pc"])]
    ptx = [(c, x, menu) for c, x in zip(S["pt"], A["pt"])]
    out = {"single v1": rf.calibrated(lambda c: ppg.decisions(c, menu, V1, None), S["pc"], S["pt"])}
    for name, dec in RULES.items():
        out[name] = rf.calibrated(dec, pcx, ptx)
    return key, out


def main():
    sub = sys.argv[1] if len(sys.argv) > 1 else ""
    keys = [k for k in pc.keys() if sub in k and (pc.CACHE / f"{k}.aux").exists()]
    with Pool(int(os.environ.get("WORKERS", 4))) as pool:
        outs = pool.map(evaluate, keys, chunksize=1)
    buckets = defaultdict(list)
    for k, o in outs:
        buckets[pc.bucket(k)].append(o)
    report = {}
    for bk, runs in sorted(buckets.items()):
        ref = np.array([100 * np.mean([g for _, g in r["single v1"]]) for r in runs])
        report[bk] = {"_n": len(runs)}
        print(f"\n{bk} (n={len(runs)})")
        for k in runs[0]:
            s = rf.summarise(runs, k)
            d = np.array([100 * np.mean([g for _, g in r[k]]) for r in runs]) - ref
            s["diff"] = [float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else 0.0]
            s["deploy"] = float(np.mean([np.mean([dd for dd, _ in r[k]]) for r in runs]))
            report[bk][k] = s
            print(f"  {k:30s} {100 * s['harm']:5.1f} / {s['gain']:5.2f}  ({s['diff'][0]:+.2f} +- {s['diff'][1]:.2f})"
                  f"  deploy {s['deploy']:.2f}")
    name = f"rules_mask{'_' + sub if sub else ''}.json"
    json.dump(report, open(ROOT / "results" / name, "w"), indent=1)


if __name__ == "__main__":
    main()

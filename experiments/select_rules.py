"""Offline comparison of variant-selection rules on saved runs of point_select_rich.py.

Each run stores, for every variant, the realised gain on each out-of-fold
reference domain ("_oof", paired across variants) and its outcomes on the test
domains. Rules:
  mean     largest mean out-of-fold gain (the rule of point_select_rich.py);
  lcb z    start from the base variant (single v1 = CAG-blend) and switch to
           the variant with the largest mean only if the paired difference to
           the base has mean - z * standard error > 0;
  bonf d   switch to the variant with the largest mean among those whose
           paired difference to the base passes a one-sided test at level
           d / (number of other variants) (normal approximation), so that the
           probability of choosing a variant worse than the base in
           expectation is at most d asymptotically.
None of the rules uses the calibration domains, so each keeps the guarantee.
Usage: python select_rules.py [raw pickle name]
"""
import json
import math
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
import strata_calib as sc  # noqa: E402

BASE = "single v1"
ZS = [0.0, 0.5, 1.0, 1.64]


def lcb(oof, v, z):
    d = np.array(oof[v]) - np.array(oof[BASE])
    se = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else math.inf
    return d.mean() - z * se


def choose_bonf(oof, delta):
    others = [v for v in oof if v != BASE]
    z = float(NormalDist().inv_cdf(1 - delta / len(others)))
    ok = [v for v in others if lcb(oof, v, z) > 0]
    return max(ok, key=lambda v: float(np.mean(oof[v]))) if ok else BASE


def choose(oof, z):
    m = {v: float(np.mean(x)) for v, x in oof.items()}
    best = max(m, key=m.get)
    if z is None:
        return best
    if best == BASE:
        return BASE
    d = np.array(oof[best]) - np.array(oof[BASE])
    se = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else math.inf
    return best if d.mean() - z * se > 0 else BASE


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "point_select_rich_f5_raw.pkl"
    res = pickle.load(open(ROOT / "results" / name, "rb"))
    rules = {"mean": None} | {f"lcb z={z}": z for z in ZS} | {f"bonf d={d}": ("bonf", d) for d in [0.05, 0.2]}
    buckets = defaultdict(list)
    for (kind, args), r in res:
        r = dict(r)
        for nm, z in rules.items():
            c = choose_bonf(r["_oof"], z[1]) if isinstance(z, tuple) else choose(r["_oof"], z)
            r[nm] = r[c]
            r[f"_c {nm}"] = c
        buckets[f"{args[0]}|seen|N={args[1]}" if kind == "seen" else f"{args[0]}|heldout"].append(r)
    report = {}
    for bk, runs in buckets.items():
        keys = [BASE, "gate+comb v2 deep"] + list(rules)
        report[bk] = {k: sc.summarise(runs, k) for k in keys}
        ref = np.array([100 * np.mean([g for _, g in r[BASE]]) for r in runs])
        for k in keys:
            d = np.array([100 * np.mean([x for _, x in r[k]]) for r in runs]) - ref
            report[bk][k]["dgain_vs_base"] = [float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))]
        report[bk]["_switch_rate"] = {nm: float(np.mean([r[f"_c {nm}"] != BASE for r in runs])) for nm in rules}
        print(bk, " ".join(f"{k}: {100 * v['harm']:.1f}/{v['gain']:.2f} ({v['dgain_vs_base'][0]:+.2f})"
                           for k, v in report[bk].items() if not k.startswith("_")))
    json.dump(report, open(ROOT / "results" / name.replace("_raw.pkl", "_rules.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

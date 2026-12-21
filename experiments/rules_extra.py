"""Ablation, alpha sweep and subgroup analysis of the point-wise rules on the cached splits.

Rules (all calibrated by the domain-level grid-sup conformal step):
  CAG-blend             whole updates, v1 point model (single v1)
  nested whole          whole updates only, v2 deep, choose once at Gamma = 1 (nesting alone)
  loose gate            whole and gated updates, re-chosen at every Gamma (gating alone)
  nested + gate         whole and gated updates, chosen once ("loose fixed", both)
  oracle single         best whole update or f0, chosen with the labels (reference)
For alpha in ALPHAS, per bucket: harm, gain and difference to CAG-blend.
At alpha = 0.1: harm and gain by test-domain group (label prior x batch
size), and for held-out splits the number of held-out groups whose harm
rate exceeds alpha.
Usage: python rules_extra.py [setting-substring]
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
import meta_eval as me  # noqa: E402
import point_postgate as ppg  # noqa: E402
import prep_aux as pa  # noqa: E402
import prep_cache as pc  # noqa: E402
import rules_fast as rf  # noqa: E402
import rules_mask as rm  # noqa: E402

ALPHAS = [0.05, 0.1, 0.2]
I1 = rf.I1
G = len(bl.GRID)


def paired_p(d):
    """Two-sided p-value of a one-sample t test of the paired differences d."""
    d = np.asarray(d, float)
    if len(d) < 2 or d.std(ddof=1) == 0:
        return float("nan")
    from scipy.stats import ttest_1samp
    return float(ttest_1samp(d, 0.0).pvalue)


def calibrated(dec, cal, test, alpha):
    g = me.conformal_tau(np.array([bl.sup_score(dec(c)) for c in cal]), alpha)
    return [bl.apply_rule(dec(c), g) for c in test]


def nested_whole(cx):
    c, x, menu = cx
    s = {a: c["act"][a]["D"][rm.V2].sum(0) / c["m"] if len(c["act"][a]["D"][rm.V2]) else np.zeros(G)
         for a in menu}
    a = max(s, key=lambda a: s[a][I1])
    return [(True, c["act"][a]["gain"]) if s[a][gi] > 0 else (False, 0.0) for gi in range(G)]


def oracle(c, menu):
    g = max(c["act"][a]["gain"] for a in menu)
    return (g > 0, max(g, 0.0))


def evaluate(key):
    S, A = pc.load(key), pa.load(key)
    menu = S["menu"]
    pcx = [(c, x, menu) for c, x in zip(S["pc"], A["pc"])]
    ptx = [(c, x, menu) for c, x in zip(S["pt"], A["pt"])]
    rules = {
        "CAG-blend": (lambda cx: ppg.decisions(cx[0], cx[2], rm.V1, None)),
        "nested whole": nested_whole,
        "loose gate": rm.RULES["loose t=-0.1 k=0.5"],
        "nested + gate": rm.RULES["loose fixed"],
    }
    out = {"_groups": S["groups"], "oracle single": {a: [oracle(c, menu) for c in S["pt"]] for a in ALPHAS}}
    for name, dec in rules.items():
        out[name] = {a: calibrated(dec, pcx, ptx, a) for a in ALPHAS}
    return key, out


def harm_gain(res):
    return float(np.mean([d and g <= 0 for d, g in res])), 100 * float(np.mean([g for _, g in res]))


def main():
    sub = sys.argv[1] if len(sys.argv) > 1 else ""
    keys = [k for k in pc.keys() if sub in k and (pc.CACHE / f"{k}.aux").exists()]
    with Pool(int(os.environ.get("WORKERS", 4))) as pool:
        outs = pool.map(evaluate, keys, chunksize=1)
    buckets = defaultdict(list)
    for k, o in outs:
        buckets[pc.bucket(k)].append((k, o))
    names = ["CAG-blend", "nested whole", "loose gate", "nested + gate", "oracle single"]
    report = {}
    for bk, runs in sorted(buckets.items()):
        report[bk] = {"_n": len(runs)}
        print(f"\n{bk} (n={len(runs)})")
        for a in ALPHAS:
            ref = np.array([harm_gain(o["CAG-blend"][a])[1] for _, o in runs])
            line = []
            for nm in names:
                hg = [harm_gain(o[nm][a]) for _, o in runs]
                d = np.array([g for _, g in hg]) - ref
                report[bk][f"{nm} @ {a}"] = {"harm": float(np.mean([h for h, _ in hg])),
                                            "gain": float(np.mean([g for _, g in hg])),
                                            "diff": [float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))
                                                     if len(d) > 1 else 0.0],
                                            "p": paired_p(d)}
                s = report[bk][f"{nm} @ {a}"]
                line.append(f"{nm} {100 * s['harm']:4.1f}/{s['gain']:5.2f}")
            print(f"  alpha {a}: " + " | ".join(line))
        grp = defaultdict(lambda: defaultdict(list))
        for _, o in runs:
            for nm in names:
                for gname, r in zip(o["_groups"], o[nm][0.1]):
                    grp[gname][nm].append(r)
        report[bk]["_by_group"] = {}
        for gname in sorted(grp):
            row = {nm: harm_gain(grp[gname][nm]) for nm in names}
            report[bk]["_by_group"][gname] = {nm: {"harm": h, "gain": g, "n": len(grp[gname][nm])}
                                              for nm, (h, g) in row.items()}
            print(f"  group {gname:16s} " + " | ".join(f"{nm} {100 * h:4.1f}/{g:5.2f}" for nm, (h, g) in row.items()))
        if bk.endswith("heldout"):
            per = defaultdict(lambda: defaultdict(list))
            for k, o in runs:
                gi = k.split("__")[2]
                for nm in names:
                    per[nm][gi] += [d and g <= 0 for d, g in o[nm][0.1]]
            over = {nm: int(sum(np.mean(v) > 0.1 for v in per[nm].values())) for nm in names}
            report[bk]["_heldout_groups_over_alpha"] = over
            report[bk]["_heldout_n_groups"] = len(per[names[0]])
            print(f"  held-out groups with harm > alpha (of {len(per[names[0]])}): {over}")
    json.dump(report, open(ROOT / "results" / f"rules_extra{'_' + sub if sub else ''}.json", "w"), indent=1)


if __name__ == "__main__":
    main()

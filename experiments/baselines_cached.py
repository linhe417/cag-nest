"""Label-free baselines and the point-wise rules on exactly the same cached splits.

For every cached split (prep_cache.py) that has the v3 bounds (pair_point.py),
rebuilds R, C and T with prep_cache.split_of and runs the label-free
baselines of meta_eval.py and label_free_baselines.py (CAG conformal, ATC
and confidence with a conformal threshold, learned selector,
risk monitor, disagreement discrepancy, DISCERN zero-label, always the best
update on C; for worlds built with RICH=1 also AETTA, COT, MaNo and the
nuclear norm), all calibrated on C at alpha = 0.1, and the plug-in versions
of confidence, ATC and the learned selector (pick the update with the best
predicted change, no threshold; the usual way to choose a TTA setting). The point-wise rules
(CAG-blend, nested + gate with the v2 deep and v3 pair point models) come
from rules_v3.evaluate on the same split. Every thresholded baseline and
two of our rules (CAG-blend and nested + gate with the v3 point model) are
also calibrated by Learn then Test (ltt.py, delta = 0.1) on C. Reports harm, gain and the paired
difference to CAG-blend per bucket; with groups (held-out corruption or
family), also the number of groups whose harm exceeds alpha.
Usage: python baselines_cached.py [key-substring]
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
import label_free_baselines as lfb  # noqa: E402
import ltt  # noqa: E402
import pair_point as pp  # noqa: E402
import point_postgate as ppg  # noqa: E402
import prep_aux as pa  # noqa: E402
import prep_cache as pc  # noqa: E402
import rules_v3 as r3  # noqa: E402

ALPHA = lfb.ALPHA
BASE = ["CAG conformal", "atc conformal", "conf conformal", "learned selector conformal",
        "risk monitor (conformal)", "Dis2 finite critic (conformal)",
        "DISCERN zero-label (eps=0.01)", "always best-on-cal", "conf plug-in", "atc plug-in",
        "learned selector plug-in"]
# Present only for worlds built with RICH=1.
BASE += [f"{lfb.ESTIMATOR_LABEL[e]} ({v})" for e in lfb.ESTIMATORS for v in ["conformal", "plug-in"]]
# Learn then Test versions of the thresholded baselines.
BASE += [f"{n} (LTT)" for n in ["conf", "atc", "learned selector", "risk monitor", "Dis2 finite critic"]
         + [lfb.ESTIMATOR_LABEL[e] for e in lfb.ESTIMATORS]]
lfb.KEEP = list(dict.fromkeys(lfb.KEEP + BASE))
OURS = ["single v1", "nested v2 deep", "nested v3 pair"]
PAIRED_P = r3.paired_p
LABEL = {"single v1": "CAG-blend", "nested v2 deep": "nested + gate", "nested v3 pair": "nested + gate (v3)"}


def ours_ltt(key):
    """CAG-blend and nested + gate (v3) with Gamma chosen by Learn then Test on C."""
    S, A, V = pc.load(key), pa.load(key), pp.load(key)
    menu = S["menu"]
    pcz = [(c, x, v, menu) for c, x, v in zip(S["pc"], A["pc"], V["pc"])]
    ptz = [(c, x, v, menu) for c, x, v in zip(S["pt"], A["pt"], V["pt"])]
    rules = {"CAG-blend (LTT)": (lambda c: ppg.decisions(c, menu, r3.rm.V1, None), S["pc"], S["pt"]),
             "nested + gate (v3, LTT)": (r3.nested(r3.get_v3), pcz, ptz)}
    out = {}
    for name, (dec, cal, test) in rules.items():
        gi = ltt.grid_rule([dec(c) for c in cal], ALPHA)
        o = [ltt.apply_grid(dec(c), gi) for c in test]
        out[name] = (float(np.mean([d and g <= 0 for d, g in o])), 100 * float(np.mean([g for _, g in o])))
    return out


def split_args(key):
    kind, setting, a, b = key.split("__")
    return kind, (setting, int(a), int(b))


def evaluate(key):
    kind, args = split_args(key)
    R, C, T, menu, _ = pc.split_of(kind, args)
    cal, test = lfb.caches_for(C, R, menu), lfb.caches_for(T, R, menu)
    res = lfb.evaluate(cal, test)
    _, o = r3.evaluate(key)
    out = {k: (res[k]["harm"], res[k]["gain"]) for k in BASE if k in res}
    for k in OURS:
        out[LABEL[k]] = (float(np.mean([d and g <= 0 for d, g in o[k]])), 100 * float(np.mean([g for _, g in o[k]])))
    out.update(ours_ltt(key))
    out["oracle"] = (0.0, res["oracle"]["gain"])
    return key, out


def main():
    sub = sys.argv[1] if len(sys.argv) > 1 else ""
    keys = [k for k in pc.keys() if sub in k and (pc.CACHE / f"{k}.v3").exists()]
    with Pool(int(os.environ.get("WORKERS", 4))) as pool:
        outs = pool.map(evaluate, keys, chunksize=1)
    buckets = defaultdict(list)
    for k, o in outs:
        buckets[pc.bucket(k)].append((k, o))
    report = {}
    for bk, runs in sorted(buckets.items()):
        names = [n for n in runs[0][1] if not n.startswith("_")]
        ref = np.array([o["CAG-blend"][1] for _, o in runs])
        report[bk] = {"_n": len(runs)}
        print(f"\n{bk} (n={len(runs)})")
        for nm in names:
            h = np.array([o[nm][0] for _, o in runs])
            g = np.array([o[nm][1] for _, o in runs])
            d = g - ref
            se = float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else 0.0
            report[bk][nm] = {"harm": float(h.mean()), "gain": float(g.mean()), "diff": [float(d.mean()), se],
                              "p": PAIRED_P(d),
                              "splits_harm_over_alpha": int((h > ALPHA).sum())}
            print(f"  {nm:32s} {100 * h.mean():5.1f} / {g.mean():5.2f}  ({d.mean():+.2f} +- {se:.2f}, p = {PAIRED_P(d):.2g})"
                  f"  splits > alpha {int((h > ALPHA).sum())}/{len(h)}")
    json.dump(report, open(ROOT / "results" / f"baselines_cached{'_' + sub if sub else ''}.json", "w"), indent=1)


if __name__ == "__main__":
    main()

"""Support check (support_check.py) on top of the point-wise rules, on the cached splits.

A test domain is flagged when its distance to the nearest calibration domain
(standardised label-free domain features of local_reference.feats) exceeds
the (1 - beta) quantile of the leave-one-out nearest-neighbour distances
among calibration domains. Rules:
  X | abstain b      keep f0 on flagged domains
  nested | fallback b    use the CAG-blend decision on flagged domains
"nested" uses the v2 deep point model; when the v3 bounds of pair_point.py
exist, "nested v3" (transition-rate point model) is added in the same way.
Flagging only removes deployments (abstain), so a valid rule stays valid.
Usage: python rules_support.py [setting-substring]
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
import rules_mask as rm  # noqa: E402
import rules_v3 as r3  # noqa: E402
import support_check as sp  # noqa: E402

ALPHA = 0.1
BETAS = [0.05, 0.1, 0.2]


def calibrated(dec, cal, test):
    g = me.conformal_tau(np.array([bl.sup_score(dec(c)) for c in cal]), ALPHA)
    return [bl.apply_rule(dec(c), g) for c in test]


def evaluate(key):
    kind, setting, a, i = key.split("__")
    _, C, T, menu, _ = pc.split_of(kind, (setting, int(a), int(i)))
    S, A = pc.load(key), pa.load(key)
    assert len(C) == len(S["pc"]) and len(T) == len(S["pt"])
    pcx = [(c, x, menu) for c, x in zip(S["pc"], A["pc"])]
    ptx = [(c, x, menu) for c, x in zip(S["pt"], A["pt"])]
    base = {"CAG-blend": calibrated(lambda cx: ppg.decisions(cx[0], cx[2], rm.V1, None), pcx, ptx),
            "nested": calibrated(rm.RULES["loose fixed"], pcx, ptx)}
    if (pc.CACHE / f"{key}.v3").exists():
        V = r3.pp.load(key)
        base["nested v3"] = calibrated(r3.nested(r3.get_v3),
                                       [(c, x, v, menu) for c, x, v in zip(S["pc"], A["pc"], V["pc"])],
                                       [(c, x, v, menu) for c, x, v in zip(S["pt"], A["pt"], V["pt"])])
    out = dict(base)
    flags = {}
    for b in BETAS:
        f = sp.ood_flags(C, T, menu, b)
        flags[b] = float(f.mean())
        for name, res in base.items():
            out[f"{name} | abstain {b}"] = [(False, 0.0) if fl else r for fl, r in zip(f, res)]
        for name in [n for n in base if n.startswith("nested")]:
            out[f"{name} | fallback {b}"] = [cb if fl else r for fl, r, cb in zip(f, base[name], base["CAG-blend"])]
    out["_flagged"] = flags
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
        fl = {b: float(np.mean([o["_flagged"][b] for o in runs])) for b in BETAS}
        report[bk] = {"_n": len(runs), "_flagged": fl}
        line = []
        for name in [k for k in runs[0] if not k.startswith("_")]:
            h = float(np.mean([np.mean([d and v <= 0 for d, v in o[name]]) for o in runs]))
            g = 100 * float(np.mean([np.mean([v for _, v in o[name]]) for o in runs]))
            report[bk][name] = {"harm": h, "gain": g}
            line.append(f"{name} {100 * h:.1f}/{g:.2f}")
        print(f"\n{bk} (n={len(runs)}) flagged {fl}\n  " + "\n  ".join(line))
    json.dump(report, open(ROOT / "results" / f"rules_support{'_' + sub if sub else ''}.json", "w"), indent=1)


if __name__ == "__main__":
    main()

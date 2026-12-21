"""Group-conditional (Mondrian) calibration of the deployment rules on the cached splits.

The grid-sup conformal step is run separately inside groups that are
observable without labels, and each test domain uses the threshold of its
group:
  batch          batch size < 64 or >= 64
  batch x prior  batch size times a label-free prior estimate (normalised
                 entropy of the predicted-label histogram of f0 below or
                 above its median on the calibration domains)
A group with too few calibration domains for level alpha deploys nothing.
Reported per bucket: harm and gain (means over splits), and the largest
harm rate over the true test groups (label prior x batch size, pooled over
splits) for CAG-blend and the nested rule (v2 deep point model; "nested + gate
(v3)" with the transition-rate point model when pair_point.py bounds exist).
Usage: python rules_mondrian.py [setting-substring]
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

ALPHA = 0.1


def prior_entropy(w):
    k = int(max(w["y"].max(), w["p0"].max())) + 1
    h = np.bincount(w["p0"], minlength=k) / w["p0"].size
    h = h[h > 0]
    return float(-(h * np.log(h)).sum() / math.log(k))


def group_fns(C):
    med = float(np.median([prior_entropy(w) for w in C]))
    return {"marginal": lambda w: 0,
            "batch": lambda w: int(w["b"] >= 64),
            "batch x prior": lambda w: 2 * int(w["b"] >= 64) + int(prior_entropy(w) > med)}


def mondrian(dec, cal, test, gc, gt):
    scores = defaultdict(list)
    for c, g in zip(cal, gc):
        scores[g].append(bl.sup_score(dec(c)))
    tau = {g: me.conformal_tau(np.array(s), ALPHA) for g, s in scores.items()}
    return [bl.apply_rule(dec(c), tau.get(g, math.inf)) for c, g in zip(test, gt)]


def evaluate(key):
    kind, setting, a, i = key.split("__")
    _, C, T, _, _ = pc.split_of(kind, (setting, int(a), int(i)))
    S, A = pc.load(key), pa.load(key)
    menu = S["menu"]
    assert len(C) == len(S["pc"]) and len(T) == len(S["pt"])
    pcx = [(c, x, menu) for c, x in zip(S["pc"], A["pc"])]
    ptx = [(c, x, menu) for c, x in zip(S["pt"], A["pt"])]
    rules = {"CAG-blend": lambda cx: ppg.decisions(cx[0], cx[2], rm.V1, None),
             "nested + gate": rm.RULES["loose fixed"]}
    data = {name: (pcx, ptx) for name in rules}
    if (pc.CACHE / f"{key}.v3").exists():
        V = r3.pp.load(key)
        rules["nested + gate (v3)"] = r3.nested(r3.get_v3)
        data["nested + gate (v3)"] = ([(c, x, v, menu) for c, x, v in zip(S["pc"], A["pc"], V["pc"])],
                                      [(c, x, v, menu) for c, x, v in zip(S["pt"], A["pt"], V["pt"])])
    out = {"_groups": S["groups"]}
    for gname, fn in group_fns(C).items():
        gc, gt = [fn(w) for w in C], [fn(w) for w in T]
        for name, dec in rules.items():
            out[f"{name} | {gname}"] = mondrian(dec, *data[name], gc, gt)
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
        report[bk] = {"_n": len(runs)}
        print(f"\n{bk} (n={len(runs)})")
        for name in [k for k in runs[0] if not k.startswith("_")]:
            grp = defaultdict(list)
            for o in runs:
                for g, (d, v) in zip(o["_groups"], o[name]):
                    grp[g].append(d and v <= 0)
            worst = max(grp, key=lambda g: np.mean(grp[g]))
            s = {"harm": float(np.mean([np.mean([d and v <= 0 for d, v in o[name]]) for o in runs])),
                 "gain": 100 * float(np.mean([np.mean([v for _, v in o[name]]) for o in runs])),
                 "worst_group": worst, "worst_group_harm": float(np.mean(grp[worst])),
                 "groups_over_alpha": int(sum(np.mean(v) > ALPHA for v in grp.values()))}
            report[bk][name] = s
            print(f"  {name:30s} {100 * s['harm']:5.1f} / {s['gain']:5.2f}   worst group {worst:14s} "
                  f"{100 * s['worst_group_harm']:5.1f}   groups > alpha {s['groups_over_alpha']}")
    json.dump(report, open(ROOT / "results" / f"rules_mondrian{'_' + sub if sub else ''}.json", "w"), indent=1)


if __name__ == "__main__":
    main()

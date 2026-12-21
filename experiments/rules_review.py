"""Per-domain outcomes of CAG-Nest and its ablations on the cached splits.

For every cached split (prep_cache.py, prep_aux.py, pair_point.py) this script
stores, per test domain, whether each rule deployed and the realised gain, so
that split-level statistics can be computed (rules_review_stats.py):

  CAG-blend              whole updates, v1 point model (as in rules_local.py)
  CAG-Nest               self-tuned nested rule (rules_local.py)
  nested (fixed)         nested rule at the default t = -0.1, kappa = 0.5
  gate, no Gamma         same candidates as CAG-Nest (its tuned t and kappa),
                         chosen by the expected gain under the point law
                         (Gamma = 1), deployed iff that expected gain exceeds a
                         threshold calibrated by the same conformal step over
                         a threshold grid; the sensitivity model is not used
  gate, no Gamma, plug-in  the same, deployed iff the expected gain is positive
                         (no calibration)
  best on calibration    always deploy the update with the largest mean gain
                         on the calibration domains
  oracle single          best whole update chosen with the test labels

Usage: python rules_review.py [key-substring]
Output: results/rules_review_<substring>.json
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
import blend as bl  # noqa: E402
import pair_point as pp  # noqa: E402
import prep_aux as pa  # noqa: E402
import prep_cache as pc  # noqa: E402
import rules_local as rl  # noqa: E402
import rules_v3 as r3  # noqa: E402

# Thresholds on the expected gain (fraction of the batch); one per grid point,
# increasing, so that a larger grid index is a more conservative rule.
TAUS = np.linspace(-0.05, 0.25, len(bl.GRID))


def chosen_tk(name):
    if name == "CAG-blend":
        return -0.1, 0.5
    t, k = name.split("t=")[1].split(" k=")
    return float(t), float(k)


def no_gamma(z, t, kappa):
    c, x, v3, menu = z
    cand = r3.candidates(v3, x, c["m"], menu, t=t, kappa=kappa)
    key = max(cand, key=lambda q: cand[q][0][r3.I1])
    s, g = cand[key]
    e = float(s[r3.I1])
    return [(True, g) if e > tau else (False, 0.0) for tau in TAUS], (e > 0, g if e > 0 else 0.0)


def evaluate(key):
    kind, setting, a, i = key.split("__")
    R, C, T, menu, _ = pc.split_of(kind, (setting, int(a), int(i)))
    S, A, V = pc.load(key), pa.load(key), pp.load(key)
    z = {part: [(c, x, v, menu) for c, x, v in zip(S[part], A[part], V[part])] for part in ["oof", "pc", "pt"]}
    fam = rl.family(menu)
    dec = {name: {part: [f(q) for q in z[part]] for part in z} for name, f in fam.items()}
    score = {name: rl.cross_gain(d["oof"]) for name, d in dec.items()}
    best = max(score.values())
    chosen = rl.DEFAULT if score[rl.DEFAULT] >= best - 1e-12 else max(score, key=score.get)
    out = {"_groups": S["groups"], "_chosen": chosen}
    for label, name in [("CAG-blend", "CAG-blend"), ("nested (fixed)", rl.DEFAULT), ("CAG-Nest", chosen)]:
        out[label] = rl.calibrate_apply(dec[name]["pc"], dec[name]["pt"])
    t, k = chosen_tk(chosen)
    ng = {part: [no_gamma(q, t, k) for q in z[part]] for part in ["pc", "pt"]}
    out["gate, no Gamma"] = rl.calibrate_apply([d for d, _ in ng["pc"]], [d for d, _ in ng["pt"]])
    out["gate, no Gamma, plug-in"] = [p for _, p in ng["pt"]]
    mean_cal = {a: np.mean([c["act"][a]["gain"] for c in S["pc"]]) for a in menu}
    a_star = max(mean_cal, key=mean_cal.get)
    out["best on calibration"] = [(True, c["act"][a_star]["gain"]) for c in S["pt"]]
    out["oracle single"] = [(max(c["act"][a]["gain"] for a in menu) > 0,
                             max(0.0, max(c["act"][a]["gain"] for a in menu))) for c in S["pt"]]
    return key, out


def main():
    sub = sys.argv[1] if len(sys.argv) > 1 else ""
    keys = [k for k in pc.keys() if sub in k and (pc.CACHE / f"{k}.v3").exists()
            and (pc.CACHE / f"{k}.aux").exists()]
    with Pool(int(os.environ.get("WORKERS", 2))) as pool:
        outs = dict(pool.map(evaluate, keys, chunksize=1))
    res = {k: {"bucket": pc.bucket(k), **{n: [[bool(d), float(g)] for d, g in v] if not n.startswith("_") else v
                                          for n, v in o.items()}} for k, o in outs.items()}
    tag = sub.strip("_") or "all"
    json.dump(res, open(ROOT / "results" / f"rules_review_{tag}.json", "w"))
    print(f"{len(res)} splits -> results/rules_review_{tag}.json")


if __name__ == "__main__":
    main()

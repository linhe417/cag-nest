"""Point-wise gating of single updates as extra certified candidates. alpha = 0.1.

For an update a and threshold t, the gated predictor f_{a|t} uses f_a on the
flipped points whose Gamma = 1 score d_a(i) = P(h = +1) - P(h = -1) exceeds t
and f0 elsewhere. Unlike point_combo.py it never mixes two updates on one
batch, so it cannot do worse than f_a by choosing the wrong update.
Lower bound: sum of Delta^-_Gamma over the kept points; all candidates are
calibrated together with the grid-sup rule (validity as Corollary 1).
Rules: CAG-blend; + gates t=0; + gates t in {0, 0.2}; + gates and point combo.
Usage: python point_gate.py [reps]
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
import context_model as i2  # noqa: E402
import meta_eval as me  # noqa: E402
import head_to_head as hh  # noqa: E402
import strata_calib as sc  # noqa: E402
import frozen_eval as fe  # noqa: E402
import point_combo_split as pcs  # noqa: E402
from cag import patterns  # noqa: E402

ALPHA = 0.1
NAME = pcs.NAME
GRID = bl.GRID
I1 = pcs.I1
TS = [0.0, 0.2]


def add_gates(w, c, menu):
    D = pcs.full_D(w, c, menu)
    m = c["m"]
    for a in menu:
        h = patterns(w["y"], w["p0"], w["pa"][a]).astype(float)
        s = np.nan_to_num(D[a][:, I1], nan=-np.inf)
        for t in TS:
            keep = s > t
            c["act"][f"{a}|{t}"] = dict(D={NAME: D[a][keep]}, gain=float(h[keep].sum() / m))
    c["act"]["comb"] = pcs.combo(w, D, D, menu, m)
    return c


def run_split(R, C, T, menu):
    F = pcs.fitted(R, menu)
    pr = [fe.prep(w, menu, *F) for w in R]
    pc = [add_gates(w, fe.prep(w, menu, *F), menu) for w in C]
    pt = [add_gates(w, fe.prep(w, menu, *F), menu) for w in T]
    g0 = [f"{a}|0.0" for a in menu]
    g2 = [f"{a}|0.2" for a in menu]
    rules = {"CAG-blend": list(menu),
             "gates t=0 only": g0,
             "+ gates t=0": list(menu) + g0,
             "+ gates t=0,0.2": list(menu) + g0 + g2,
             "+ gates t=0 + comb": list(menu) + g0 + ["comb"]}
    out = {"_groups": [sc.true_group(w) for w in T]}
    for nm, names in rules.items():
        g = me.conformal_tau(np.array([bl.sup_score(pcs.decisions(c, names)) for c in pc]), ALPHA)
        out[nm] = [bl.apply_rule(pcs.decisions(c, names), g) for c in pt]
    X = np.array([c["feats"][a] for c in pr for a in menu])
    y = np.array([c["act"][a]["gain"] for c in pr for a in menu])
    ch = hh.cv_choice(X, y, np.repeat(np.arange(len(pr)), len(menu)))
    out["learned_cv"] = fe.learned(pr, pc, pt, menu, hh.VARIANTS[ch]().fit(X, y))
    out["oracle single"] = [(b > 0, max(0.0, b)) for b in [max(c["act"][a]["gain"] for a in menu) for c in pt]]
    out["oracle gate"] = [(b > 0, max(0.0, b)) for b in [max(c["act"][a]["gain"] for a in g0) for c in pt]]
    return out


def job(j):
    kind, args = j
    if kind == "seen":
        setting, n, i = args
        src, menu = hh.settings()[setting]
        W = hh.load()[src]
        p = np.random.default_rng([n, i, 17]).permutation(len(W))
        lab, T = [W[k] for k in p[:n]], [W[k] for k in p[n:]]
        return j, run_split(lab[:n // 2], lab[n // 2:], T, menu)
    setting, gi, i = args
    src, menu = hh.settings()[setting]
    W = hh.load()[src]
    _, is_test = hh.heldout_groups(setting)[gi]
    others = [w for w in W if not is_test(w)]
    T = [w for w in W if is_test(w)]
    p = np.random.default_rng([gi, i, 29]).permutation(len(others))
    return j, run_split([others[k] for k in p[:len(others) // 2]], [others[k] for k in p[len(others) // 2:]],
                        T, menu)


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    jobs = [("seen", (s, n, i)) for s in hh.settings() for n in [64, 160] for i in range(reps)]
    jobs += [("heldout", (s, gi, i)) for s in hh.settings() for gi in range(len(hh.heldout_groups(s)))
             for i in range(2)]
    with Pool(int(os.environ.get("WORKERS", os.cpu_count()))) as pool:
        res = pool.map(job, jobs, chunksize=1)
    buckets = defaultdict(list)
    for (kind, args), r in res:
        buckets[f"{args[0]}|seen|N={args[1]}" if kind == "seen" else f"{args[0]}|heldout"].append(r)
    report = {"_reps": reps}
    for bk, runs in buckets.items():
        keys = [k for k in runs[0] if not k.startswith("_")]
        report[bk] = {k: sc.summarise(runs, k) for k in keys}
        ref = np.array([100 * np.mean([g for _, g in r["CAG-blend"]]) for r in runs])
        for k in keys:
            d = np.array([100 * np.mean([x for _, x in r[k]]) for r in runs]) - ref
            report[bk][k]["dgain_vs_blend"] = [float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))]
        print(bk, json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2)) for k, v in report[bk].items()}),
              flush=True)
    json.dump(report, open(ROOT / "results" / "point_gate.json", "w"), indent=1)


if __name__ == "__main__":
    main()

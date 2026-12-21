"""Choose between whole-update and point-wise candidates on the reference domains.

Variants: "single" (CAG-blend, single updates), "gate" (single updates plus
gated updates f_{a|0}), "gate+comb" (plus the point-wise combination).
The variant is chosen by K-fold cross-validation on the reference domains R
only: for each fold, the point model and reference law are fitted on the other
folds, the held-out reference domains are scored, each variant is calibrated
with the grid-sup rule on its out-of-fold scores, and its realised gain is
averaged. The variant with the largest out-of-fold gain is then calibrated on
C and applied to T exactly as CAG-blend. C is not used for the choice, so the
calibration step and its guarantee are unchanged. alpha = 0.1.
Usage: python point_select.py [reps]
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
import head_to_head as hh  # noqa: E402
import strata_calib as sc  # noqa: E402
import frozen_eval as fe  # noqa: E402
import point_combo_split as pcs  # noqa: E402
import point_gate as pg  # noqa: E402

ALPHA = 0.1
FOLDS = 3


def variants(menu):
    g0 = [f"{a}|0.0" for a in menu]
    return {"single": list(menu), "gate": list(menu) + g0, "gate+comb": list(menu) + g0 + ["comb"]}


def oof_choice(R, menu, seed):
    V = variants(menu)
    fold = np.random.default_rng(list(seed) + [53]).permutation(len(R)) % FOLDS
    oof = []
    for f in range(FOLDS):
        F = pcs.fitted([w for w, k in zip(R, fold) if k != f], menu)
        oof += [pg.add_gates(w, fe.prep(w, menu, *F), menu) for w, k in zip(R, fold) if k == f]
    gain = {}
    for nm, names in V.items():
        dec = [pcs.decisions(c, names) for c in oof]
        g = me.conformal_tau(np.array([bl.sup_score(d) for d in dec]), ALPHA)
        gain[nm] = float(np.mean([x for _, x in [bl.apply_rule(d, g) for d in dec]]))
    return max(gain, key=gain.get), gain


def run_split(R, C, T, menu, seed):
    V = variants(menu)
    choice, oofg = oof_choice(R, menu, seed)
    F = pcs.fitted(R, menu)
    pc = [pg.add_gates(w, fe.prep(w, menu, *F), menu) for w in C]
    pt = [pg.add_gates(w, fe.prep(w, menu, *F), menu) for w in T]
    out = {"_groups": [sc.true_group(w) for w in T], "_choice": choice}
    for nm, names in V.items():
        g = me.conformal_tau(np.array([bl.sup_score(pcs.decisions(c, names)) for c in pc]), ALPHA)
        out[nm] = [bl.apply_rule(pcs.decisions(c, names), g) for c in pt]
    out["selected"] = out[choice]
    out["oracle single"] = [(b > 0, max(0.0, b)) for b in [max(c["act"][a]["gain"] for a in menu) for c in pt]]
    return out


def job(j):
    kind, args = j
    if kind == "seen":
        setting, n, i = args
        src, menu = hh.settings()[setting]
        W = hh.load()[src]
        p = np.random.default_rng([n, i, 17]).permutation(len(W))
        lab, T = [W[k] for k in p[:n]], [W[k] for k in p[n:]]
        return j, run_split(lab[:n // 2], lab[n // 2:], T, menu, [n, i])
    setting, gi, i = args
    src, menu = hh.settings()[setting]
    W = hh.load()[src]
    _, is_test = hh.heldout_groups(setting)[gi]
    others = [w for w in W if not is_test(w)]
    T = [w for w in W if is_test(w)]
    p = np.random.default_rng([gi, i, 29]).permutation(len(others))
    return j, run_split([others[k] for k in p[:len(others) // 2]], [others[k] for k in p[len(others) // 2:]],
                        T, menu, [gi, i, 1])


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
        ref = np.array([100 * np.mean([g for _, g in r["single"]]) for r in runs])
        for k in keys:
            d = np.array([100 * np.mean([x for _, x in r[k]]) for r in runs]) - ref
            report[bk][k]["dgain_vs_single"] = [float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))]
        report[bk]["_choices"] = {v: sum(r["_choice"] == v for r in runs) for v in ["single", "gate", "gate+comb"]}
        print(bk, report[bk]["_choices"],
              json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2)) for k, v in report[bk].items()
                          if not k.startswith("_")}), flush=True)
    json.dump(report, open(ROOT / "results" / "point_select.json", "w"), indent=1)


if __name__ == "__main__":
    main()

"""Reference-CV choice among whole-update and point-wise variants, v1 and v2 deep.

Variants (point model x candidates): single v1, gate+comb v1, single v2 deep,
gate+comb v2 deep, as in point_gate_rich.py. The variant is chosen by K-fold
cross-validation on the reference domains R only (models and reference laws
refitted without the held-out fold, grid-sup calibration on the out-of-fold
scores, largest mean realised gain). The chosen variant is then calibrated on
C and applied to T. C is not used for the choice, so the guarantee of the
calibration step is unchanged. alpha = 0.1.
With GPU=1 the point models are trained with XGBoost on the GPU (gpu_point.py).
Usage: python point_select_rich.py [reps]
"""
import json
import pickle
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
import gridsup as im  # noqa: E402
import meta_eval as me  # noqa: E402
import head_to_head as hh  # noqa: E402
import strata_calib as sc  # noqa: E402
import rich_point as rp  # noqa: E402
import point_gate_rich as pgr  # noqa: E402

GPU = os.environ.get("GPU") == "1"
if GPU:
    import gpu_point  # noqa: E402
    gpu_point.use_gpu()

ALPHA = 0.1
FOLDS = int(os.environ.get("FOLDS", 3))


def variants(menu):
    V = {}
    for nm in pgr.SCORES:
        tag = nm.replace("CAG-blend ", "")
        gates = [f"{a}|{nm}" for a in menu]
        V[f"single {tag}"] = (list(menu), nm)
        V[f"gate+comb {tag}"] = (list(menu) + gates + [f"comb|{nm}"], nm)
    return V


def prepared(R, D, menu):
    refs = {a: me.ref_counts(R, menu, a, "consensus") for a in menu}
    pooled = im.pooled_of(refs)
    models = {k: rp.fit(R, menu, fn, deep) for k, (fn, deep) in rp.MODELS.items()}
    lam = len(R) / (len(R) + 16)
    return [pgr.extend(w, rp.prep(w, menu, models, refs, pooled, lam), menu) for w in D]


def rule(pc, pt, names, nm):
    g = me.conformal_tau(np.array([bl.sup_score(pgr.decisions(c, names, nm)) for c in pc]), ALPHA)
    return [bl.apply_rule(pgr.decisions(c, names, nm), g) for c in pt]


def run_split(R, C, T, menu, seed):
    V = variants(menu)
    fold = np.random.default_rng(list(seed) + [53]).permutation(len(R)) % FOLDS
    oof = []
    for f in range(FOLDS):
        oof += prepared([w for w, k in zip(R, fold) if k != f], [w for w, k in zip(R, fold) if k == f], menu)
    oofd = {v: [float(x) for _, x in rule(oof, oof, *V[v])] for v in V}
    oofg = {v: float(np.mean(x)) for v, x in oofd.items()}
    choice = max(oofg, key=oofg.get)
    pc, pt = prepared(R, C, menu), prepared(R, T, menu)
    out = {"_groups": [sc.true_group(w) for w in T], "_choice": choice, "_oof": oofd}
    for v in V:
        out[v] = rule(pc, pt, *V[v])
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
    tag = ("_gpu" if GPU else "") + (f"_f{FOLDS}" if FOLDS != 3 else "")
    pickle.dump(res, open(ROOT / "results" / f"point_select_rich{tag}_raw.pkl", "wb"))
    buckets = defaultdict(list)
    for (kind, args), r in res:
        buckets[f"{args[0]}|seen|N={args[1]}" if kind == "seen" else f"{args[0]}|heldout"].append(r)
    report = {"_reps": reps}
    for bk, runs in buckets.items():
        keys = [k for k in runs[0] if not k.startswith("_")]
        report[bk] = {k: sc.summarise(runs, k) for k in keys}
        ref = np.array([100 * np.mean([g for _, g in r["single v1"]]) for r in runs])
        for k in keys:
            d = np.array([100 * np.mean([x for _, x in r[k]]) for r in runs]) - ref
            report[bk][k]["dgain_vs_single_v1"] = [float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))]
        report[bk]["_choices"] = {v: sum(r["_choice"] == v for r in runs) for v in variants(["x"])}
        print(bk, report[bk]["_choices"],
              json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2)) for k, v in report[bk].items()
                          if not k.startswith("_")}), flush=True)
    json.dump(report, open(ROOT / "results" / f"point_select_rich{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()

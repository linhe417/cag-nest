"""Model-assisted label estimates inside the certified set. alpha = 0.1.

hybrid_select.py estimates the gain of each update from k labels alone. Here
the point model of CAG-blend supplies a prediction hhat for every flip point
(the Gamma = 1 value of the blended reference law), and the labels only correct
its bias (difference estimator, as in prediction-powered inference):
    est_a = |U| / m * [ mean_U hhat_a + mean_pick (h_a - hhat_a) ]
with U the union of the flip sets of the candidates and hhat_a = h_a = 0 off
the flip set of a.
Variants (certified set at Gamma = 1 unless noted)
    ppi k            deploy argmax est_a if est_a > 0
    ppi lcb k        deploy argmax est_a if est_a - z * se_a > 0 (z = 1.28)
    ppi Ghat k       certified set at Gamma-hat of plain CAG-blend
    hybrid G=1 k     labels alone (hybrid_select.py)
Usage: python hybrid_ppi.py [reps]
"""
import json
import os
import sys
import zlib
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
import context_model as i2  # noqa: E402
import meta_eval as me  # noqa: E402
import head_to_head as hh  # noqa: E402
import strata_calib as sc  # noqa: E402
import frozen_eval as fe  # noqa: E402
import veto_cal as vc  # noqa: E402
import hybrid_select as hs  # noqa: E402
from cag import patterns  # noqa: E402

ALPHA = 0.1
KS = [5, 10, 20]
NAME = hs.NAME
GRID = hs.GRID
I1 = hs.I1
Z = 1.28


def hhat(w, c, a):
    """Predicted h for every point of the batch (0 off the flip set of a)."""
    out = np.zeros(len(w["y"]))
    d = np.nonzero(w["p0"] != w["pa"][a])[0]
    if len(d):
        out[d] = c["act"][a]["D"][NAME][:, I1]
    return out


def ppi_choice(w, c, L, gi, order, k, mode):
    S = [a for a in L if L[a][gi] > 0]
    if not S:
        return False, 0.0, 0
    flips = np.any([w["p0"] != w["pa"][a] for a in S], axis=0)
    U = np.nonzero(flips)[0]
    pick = [i for i in order if flips[i]][:k]
    m = len(w["y"])
    est, se = {}, {}
    for a in S:
        h = patterns(w["y"], w["p0"], w["pa"][a]).astype(float)
        p = hhat(w, c, a)
        r = (h - p)[pick] if pick else np.zeros(1)
        est[a] = len(U) / m * (p[U].mean() + r.mean())
        se[a] = len(U) / m * (r.std(ddof=1) / np.sqrt(len(r)) if len(r) > 1 else 1.0)
    a = max(est, key=est.get)
    thr = Z * se[a] if mode == "lcb" else 0.0
    if est[a] <= thr:
        return False, 0.0, len(pick)
    return True, c["act"][a]["gain"], len(pick)


def run_split(R, C, T, menu, seed):
    model = i2.fit_pattern_model(R, menu)
    laws = {"consensus": fe.LocalLaw(R, menu, "consensus")}
    pc = [fe.prep(w, menu, model, laws, len(R)) for w in C]
    pt = [fe.prep(w, menu, model, laws, len(R)) for w in T]
    Lt = [hs.lcb_table(c) for c in pt]
    ot = [hs.label_sample(w, menu, 0, [seed, 2, i]) for i, w in enumerate(T)]
    out = {"_groups": [sc.true_group(w) for w in T], "_labels": {}}

    def put(key, res):
        out[key] = [(d, x) for d, x, _ in res]
        out["_labels"][key] = float(np.mean([n for _, _, n in res]))

    g = me.conformal_tau(np.array([vc.sup(vc.decisions_veto(c, NAME, None)) for c in pc]), ALPHA)
    base = [vc.apply(vc.decisions_veto(c, NAME, None), g) for c in pt]
    put("CAG-blend", [(d, x, 0) for d, x, _ in base])
    idx = np.nonzero(GRID > g)[0]
    gi_hat = int(idx[0]) if np.isfinite(g) and idx.size else None
    for k in KS:
        put(f"hybrid G=1 k={k}", [hs.hybrid_choice(w, c, L, I1, o, k) for w, c, L, o in zip(T, pt, Lt, ot)])
        put(f"ppi k={k}", [ppi_choice(w, c, L, I1, o, k, "plain") for w, c, L, o in zip(T, pt, Lt, ot)])
        put(f"ppi lcb k={k}", [ppi_choice(w, c, L, I1, o, k, "lcb") for w, c, L, o in zip(T, pt, Lt, ot)])
        put(f"ppi Ghat k={k}", [(False, 0.0, 0)] * len(T) if gi_hat is None else
            [ppi_choice(w, c, L, gi_hat, o, k, "plain") for w, c, L, o in zip(T, pt, Lt, ot)])
    best = [max(v["gain"] for v in c["act"].values()) for c in pt]
    out["oracle"] = [(b > 0, max(0.0, b)) for b in best]
    return out


hs.run_split = run_split
job = hs.job


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    jobs = [("seen", (s, n, i)) for s in hh.settings() for n in [64, 160] for i in range(reps)]
    jobs += [("heldout", (s, gi, i)) for s in hh.settings() for gi in range(len(hh.heldout_groups(s)))
             for i in range(2)]
    jobs += [("shift", (name, 0.0, i)) for name in sc.SHIFTS for i in range(4)]
    with Pool(int(os.environ.get("WORKERS", os.cpu_count()))) as pool:
        res = pool.map(job, jobs, chunksize=1)
    buckets = defaultdict(list)
    for (kind, args), r in res:
        bk = {"seen": lambda: f"{args[0]}|seen|N={args[1]}", "heldout": lambda: f"{args[0]}|heldout",
              "shift": lambda: f"shift|{args[0]}"}[kind]()
        buckets[bk].append(r)
    report = {"_reps": reps}
    for bk, runs in buckets.items():
        keys = [k for k in runs[0] if not k.startswith("_")]
        report[bk] = {k: sc.summarise(runs, k) for k in keys}
        report[bk]["_labels"] = {k: float(np.mean([r["_labels"][k] for r in runs])) for k in runs[0]["_labels"]}
        print(bk, json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2)) for k, v in report[bk].items()
                              if not k.startswith("_")}), flush=True)
    json.dump(report, open(ROOT / "results" / "hybrid_ppi.json", "w"), indent=1)


if __name__ == "__main__":
    main()

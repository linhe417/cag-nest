"""Certified set, then label-based choice within it. alpha = 0.1.

Plain label selection (select-flips) has the highest gain among the few-label
rules but a harmful rate near 10%; CAG-blend with the label veto is safe but
chooses with the zero-label lower bound. Here both are combined:
    S(Gamma) = {a : LCB_Gamma(a) > 0}                 (CAG-blend, K = 16)
    label k points drawn uniformly from the union of the flip sets of S
    deploy argmax_{a in S} of the label estimate if that estimate is > 0
Variants
    hybrid k           Gamma = Gamma-hat of plain CAG-blend
    hybrid cal k       Gamma-hat calibrated with the hybrid rule itself (labelling
                       simulated on the calibration domains, grid-sup)
    hybrid G=1 k       Gamma = 1 (the certified set reduces to a positive
                       point estimate), with the label check as the only guard
Baselines on the same splits: CAG-blend, CAG-blend veto k, select-flips k.
Usage: python hybrid_select.py [reps]
"""
import json
import math
import os
import sys
import zlib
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
import veto_cal as vc  # noqa: E402
import few_label_baselines as fb  # noqa: E402
from cag import patterns  # noqa: E402

ALPHA = 0.1
KS = [10, 20]
NAME = "CAG-blend K=16"
fe.SCORES = {NAME: fe.SCORES[NAME]}
GRID = bl.GRID
I1 = int(np.argmin(np.abs(np.log(GRID))))


def lcb_table(c):
    return {a: v["D"][NAME].sum(0) / c["m"] for a, v in c["act"].items()}


def label_sample(w, menu, k, seed):
    """Fixed labelled sample per domain: a random order of the union of all flip sets."""
    U = np.nonzero(np.any([w["p0"] != w["pa"][a] for a in menu], axis=0))[0]
    return np.random.default_rng(seed).permutation(U)


def hybrid_choice(w, c, L, gi, order, k):
    S = [a for a in L if L[a][gi] > 0]
    if not S:
        return False, 0.0, 0
    flips = np.any([w["p0"] != w["pa"][a] for a in S], axis=0)
    pick = [i for i in order if flips[i]][:k]
    if not pick:
        return False, 0.0, 0
    nU = int(flips.sum())
    est = {a: nU / len(w["y"]) * float(patterns(w["y"], w["p0"], w["pa"][a])[pick].mean()) for a in S}
    a = max(est, key=est.get)
    if est[a] <= 0:
        return False, 0.0, len(pick)
    return True, c["act"][a]["gain"], len(pick)


def run_split(R, C, T, menu, seed):
    model = i2.fit_pattern_model(R, menu)
    laws = {"consensus": fe.LocalLaw(R, menu, "consensus")}
    pc = [fe.prep(w, menu, model, laws, len(R)) for w in C]
    pt = [fe.prep(w, menu, model, laws, len(R)) for w in T]
    Lc, Lt = [lcb_table(c) for c in pc], [lcb_table(c) for c in pt]
    oc = [label_sample(w, menu, 0, [seed, 1, i]) for i, w in enumerate(C)]
    ot = [label_sample(w, menu, 0, [seed, 2, i]) for i, w in enumerate(T)]
    out = {"_groups": [sc.true_group(w) for w in T], "_labels": {}}

    def put(key, res):
        out[key] = [(d, x) for d, x, _ in res]
        out["_labels"][key] = float(np.mean([n for _, _, n in res]))

    g = me.conformal_tau(np.array([vc.sup(vc.decisions_veto(c, NAME, None)) for c in pc]), ALPHA)
    base = [vc.apply(vc.decisions_veto(c, NAME, None), g) for c in pt]
    put("CAG-blend", [(d, x, 0) for d, x, _ in base])
    gi_hat = np.nonzero(GRID > g)[0]
    gi_hat = int(gi_hat[0]) if np.isfinite(g) and gi_hat.size else None
    rng = np.random.default_rng([seed, 3])
    for k in KS:
        okt = [vc.veto_ok(w, menu, k, rng) for w in T]
        put(f"CAG-blend veto k={k}", [(d and ok[a][0], x if d and ok[a][0] else 0.0, ok[a][1] if d else 0)
                                      for (d, x, a), ok in zip(base, okt)])
        res = []
        for w, c, o in zip(T, pt, ot):
            U = [i for i in o][:k]
            if not U:
                res.append((False, 0.0, 0))
                continue
            est = {a: len(o) / len(w["y"]) * float(patterns(w["y"], w["p0"], w["pa"][a])[U].mean()) for a in menu}
            a = max(est, key=est.get)
            res.append((est[a] > 0, c["act"][a]["gain"] if est[a] > 0 else 0.0, len(U)))
        put(f"select-flips k={k}", res)
        if gi_hat is None:
            put(f"hybrid k={k}", [(False, 0.0, 0)] * len(T))
        else:
            put(f"hybrid k={k}", [hybrid_choice(w, c, L, gi_hat, o, k) for w, c, L, o in zip(T, pt, Lt, ot)])
        put(f"hybrid G=1 k={k}", [hybrid_choice(w, c, L, I1, o, k) for w, c, L, o in zip(T, pt, Lt, ot)])
        scores = []
        for w, c, L, o in zip(C, pc, Lc, oc):
            bad = [GRID[gi] for gi in range(len(GRID))
                   for d, x, _ in [hybrid_choice(w, c, L, gi, o, k)] if d and x <= 0]
            scores.append(max(bad) if bad else 0.0)
        gh = me.conformal_tau(np.array(scores), ALPHA)
        idx = np.nonzero(GRID > gh)[0]
        if not np.isfinite(gh) or not idx.size:
            put(f"hybrid cal k={k}", [(False, 0.0, 0)] * len(T))
        else:
            put(f"hybrid cal k={k}", [hybrid_choice(w, c, L, int(idx[0]), o, k)
                                      for w, c, L, o in zip(T, pt, Lt, ot)])
    best = [max(v["gain"] for v in c["act"].values()) for c in pt]
    out["oracle"] = [(b > 0, max(0.0, b)) for b in best]
    return out


def job(j):
    kind, args = j
    seed = zlib.crc32(repr(j).encode())
    if kind == "seen":
        setting, n, i = args
        src, menu = hh.settings()[setting]
        W = hh.load()[src]
        p = np.random.default_rng([n, i, 17]).permutation(len(W))
        lab, T = [W[k] for k in p[:n]], [W[k] for k in p[n:]]
        return j, run_split(lab[:n // 2], lab[n // 2:], T, menu, seed)
    if kind == "heldout":
        setting, gi, i = args
        src, menu = hh.settings()[setting]
        W = hh.load()[src]
        gname, is_test = hh.heldout_groups(setting)[gi]
        others = [w for w in W if not is_test(w)]
        T = [w for w in W if is_test(w)]
        p = np.random.default_rng([gi, i, 29]).permutation(len(others))
        r = run_split([others[k] for k in p[:len(others) // 2]], [others[k] for k in p[len(others) // 2:]],
                      T, menu, seed)
        r["_hgroup"] = gname
        return j, r
    name, frac, i = args
    src, is_src, is_tgt = sc.SHIFTS[name]
    W = hh.load()[src]
    menu = sc.st.menu_of(name)
    R, C, T = sc.split_source(W, is_src, is_tgt, frac,
                              np.random.default_rng([zlib.crc32(name.encode()), int(frac * 100), i]))
    return j, run_split(R, C, T, menu, seed)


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
        if kind == "seen":
            bk = f"{args[0]}|seen|N={args[1]}"
        elif kind == "heldout":
            bk = f"{args[0]}|heldout"
        else:
            bk = f"shift|{args[0]}"
        buckets[bk].append(r)
    report = {"_reps": reps}
    for bk, runs in buckets.items():
        keys = [k for k in runs[0] if not k.startswith("_")]
        report[bk] = {k: sc.summarise(runs, k) for k in keys}
        report[bk]["_labels"] = {k: float(np.mean([r["_labels"][k] for r in runs])) for k in runs[0]["_labels"]}
        print(bk, json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2)) for k, v in report[bk].items()
                              if not k.startswith("_")}), flush=True)
    json.dump(report, open(ROOT / "results" / "hybrid_select.json", "w"), indent=1)


if __name__ == "__main__":
    main()

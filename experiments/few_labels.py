"""From zero to a few target labels. Total error budget alpha = 0.1.

two-stage k     stage 1: CAG-blend (K = 16) calibrated at alpha_0 = 0.05; if it
                deploys, done (no labels). Otherwise take the update with the
                largest blended lower bound at Gamma-hat, label k points drawn
                uniformly from its flip set, and deploy it if the empirical-
                Bernstein lower bound on its gain (cag.targeted_label_lcb, delta =
                0.05) is positive. Harm <= alpha_0 + delta on exchangeable domains;
                the stage-2 guarantee holds on every domain.
veto k          CAG-blend at alpha = 0.1; before deploying, label k points drawn
                uniformly from the flip set of the deployed update and cancel the
                deployment if their summed gain h is <= 0. Vetoing only removes
                deployments, so the guarantee of CAG-blend is kept; the veto
                targets large failures under shift. (Stage 2 alone, with labels on
                every domain, certified almost nothing with k <= 50 in pilot runs.)
CAG-blend       zero labels, alpha = 0.1 (reference)
If the flip set has at most k points, all of them are labelled and the gain
is known exactly. Labels used per domain are reported.
Usage: python few_labels.py [reps]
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
import gridsup as im  # noqa: E402
import context_model as i2  # noqa: E402
import meta_eval as me  # noqa: E402
import head_to_head as hh  # noqa: E402
import strata_calib as sc  # noqa: E402
from cag import patterns  # noqa: E402
from cag.bounds import targeted_label_lcb  # noqa: E402

ALPHA, ALPHA0, DELTA = 0.1, 0.05, 0.05
KS = [10, 20, 50]
VETO_KS = [3, 5, 10, 20]


def candidate(c, g_hat):
    idx = np.nonzero(bl.GRID > g_hat)[0] if np.isfinite(g_hat) else np.array([])
    gi = idx[0] if idx.size else len(bl.GRID) - 1
    s = {a: float(v["D"]["blend"][:, gi].sum() / c["m"]) for a, v in c["act"].items()}
    return max(s, key=s.get)


def deployed(c, g_hat):
    idx = np.nonzero(bl.GRID > g_hat)[0]
    gi = idx[0]
    s = {a: float(v["D"]["blend"][:, gi].sum() / c["m"]) for a, v in c["act"].items()}
    return max(s, key=s.get)


def flip_test(w, a, k, delta, rng):
    h_all = patterns(w["y"], w["p0"], w["pa"][a])
    flips = np.nonzero(w["p0"] != w["pa"][a])[0]
    m = len(h_all)
    if len(flips) == 0:
        return False, 0
    if len(flips) <= k:
        return h_all[flips].sum() > 0, len(flips)
    pick = rng.choice(flips, size=k, replace=False)
    return targeted_label_lcb(h_all[pick], len(flips), m, delta) > 0, k


def run_split(R, C, T, menu, seed):
    rng = np.random.default_rng(seed)
    refs = {a: me.ref_counts(R, menu, a, "consensus") for a in menu}
    pooled = im.pooled_of(refs)
    model = i2.fit_pattern_model(R, menu)
    lams = {"blend": len(R) / (len(R) + 16)}
    pc = [bl.prep(w, menu, model, refs, pooled, lams) for w in C]
    pt = [bl.prep(w, menu, model, refs, pooled, lams) for w in T]
    scores = np.array([bl.sup_score(bl.decisions(c, "blend")) for c in pc])
    g10 = me.conformal_tau(scores, ALPHA)
    g05 = me.conformal_tau(scores, ALPHA0)
    out = {"_groups": [sc.true_group(w) for w in T], "_labels": {}}
    out["CAG-blend"] = [bl.apply_rule(bl.decisions(c, "blend"), g10) for c in pt]
    for k in KS:
        two, lab_two = [], []
        for w, c in zip(T, pt):
            a = candidate(c, g05)
            d0, g0 = bl.apply_rule(bl.decisions(c, "blend"), g05)
            if d0:
                two.append((True, g0))
                lab_two.append(0)
            else:
                ok, n = flip_test(w, a, k, DELTA, rng)
                two.append((ok, c["act"][a]["gain"] if ok else 0.0))
                lab_two.append(n)
        out[f"two-stage k={k}"] = two
        out["_labels"][f"two-stage k={k}"] = float(np.mean(lab_two))
    for k in VETO_KS:
        vet, lab = [], []
        for w, c, (d, g) in zip(T, pt, out["CAG-blend"]):
            if not d:
                vet.append((False, 0.0))
                lab.append(0)
                continue
            a = deployed(c, g10)
            h_all = patterns(w["y"], w["p0"], w["pa"][a])
            flips = np.nonzero(w["p0"] != w["pa"][a])[0]
            pick = flips if len(flips) <= k else rng.choice(flips, size=k, replace=False)
            lab.append(len(pick))
            vet.append((False, 0.0) if h_all[pick].sum() <= 0 else (True, g))
        out[f"veto k={k}"] = vet
        out["_labels"][f"veto k={k}"] = float(np.mean(lab))
    best = [max(v["gain"] for v in c["act"].values()) for c in pt]
    out["oracle"] = [(g > 0, max(0.0, g)) for g in best]
    return out


def job(j):
    kind, args = j
    if kind == "seen":
        setting, n, i = args
        src, menu = hh.settings()[setting]
        W = hh.load()[src]
        p = np.random.default_rng([n, i, 17]).permutation(len(W))
        lab, T = [W[k] for k in p[:n]], [W[k] for k in p[n:]]
        return j, run_split(lab[:n // 2], lab[n // 2:], T, menu, [n, i, 3])
    if kind == "heldout":
        setting, gi, i = args
        src, menu = hh.settings()[setting]
        W = hh.load()[src]
        gname, is_test = hh.heldout_groups(setting)[gi]
        others = [w for w in W if not is_test(w)]
        T = [w for w in W if is_test(w)]
        p = np.random.default_rng([gi, i, 29]).permutation(len(others))
        r = run_split([others[k] for k in p[:len(others) // 2]], [others[k] for k in p[len(others) // 2:]], T,
                      menu, [gi, i, 3])
        r["_hgroup"] = gname
        return j, r
    name, i = args
    src, is_src, is_tgt = sc.SHIFTS[name]
    W = hh.load()[src]
    rng = np.random.default_rng([zlib.crc32(name.encode()), 0, i])
    R, C, T = sc.split_source(W, is_src, is_tgt, 0.0, rng)
    return j, run_split(R, C, T, sc.st.menu_of(name), [zlib.crc32(name.encode()), i])


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    jobs = [("seen", (s, n, i)) for s in hh.settings() for n in [20, 64, 160] for i in range(reps)]
    jobs += [("heldout", (s, gi, i)) for s in hh.settings() for gi in range(len(hh.heldout_groups(s)))
             for i in range(2)]
    jobs += [("shift", (name, i)) for name in sc.SHIFTS for i in range(5)]
    with Pool(int(os.environ.get("WORKERS", os.cpu_count()))) as pool:
        res = pool.map(job, jobs, chunksize=1)
    buckets = defaultdict(list)
    for (kind, args), r in res:
        key = {"seen": lambda: f"{args[0]}|seen|N={args[1]}", "heldout": lambda: f"{args[0]}|heldout",
               "shift": lambda: f"shift|{args[0]}"}[kind]()
        buckets[key].append(r)
    report = {"_reps": reps}
    for bk, runs in buckets.items():
        keys = [k for k in runs[0] if not k.startswith("_")]
        report[bk] = {k: sc.summarise(runs, k) for k in keys}
        report[bk]["_labels_two_stage"] = {k: float(np.mean([r["_labels"][k] for r in runs]))
                                           for k in runs[0]["_labels"]}
        print(bk, json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2))
                              for k, v in report[bk].items() if not k.startswith("_")}), flush=True)
    json.dump(report, open(ROOT / "results" / "few_labels.json", "w"), indent=1)


if __name__ == "__main__":
    main()

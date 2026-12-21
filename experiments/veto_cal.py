"""Veto-aware calibration. alpha = 0.1.

veto k        calibrate Gamma as usual, then cancel a deployment if k labels drawn
              uniformly from the flip set of the deployed update have summed gain <= 0
veto-cal k    the same veto is simulated on every calibration domain (with one fixed
              label sample per domain and update), and Gamma is calibrated on the
              harmful deployments that survive the veto. The calibrated rule
              (certificate plus veto) is valid under exchangeability; the veto still
              acts on test domains under shift.
Scores: CAG-blend (K = 16) and CAG strata kNN10.
Usage: python veto_cal.py [reps]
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
from cag import patterns  # noqa: E402

ALPHA = 0.1
KS = [5, 10, 20]
NAMES = ["CAG-blend K=16", "CAG strata kNN10"]
fe.SCORES = {k: fe.SCORES[k] for k in NAMES}


def veto_ok(w, menu, k, rng):
    """Per update: True if the k-label sample of its flip set has summed gain > 0."""
    res = {}
    for a in menu:
        h = patterns(w["y"], w["p0"], w["pa"][a])
        flips = np.nonzero(w["p0"] != w["pa"][a])[0]
        if len(flips) == 0:
            res[a] = (False, 0)
            continue
        pick = flips if len(flips) <= k else rng.choice(flips, size=k, replace=False)
        res[a] = (bool(h[pick].sum() > 0), len(pick))
    return res


def decisions_veto(c, name, ok):
    out = []
    for gi in range(len(bl.GRID)):
        s = {a: float(v["D"][name][:, gi].sum() / c["m"]) for a, v in c["act"].items()}
        a = max(s, key=s.get)
        dep = s[a] > 0 and (ok is None or ok[a][0])
        out.append((dep, c["act"][a]["gain"] if dep else 0.0, a))
    return out


def apply(dec, g_hat):
    if not np.isfinite(g_hat):
        return (False, 0.0, None)
    idx = np.nonzero(bl.GRID > g_hat)[0]
    return dec[idx[0]] if idx.size else (False, 0.0, None)


def sup(dec):
    bad = [bl.GRID[i] for i, (d, g, _) in enumerate(dec) if d and g <= 0]
    return max(bad) if bad else 0.0


def run_split(R, C, T, menu, seed):
    rng = np.random.default_rng(seed)
    model = i2.fit_pattern_model(R, menu)
    laws = {"consensus": fe.LocalLaw(R, menu, "consensus")}
    pc = [fe.prep(w, menu, model, laws, len(R)) for w in C]
    pt = [fe.prep(w, menu, model, laws, len(R)) for w in T]
    okc = {k: [veto_ok(w, menu, k, rng) for w in C] for k in KS}
    okt = {k: [veto_ok(w, menu, k, rng) for w in T] for k in KS}
    out = {"_groups": [sc.true_group(w) for w in T], "_labels": {}}
    for name in NAMES:
        g = me.conformal_tau(np.array([sup(decisions_veto(c, name, None)) for c in pc]), ALPHA)
        base = [apply(decisions_veto(c, name, None), g) for c in pt]
        out[name] = [(d, x) for d, x, _ in base]
        for k in KS:
            res, lab = [], []
            for (d, x, a), ok in zip(base, okt[k]):
                keep = d and ok[a][0]
                res.append((keep, x if keep else 0.0))
                lab.append(ok[a][1] if d else 0)
            out[f"{name} | veto k={k}"] = res
            out["_labels"][f"{name} | veto k={k}"] = float(np.mean(lab))
            gv = me.conformal_tau(np.array([sup(decisions_veto(c, name, ok)) for c, ok in zip(pc, okc[k])]), ALPHA)
            res, lab = [], []
            for c, ok in zip(pt, okt[k]):
                d0 = apply(decisions_veto(c, name, None), gv)
                d, x, _ = apply(decisions_veto(c, name, ok), gv)
                res.append((d, x))
                lab.append(ok[d0[2]][1] if d0[0] else 0)
            out[f"{name} | veto-cal k={k}"] = res
            out["_labels"][f"{name} | veto-cal k={k}"] = float(np.mean(lab))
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
        return j, run_split(lab[:n // 2], lab[n // 2:], T, menu, [n, i, 7])
    if kind == "heldout":
        setting, gi, i = args
        src, menu = hh.settings()[setting]
        W = hh.load()[src]
        gname, is_test = hh.heldout_groups(setting)[gi]
        others = [w for w in W if not is_test(w)]
        T = [w for w in W if is_test(w)]
        p = np.random.default_rng([gi, i, 29]).permutation(len(others))
        r = run_split([others[k] for k in p[:len(others) // 2]], [others[k] for k in p[len(others) // 2:]], T,
                      menu, [gi, i, 7])
        r["_hgroup"] = gname
        return j, r
    name, i = args
    src, is_src, is_tgt = sc.SHIFTS[name]
    W = hh.load()[src]
    rng = np.random.default_rng([zlib.crc32(name.encode()), 0, i])
    R, C, T = sc.split_source(W, is_src, is_tgt, 0.0, rng)
    return j, run_split(R, C, T, sc.st.menu_of(name), [zlib.crc32(name.encode()), i, 7])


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
        report[bk]["_labels"] = {k: float(np.mean([r["_labels"][k] for r in runs])) for k in runs[0]["_labels"]}
        print(bk, json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2))
                              for k, v in report[bk].items() if not k.startswith("_")}), flush=True)
    json.dump(report, open(ROOT / "results" / "veto_cal.json", "w"), indent=1)


if __name__ == "__main__":
    main()

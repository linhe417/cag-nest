"""Point-wise gating and combination driven by the richer point model. alpha = 0.1.

Same candidates as point_gate.py (single updates, gated updates f_{a|0}, the
point-wise combination) but the scores d_a(i) and bounds come from CAG-blend
with the v1 or the v2 deep point model of rich_point.py. Reports the oracle of
the gated candidates for each model, which measures how well each point model
ranks flipped points, and the calibrated rules.
Usage: python point_gate_rich.py [reps]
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
import gridsup as im  # noqa: E402
import meta_eval as me  # noqa: E402
import head_to_head as hh  # noqa: E402
import strata_calib as sc  # noqa: E402
import rich_point as rp  # noqa: E402
from cag import patterns  # noqa: E402

ALPHA = 0.1
GRID = bl.GRID
I1 = int(np.argmin(np.abs(np.log(GRID))))
rp.MODELS = {k: rp.MODELS[k] for k in ["v1", "v2 deep"]}
SCORES = ["CAG-blend v1", "CAG-blend v2 deep"]


def extend(w, c, menu):
    m = c["m"]
    for nm in SCORES:
        Dfull, H = {}, {}
        for a in menu:
            d = np.nonzero(w["p0"] != w["pa"][a])[0]
            F = np.full((m, len(GRID)), np.nan)
            F[d] = c["act"][a]["D"][nm]
            Dfull[a] = F
            H[a] = patterns(w["y"], w["p0"], w["pa"][a]).astype(float)
        for a in menu:
            keep = np.nan_to_num(Dfull[a][:, I1], nan=-np.inf) > 0
            c["act"][f"{a}|{nm}"] = dict(D={nm: Dfull[a][keep]}, gain=float(H[a][keep].sum() / m))
        score = np.stack([np.nan_to_num(Dfull[a][:, I1], nan=-np.inf) for a in menu])
        best, use = score.argmax(0), score.max(0) > 0
        D, h = np.zeros((m, len(GRID))), np.zeros(m)
        for j, a in enumerate(menu):
            sel = use & (best == j)
            D[sel], h[sel] = Dfull[a][sel], H[a][sel]
        c["act"][f"comb|{nm}"] = dict(D={nm: D[use]}, gain=float(h.sum() / m))
    return c


def decisions(c, names, nm):
    res = []
    for gi in range(len(GRID)):
        s = {a: float(c["act"][a]["D"][nm][:, gi].sum() / c["m"]) for a in names}
        a = max(s, key=s.get)
        res.append((s[a] > 0, c["act"][a]["gain"] if s[a] > 0 else 0.0))
    return res


def run_split(R, C, T, menu):
    refs = {a: me.ref_counts(R, menu, a, "consensus") for a in menu}
    pooled = im.pooled_of(refs)
    models = {k: rp.fit(R, menu, fn, deep) for k, (fn, deep) in rp.MODELS.items()}
    lam = len(R) / (len(R) + 16)
    pc = [extend(w, rp.prep(w, menu, models, refs, pooled, lam), menu) for w in C]
    pt = [extend(w, rp.prep(w, menu, models, refs, pooled, lam), menu) for w in T]
    out = {"_groups": [sc.true_group(w) for w in T]}
    for nm in SCORES:
        tag = nm.replace("CAG-blend ", "")
        gates = [f"{a}|{nm}" for a in menu]
        for rule, names in {"single": list(menu), "gate": list(menu) + gates,
                            "gate+comb": list(menu) + gates + [f"comb|{nm}"]}.items():
            g = me.conformal_tau(np.array([bl.sup_score(decisions(c, names, nm)) for c in pc]), ALPHA)
            out[f"{rule} {tag}"] = [bl.apply_rule(decisions(c, names, nm), g) for c in pt]
        out[f"oracle gate {tag}"] = [(b > 0, max(0.0, b)) for b in
                                     [max(c["act"][x]["gain"] for x in gates) for c in pt]]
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
        ref = np.array([100 * np.mean([g for _, g in r["single v1"]]) for r in runs])
        for k in keys:
            d = np.array([100 * np.mean([x for _, x in r[k]]) for r in runs]) - ref
            report[bk][k]["dgain_vs_single_v1"] = [float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))]
        print(bk, json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2)) for k, v in report[bk].items()}),
              flush=True)
    json.dump(report, open(ROOT / "results" / "point_gate_rich.json", "w"), indent=1)


if __name__ == "__main__":
    main()

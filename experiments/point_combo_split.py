"""Point-wise combination with independent selection and bound. alpha = 0.1.

point_combo.py picks a*(i) = argmax_a d_a(i) and bounds the combined predictor
with the same scores, so its lower bound carries a winner's-curse bias. Here
the reference domains are split into halves A and B; a point model and
reference law fitted on A choose a*(i), and those fitted on B give the lower
bound Delta^-_Gamma(i, a*(i)) (and vice versa for the second combination).
Single updates keep the bound fitted on all reference domains. Every
candidate enters one menu calibrated with the grid-sup rule, so validity is
that of Corollary 1.
Rules: CAG-blend (single updates), + comb (same-model, as point_combo.py),
+ comb A->B, + comb A->B and B->A. Learned selector (CV) for reference.
Usage: python point_combo_split.py [reps]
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
from cag import patterns  # noqa: E402

ALPHA = 0.1
NAME = "CAG-blend K=16"
fe.SCORES = {NAME: fe.SCORES[NAME]}
GRID = bl.GRID
I1 = int(np.argmin(np.abs(np.log(GRID))))


def full_D(w, c, menu):
    m = c["m"]
    out = {}
    for a in menu:
        d = np.nonzero(w["p0"] != w["pa"][a])[0]
        F = np.full((m, len(GRID)), np.nan)
        F[d] = c["act"][a]["D"][NAME]
        out[a] = F
    return out


def combo(w, Dsel, Dbnd, menu, m):
    score = np.stack([np.nan_to_num(Dsel[a][:, I1], nan=-np.inf) for a in menu])
    best, use = score.argmax(0), score.max(0) > 0
    D = np.zeros((m, len(GRID)))
    h = np.zeros(m)
    for j, a in enumerate(menu):
        sel = use & (best == j)
        D[sel] = Dbnd[a][sel]
        h[sel] = patterns(w["y"], w["p0"], w["pa"][a])[sel]
    return dict(D={NAME: D[use]}, gain=float(h.sum() / m))


def prep_all(w, menu, F, A, B):
    c = fe.prep(w, menu, *F)
    cA, cB = fe.prep(w, menu, *A), fe.prep(w, menu, *B)
    Df, DA, DB = full_D(w, c, menu), full_D(w, cA, menu), full_D(w, cB, menu)
    c["act"]["comb same"] = combo(w, Df, Df, menu, c["m"])
    c["act"]["comb A>B"] = combo(w, DA, DB, menu, c["m"])
    c["act"]["comb B>A"] = combo(w, DB, DA, menu, c["m"])
    return c


def decisions(c, names):
    res = []
    for gi in range(len(GRID)):
        s = {a: float(c["act"][a]["D"][NAME][:, gi].sum() / c["m"]) for a in names}
        a = max(s, key=s.get)
        res.append((s[a] > 0, c["act"][a]["gain"] if s[a] > 0 else 0.0))
    return res


def fitted(R, menu):
    return i2.fit_pattern_model(R, menu), {"consensus": fe.LocalLaw(R, menu, "consensus")}, len(R)


def run_split(R, C, T, menu, seed):
    p = np.random.default_rng(list(seed) + [41]).permutation(len(R))
    F = fitted(R, menu)
    A = fitted([R[k] for k in p[:len(R) // 2]], menu)
    B = fitted([R[k] for k in p[len(R) // 2:]], menu)
    pr = [fe.prep(w, menu, *F) for w in R]
    pc = [prep_all(w, menu, F, A, B) for w in C]
    pt = [prep_all(w, menu, F, A, B) for w in T]
    rules = {"CAG-blend": list(menu),
             "+ comb same": list(menu) + ["comb same"],
             "+ comb A>B": list(menu) + ["comb A>B"],
             "+ comb A>B, B>A": list(menu) + ["comb A>B", "comb B>A"]}
    out = {"_groups": [sc.true_group(w) for w in T]}
    for nm, names in rules.items():
        g = me.conformal_tau(np.array([bl.sup_score(decisions(c, names)) for c in pc]), ALPHA)
        out[nm] = [bl.apply_rule(decisions(c, names), g) for c in pt]
    X = np.array([c["feats"][a] for c in pr for a in menu])
    y = np.array([c["act"][a]["gain"] for c in pr for a in menu])
    ch = hh.cv_choice(X, y, np.repeat(np.arange(len(pr)), len(menu)))
    reg = hh.VARIANTS[ch]().fit(X, y)
    out["learned_cv"] = fe.learned(pr, pc, pt, menu, reg)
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
        ref = np.array([100 * np.mean([g for _, g in r["CAG-blend"]]) for r in runs])
        for k in keys:
            d = np.array([100 * np.mean([x for _, x in r[k]]) for r in runs]) - ref
            report[bk][k]["dgain_vs_blend"] = [float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))]
        print(bk, json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2)) for k, v in report[bk].items()}),
              flush=True)
    json.dump(report, open(ROOT / "results" / "point_combo_split.json", "w"), indent=1)


if __name__ == "__main__":
    main()

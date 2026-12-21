"""Point-wise combination of updates as an extra certified candidate. alpha = 0.1.

For every point i and update a with f_a(x_i) != f0(x_i), CAG-blend's reference
law gives d_a(i) = P(h = +1) - P(h = -1) (the Gamma = 1 value) and the lower
bound Delta^-_Gamma(i, a). The combined predictor
    f_comb(x_i) = f_{a*(i)}(x_i)  with a*(i) = argmax_a d_a(i), if d_a*(i) > t
                = f0(x_i)          otherwise
is one more black-box candidate. Its lower bound at Gamma is
sum_i Delta^-_Gamma(i, a*(i)) / m, and its true gain is the mean of h over the
points it changes. The rule picks the candidate (single updates and f_comb)
with the largest lower bound and is calibrated with the grid-sup rule, so the
guarantee is that of Corollary 1. Thresholds t in {0, 0.2}.
Compared with CAG-blend on single updates and the CV-tuned learned selector
(both calibrated as usual). The oracle is the best single update.
Usage: python point_combo.py [reps]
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
import hybrid_select as hs  # noqa: E402
from cag import patterns  # noqa: E402

ALPHA = 0.1
NAME = "CAG-blend K=16"
fe.SCORES = {NAME: fe.SCORES[NAME]}
GRID = bl.GRID
I1 = int(np.argmin(np.abs(np.log(GRID))))
THRESH = [0.0, 0.2]


def add_combo(w, c, menu):
    """Add point-wise combination candidates to a prepared domain c (in place)."""
    m = c["m"]
    Dfull, H = {}, {}
    for a in menu:
        d = np.nonzero(w["p0"] != w["pa"][a])[0]
        F = np.full((m, len(GRID)), np.nan)
        F[d] = c["act"][a]["D"][NAME]
        Dfull[a] = F
        H[a] = patterns(w["y"], w["p0"], w["pa"][a]).astype(float)
    score = np.stack([np.nan_to_num(Dfull[a][:, I1], nan=-np.inf) for a in menu])  # menu x m
    best = score.argmax(0)
    bval = score.max(0)
    for t in THRESH:
        use = bval > t
        D = np.zeros((m, len(GRID)))
        h = np.zeros(m)
        for j, a in enumerate(menu):
            sel = use & (best == j)
            D[sel] = Dfull[a][sel]
            h[sel] = H[a][sel]
        c["act"][f"comb t={t}"] = dict(D={NAME: D[use]}, gain=float(h.sum() / m))
    return c


def decisions(c, names):
    res = []
    for gi in range(len(GRID)):
        s = {a: float(c["act"][a]["D"][NAME][:, gi].sum() / c["m"]) for a in names}
        a = max(s, key=s.get)
        res.append((s[a] > 0, c["act"][a]["gain"] if s[a] > 0 else 0.0))
    return res


def run_split(R, C, T, menu):
    model = i2.fit_pattern_model(R, menu)
    laws = {"consensus": fe.LocalLaw(R, menu, "consensus")}
    pr = [fe.prep(w, menu, model, laws, len(R)) for w in R]
    pc = [add_combo(w, fe.prep(w, menu, model, laws, len(R)), menu) for w in C]
    pt = [add_combo(w, fe.prep(w, menu, model, laws, len(R)), menu) for w in T]
    rules = {"CAG-blend": list(menu)}
    for t in THRESH:
        rules[f"CAG-blend + comb t={t}"] = list(menu) + [f"comb t={t}"]
        rules[f"comb only t={t}"] = [f"comb t={t}"]
    out = {"_groups": [sc.true_group(w) for w in T]}
    for nm, names in rules.items():
        g = me.conformal_tau(np.array([bl.sup_score(decisions(c, names)) for c in pc]), ALPHA)
        out[nm] = [bl.apply_rule(decisions(c, names), g) for c in pt]
    X = np.array([c["feats"][a] for c in pr for a in menu])
    y = np.array([c["act"][a]["gain"] for c in pr for a in menu])
    ch = hh.cv_choice(X, y, np.repeat(np.arange(len(pr)), len(menu)))
    reg = hh.VARIANTS[ch]().fit(X, y)

    def pick(c):
        q = dict(zip(menu, reg.predict(np.array([c["feats"][a] for a in menu]))))
        a = max(q, key=q.get)
        return a, q[a]
    s = [v if c["act"][a]["gain"] <= 0 else -math.inf for c in pc for a, v in [pick(c)]]
    tau = me.conformal_tau(np.array(s), ALPHA)
    out["learned_cv"] = [(v > tau, c["act"][a]["gain"] if v > tau else 0.0) for c in pt for a, v in [pick(c)]]
    out["oracle single"] = [(b > 0, max(0.0, b)) for b in [max(c["act"][a]["gain"] for a in menu) for c in pt]]
    out["oracle comb t=0"] = [(c["act"]["comb t=0.0"]["gain"] > 0, max(0.0, c["act"]["comb t=0.0"]["gain"]))
                              for c in pt]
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
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    jobs = [("seen", (s, n, i)) for s in hh.settings() for n in [20, 64, 160] for i in range(reps)]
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
        ref = np.array([100 * np.mean([g for _, g in r["learned_cv"]]) for r in runs])
        for k in keys:
            d = np.array([100 * np.mean([x for _, x in r[k]]) for r in runs]) - ref
            report[bk][k]["dgain_vs_learned"] = [float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))]
        print(bk, json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2)) for k, v in report[bk].items()}),
              flush=True)
    json.dump(report, open(ROOT / "results" / "point_combo.json", "w"), indent=1)


if __name__ == "__main__":
    main()

"""Distributionally robust calibration of Gamma. alpha = 0.1.

Split conformal calibration needs the test domain to be exchangeable with the
calibration domains. Following Cauchois et al. (2024, "Robust validation"),
we instead require only that the law of the test domain's score lies in a
KL ball of radius rho around the calibration law. The worst-case coverage of a
level-beta quantile over that ball is
    g_rho(beta) = inf{ z in [0, beta] : KL_Bernoulli(z || beta) <= rho },
so calibrating at level beta(rho) = inf{beta : g_rho(beta) >= 1 - alpha}
keeps the harmful-deployment probability below alpha for every such test law.
rho = 0 is the usual rule.

Rules: CAG-blend (K = 16) and the CV-tuned learned selector with a conformal
threshold, both calibrated at the robust level. Protocols: seen (N = 64, 160),
held-out corruption or family, and the six shift scenarios of strata_calib.py
(calibration on the source side only).
Usage: python robust_conformal.py [reps]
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

ALPHA = 0.1
RHOS = [0.0, 0.02, 0.05, 0.1, 0.2]
NAME = "CAG-blend K=16"
fe.SCORES = {NAME: fe.SCORES[NAME]}


def kl_bern(z, b):
    z = min(max(z, 1e-12), 1 - 1e-12)
    b = min(max(b, 1e-12), 1 - 1e-12)
    return z * math.log(z / b) + (1 - z) * math.log((1 - z) / (1 - b))


def g_rho(beta, rho):
    if rho == 0:
        return beta
    lo, hi = 0.0, beta
    if kl_bern(0.0, beta) <= rho:
        return 0.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if kl_bern(mid, beta) <= rho:
            hi = mid
        else:
            lo = mid
    return hi


def robust_level(alpha, rho):
    """Smallest beta with g_rho(beta) >= 1 - alpha (beta = 1 if none)."""
    if rho == 0:
        return 1 - alpha
    if g_rho(1 - 1e-12, rho) < 1 - alpha:
        return 1.0
    lo, hi = 1 - alpha, 1 - 1e-12
    for _ in range(60):
        mid = (lo + hi) / 2
        if g_rho(mid, rho) >= 1 - alpha:
            hi = mid
        else:
            lo = mid
    return hi


LEVELS = {rho: robust_level(ALPHA, rho) for rho in RHOS}


def run_split(R, C, T, menu):
    model = i2.fit_pattern_model(R, menu)
    laws = {"consensus": fe.LocalLaw(R, menu, "consensus")}
    pr = [fe.prep(w, menu, model, laws, len(R)) for w in R]
    pc = [fe.prep(w, menu, model, laws, len(R)) for w in C]
    pt = [fe.prep(w, menu, model, laws, len(R)) for w in T]
    X = np.array([c["feats"][a] for c in pr for a in menu])
    y = np.array([c["act"][a]["gain"] for c in pr for a in menu])
    ch = hh.cv_choice(X, y, np.repeat(np.arange(len(pr)), len(menu)))
    reg = hh.VARIANTS[ch]().fit(X, y)

    def pick(c):
        q = dict(zip(menu, reg.predict(np.array([c["feats"][a] for a in menu]))))
        a = max(q, key=q.get)
        return a, q[a]
    s_cag = np.array([bl.sup_score(bl.decisions(c, NAME)) for c in pc])
    s_l = np.array([v if c["act"][a]["gain"] <= 0 else -math.inf for c in pc for a, v in [pick(c)]])
    out = {"_groups": [sc.true_group(w) for w in T]}
    for rho, beta in LEVELS.items():
        g = me.conformal_tau(s_cag, 1 - beta)
        out[f"CAG-blend rho={rho}"] = [bl.apply_rule(bl.decisions(c, NAME), g) for c in pt]
        tau = me.conformal_tau(s_l, 1 - beta)
        out[f"learned rho={rho}"] = [(v > tau, c["act"][a]["gain"] if v > tau else 0.0)
                                     for c in pt for a, v in [pick(c)]]
    best = [max(v["gain"] for v in c["act"].values()) for c in pt]
    out["oracle"] = [(b > 0, max(0.0, b)) for b in best]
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
    if kind == "heldout":
        setting, gi, i = args
        src, menu = hh.settings()[setting]
        W = hh.load()[src]
        _, is_test = hh.heldout_groups(setting)[gi]
        others = [w for w in W if not is_test(w)]
        T = [w for w in W if is_test(w)]
        p = np.random.default_rng([gi, i, 29]).permutation(len(others))
        return j, run_split([others[k] for k in p[:len(others) // 2]],
                            [others[k] for k in p[len(others) // 2:]], T, menu)
    name, i = args
    src, is_src, is_tgt = sc.SHIFTS[name]
    W = hh.load()[src]
    menu = sc.st.menu_of(name)
    R, C, T = sc.split_source(W, is_src, is_tgt, 0.0,
                              np.random.default_rng([zlib.crc32(name.encode()), 0, i]))
    return j, run_split(R, C, T, menu)


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    jobs = [("seen", (s, n, i)) for s in hh.settings() for n in [64, 160] for i in range(reps)]
    jobs += [("heldout", (s, gi, 0)) for s in hh.settings() for gi in range(len(hh.heldout_groups(s)))]
    jobs += [("shift", (name, i)) for name in sc.SHIFTS for i in range(5)]
    with Pool(int(os.environ.get("WORKERS", os.cpu_count()))) as pool:
        res = pool.map(job, jobs, chunksize=1)
    buckets = defaultdict(list)
    for (kind, args), r in res:
        bk = {"seen": lambda: f"{args[0]}|seen|N={args[1]}", "heldout": lambda: f"{args[0]}|heldout",
              "shift": lambda: f"shift|{args[0]}"}[kind]()
        buckets[bk].append(r)
    report = {"_reps": reps, "_levels": {str(k): v for k, v in LEVELS.items()}}
    for bk, runs in buckets.items():
        keys = [k for k in runs[0] if not k.startswith("_")]
        report[bk] = {k: sc.summarise(runs, k) for k in keys}
        print(bk, json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2)) for k, v in report[bk].items()}),
              flush=True)
    json.dump(report, open(ROOT / "results" / "robust_conformal.json", "w"), indent=1)


if __name__ == "__main__":
    main()

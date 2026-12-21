"""Support-aware deployment: refuse (or fall back to a more conservative rule)
when a test domain lies outside the region covered by the calibration domains.

Domain features z (standardised on the calibration domains): log batch size,
entropy of the f0 and mean f_a prediction marginals, mean f0 confidence, mean
flip rate. The out-of-support score of a domain is its distance to the nearest
calibration domain; the threshold is the (1 - beta) quantile of the
leave-one-out nearest-neighbour distances among calibration domains, so under
exchangeability a test domain is flagged with probability about beta.

Rules (alpha = 0.1, Gamma calibrated on all calibration domains as before):
    X                 base rule: CAG strata, CAG-blend (K = 16), learned selector (rf)
    X | abstain b     keep f0 on flagged domains, beta = b
    blend | fallback b    use the CAG strata decision on flagged domains
Flagging only removes deployments, so a valid base rule stays valid.
Usage: python support_check.py [reps]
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
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
import blend as bl  # noqa: E402
import gridsup as im  # noqa: E402
import context_model as i2  # noqa: E402
import meta_eval as me  # noqa: E402
import head_to_head as hh  # noqa: E402
import strata_calib as sc  # noqa: E402
import local_reference as lr  # noqa: E402

ALPHA = 0.1
BETAS = [0.05, 0.1, 0.2]


def ood_flags(C, T, menu, beta):
    Zc = np.array([lr.feats(w, menu) for w in C])
    mu, sd = Zc.mean(0), Zc.std(0) + 1e-9
    Zc = (Zc - mu) / sd
    Zt = (np.array([lr.feats(w, menu) for w in T]) - mu) / sd
    Dcc = np.sqrt(((Zc[:, None] - Zc[None]) ** 2).sum(-1))
    np.fill_diagonal(Dcc, np.inf)
    loo = np.sort(Dcc.min(1))
    k = math.ceil((len(loo) + 1) * (1 - beta))
    thr = loo[k - 1] if k <= len(loo) else np.inf
    dt = np.sqrt(((Zt[:, None] - Zc[None]) ** 2).sum(-1)).min(1)
    return dt > thr


def run_split(R, C, T, menu):
    refs = {a: me.ref_counts(R, menu, a, "consensus") for a in menu}
    pooled = im.pooled_of(refs)
    model = i2.fit_pattern_model(R, menu)
    nr = len(R)
    lams = {"strata": 0.0, "blend": nr / (nr + 16)}
    pc = [bl.prep(w, menu, model, refs, pooled, lams) for w in C]
    pt = [bl.prep(w, menu, model, refs, pooled, lams) for w in T]
    base = {}
    for name in lams:
        g_hat = me.conformal_tau(np.array([bl.sup_score(bl.decisions(c, name)) for c in pc]), ALPHA)
        base[name] = [bl.apply_rule(bl.decisions(c, name), g_hat) for c in pt]
    pr = [bl.prep(w, menu, model, refs, pooled, {"strata": 0.0}) for w in R]
    X = np.array([c["feats"][a] for c in pr for a in menu])
    y = np.array([c["act"][a]["gain"] for c in pr for a in menu])
    rf = RandomForestRegressor(200, min_samples_leaf=3, random_state=0, n_jobs=1).fit(X, y)

    def pick(c):
        q = dict(zip(menu, rf.predict(np.array([c["feats"][a] for a in menu]))))
        a = max(q, key=q.get)
        return a, q[a]
    s = [v if c["act"][a]["gain"] <= 0 else -math.inf for c in pc for a, v in [pick(c)]]
    tau = me.conformal_tau(np.array(s), ALPHA)
    base["learned"] = [(v > tau, c["act"][a]["gain"] if v > tau else 0.0) for c in pt for a, v in [pick(c)]]
    out = {"_groups": [sc.true_group(w) for w in T]}
    out.update(base)
    for b in BETAS:
        f = ood_flags(C, T, menu, b)
        out[f"_flag {b}"] = float(f.mean())
        for name in ["strata", "blend", "learned"]:
            out[f"{name} | abstain {b}"] = [(False, 0.0) if fl else o for fl, o in zip(f, base[name])]
        out[f"blend | fallback {b}"] = [s_ if fl else o for fl, o, s_ in zip(f, base["blend"], base["strata"])]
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
        return j, run_split(lab[:n // 2], lab[n // 2:], T, menu)
    if kind == "heldout":
        setting, gi, i = args
        src, menu = hh.settings()[setting]
        W = hh.load()[src]
        gname, is_test = hh.heldout_groups(setting)[gi]
        others = [w for w in W if not is_test(w)]
        T = [w for w in W if is_test(w)]
        p = np.random.default_rng([gi, i, 29]).permutation(len(others))
        r = run_split([others[k] for k in p[:len(others) // 2]], [others[k] for k in p[len(others) // 2:]], T, menu)
        r["_hgroup"] = gname
        return j, r
    name, frac, i = args
    src, is_src, is_tgt = sc.SHIFTS[name]
    W = hh.load()[src]
    rng = np.random.default_rng([zlib.crc32(name.encode()), int(frac * 100), i])
    R, C, T = sc.split_source(W, is_src, is_tgt, frac, rng)
    return j, run_split(R, C, T, sc.st.menu_of(name))


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    jobs = [("seen", (s, n, i)) for s in hh.settings() for n in [64, 160] for i in range(reps)]
    jobs += [("heldout", (s, gi, i)) for s in hh.settings() for gi in range(len(hh.heldout_groups(s)))
             for i in range(2)]
    jobs += [("shift", (name, 0.0, i)) for name in sc.SHIFTS for i in range(5)]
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
        report[bk]["_flag_rate"] = {str(b): float(np.mean([r[f"_flag {b}"] for r in runs])) for b in BETAS}
        print(bk, json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2))
                              for k, v in report[bk].items() if not k.startswith("_")}), flush=True)
    json.dump(report, open(ROOT / "results" / "support_check.json", "w"), indent=1)


if __name__ == "__main__":
    main()

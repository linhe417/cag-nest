"""Few-label baselines against veto-aware CAG, on identical splits. alpha = 0.1.

Each rule may spend up to k target labels per test domain, k in {10, 20}.
    select-uniform k      label k points drawn uniformly from the batch; estimate
                          the gain of every update on them; deploy the best if
                          its estimate is > 0 (plug-in)
    select-flips k        label k points drawn uniformly from the union of the
                          flip sets of all updates; gain estimate of update a is
                          |U| / m times the mean of h_a on the sample; deploy the
                          best if > 0 (plug-in)
    select-flips conf k   the same score with a conformal threshold: the
                          labelling is simulated on the calibration domains and
                          the threshold is the conformal quantile of the scores of
                          harmful choices (valid under exchangeability)
    learned + veto k      learned selector (random forest, conformal) with the
                          label veto of veto_cal.py
    CAG-blend veto k, veto-cal k   from veto_cal.py
Labels spent per domain are reported for every rule.
Usage: python few_label_baselines.py [reps]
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
from cag import patterns  # noqa: E402

ALPHA = 0.1
KS = [10, 20]
NAME = "CAG-blend K=16"
fe.SCORES = {NAME: fe.SCORES[NAME]}


def label_scores(w, menu, k, rng, mode):
    """Estimated gain of every update from k labels; returns (scores, labels used)."""
    H = {a: patterns(w["y"], w["p0"], w["pa"][a]) for a in menu}
    m = len(w["y"])
    if mode == "uniform":
        pick = rng.choice(m, size=min(k, m), replace=False)
        return {a: float(H[a][pick].mean()) for a in menu}, len(pick)
    U = np.nonzero(np.any([w["p0"] != w["pa"][a] for a in menu], axis=0))[0]
    if len(U) == 0:
        return {a: 0.0 for a in menu}, 0
    pick = U if len(U) <= k else rng.choice(U, size=k, replace=False)
    return {a: len(U) / m * float(H[a][pick].mean()) for a in menu}, len(pick)


def choose(scores):
    a = max(scores, key=scores.get)
    return a, scores[a]


def run_split(R, C, T, menu, seed):
    rng = np.random.default_rng(seed)
    model = i2.fit_pattern_model(R, menu)
    laws = {"consensus": fe.LocalLaw(R, menu, "consensus")}
    pc = [fe.prep(w, menu, model, laws, len(R)) for w in C]
    pt = [fe.prep(w, menu, model, laws, len(R)) for w in T]
    out = {"_groups": [sc.true_group(w) for w in T], "_labels": {}}

    def put(key, res, lab):
        out[key] = res
        out["_labels"][key] = float(np.mean(lab))

    g = me.conformal_tau(np.array([vc.sup(vc.decisions_veto(c, NAME, None)) for c in pc]), ALPHA)
    base = [vc.apply(vc.decisions_veto(c, NAME, None), g) for c in pt]
    put("CAG-blend", [(d, x) for d, x, _ in base], [0] * len(T))
    # learned selector (rf), conformal threshold
    pr = [fe.prep(w, menu, model, laws, len(R)) for w in R]
    X = np.array([c["feats"][a] for c in pr for a in menu])
    y = np.array([c["act"][a]["gain"] for c in pr for a in menu])
    reg = hh.VARIANTS["rf"]().fit(X, y)

    def pick(c):
        q = dict(zip(menu, reg.predict(np.array([c["feats"][a] for a in menu]))))
        return choose(q)
    s = [v if c["act"][a]["gain"] <= 0 else -math.inf for c in pc for a, v in [pick(c)]]
    tau = me.conformal_tau(np.array(s), ALPHA)
    learned = [(v > tau, a) for c in pt for a, v in [pick(c)]]
    put("learned", [(d, c["act"][a]["gain"] if d else 0.0) for (d, a), c in zip(learned, pt)], [0] * len(T))
    for k in KS:
        okc = [vc.veto_ok(w, menu, k, rng) for w in C]
        okt = [vc.veto_ok(w, menu, k, rng) for w in T]
        res, lab = [], []
        for (d, x, a), ok in zip(base, okt):
            keep = d and ok[a][0]
            res.append((keep, x if keep else 0.0))
            lab.append(ok[a][1] if d else 0)
        put(f"CAG-blend veto k={k}", res, lab)
        gv = me.conformal_tau(np.array([vc.sup(vc.decisions_veto(c, NAME, ok)) for c, ok in zip(pc, okc)]), ALPHA)
        res, lab = [], []
        for c, ok in zip(pt, okt):
            d0 = vc.apply(vc.decisions_veto(c, NAME, None), gv)
            d, x, _ = vc.apply(vc.decisions_veto(c, NAME, ok), gv)
            res.append((d, x))
            lab.append(ok[d0[2]][1] if d0[0] else 0)
        put(f"CAG-blend veto-cal k={k}", res, lab)
        res, lab = [], []
        for (d, a), c, ok in zip(learned, pt, okt):
            keep = d and ok[a][0]
            res.append((keep, c["act"][a]["gain"] if keep else 0.0))
            lab.append(ok[a][1] if d else 0)
        put(f"learned + veto k={k}", res, lab)
        for mode in ["uniform", "flips"]:
            res, lab = [], []
            for w, c in zip(T, pt):
                sc_, n = label_scores(w, menu, k, rng, mode)
                a, v = choose(sc_)
                res.append((v > 0, c["act"][a]["gain"] if v > 0 else 0.0))
                lab.append(n)
            put(f"select-{mode} k={k}", res, lab)
        cal = []
        for w, c in zip(C, pc):
            a, v = choose(label_scores(w, menu, k, rng, "flips")[0])
            cal.append(v if c["act"][a]["gain"] <= 0 else -math.inf)
        t = me.conformal_tau(np.array(cal), ALPHA)
        res, lab = [], []
        for w, c in zip(T, pt):
            sc_, n = label_scores(w, menu, k, rng, "flips")
            a, v = choose(sc_)
            res.append((v > t, c["act"][a]["gain"] if v > t else 0.0))
            lab.append(n)
        put(f"select-flips conf k={k}", res, lab)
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
        return j, run_split(lab[:n // 2], lab[n // 2:], T, menu, [n, i, 11])
    if kind == "heldout":
        setting, gi, i = args
        src, menu = hh.settings()[setting]
        W = hh.load()[src]
        gname, is_test = hh.heldout_groups(setting)[gi]
        others = [w for w in W if not is_test(w)]
        T = [w for w in W if is_test(w)]
        p = np.random.default_rng([gi, i, 29]).permutation(len(others))
        r = run_split([others[k] for k in p[:len(others) // 2]], [others[k] for k in p[len(others) // 2:]], T,
                      menu, [gi, i, 11])
        r["_hgroup"] = gname
        return j, r
    name, i = args
    src, is_src, is_tgt = sc.SHIFTS[name]
    W = hh.load()[src]
    rng = np.random.default_rng([zlib.crc32(name.encode()), 0, i])
    R, C, T = sc.split_source(W, is_src, is_tgt, 0.0, rng)
    return j, run_split(R, C, T, sc.st.menu_of(name), [zlib.crc32(name.encode()), i, 11])


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    jobs = [("seen", (s, n, i)) for s in hh.settings() for n in [64, 160] for i in range(reps)]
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
    json.dump(report, open(ROOT / "results" / "few_label_baselines.json", "w"), indent=1)


if __name__ == "__main__":
    main()

"""Support check with richer label-free domain features. alpha = 0.1, beta = 0.1.

basic   the five features of support_check.py
rich    basic + for every update a: flip rate, change in prediction-marginal
        entropy, change in mean confidence, agreement of the other updates on
        the flip set; + the histogram of f0 confidence in 4 bins
Rules on identical splits: CAG strata kNN10 and CAG-blend K=16, each as is,
with abstention under each feature set, and CAG-blend with fallback to
CAG strata kNN10 under each feature set.
Usage: python support_rich.py [reps]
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
import local_reference as lr  # noqa: E402
import frozen_eval as fe  # noqa: E402

ALPHA = 0.1
BETA = 0.1
NAMES = ["CAG strata kNN10", "CAG-blend K=16"]
fe.SCORES = {k: fe.SCORES[k] for k in NAMES}


def rich(w, menu):
    out = list(lr.feats(w, menu))
    h0, c0 = sc.marg_entropy(w["p0"]), float(w["c0"].mean())
    for a in menu:
        d = w["p0"] != w["pa"][a]
        others = [b for b in menu if b != a]
        agree = sum((w["pa"][b] == w["pa"][a]).astype(float) for b in others) / len(others)
        out += [float(d.mean()), sc.marg_entropy(w["pa"][a]) - h0, float(w["ca"][a].mean()) - c0,
                float(agree[d].mean()) if d.any() else 1.0]
    out += list(np.histogram(w["c0"], bins=[0, 0.5, 0.7, 0.9, 1.01])[0] / len(w["c0"]))
    return np.array(out)


def flags(C, T, menu, fn):
    Zc = np.array([fn(w, menu) for w in C])
    mu, sd = Zc.mean(0), Zc.std(0) + 1e-9
    Zc = (Zc - mu) / sd
    Zt = (np.array([fn(w, menu) for w in T]) - mu) / sd
    D = np.sqrt(((Zc[:, None] - Zc[None]) ** 2).sum(-1))
    np.fill_diagonal(D, np.inf)
    loo = np.sort(D.min(1))
    k = math.ceil((len(loo) + 1) * (1 - BETA))
    thr = loo[k - 1] if k <= len(loo) else np.inf
    return np.sqrt(((Zt[:, None] - Zc[None]) ** 2).sum(-1)).min(1) > thr


def run_split(R, C, T, menu):
    model = i2.fit_pattern_model(R, menu)
    laws = {"consensus": fe.LocalLaw(R, menu, "consensus")}
    pc = [fe.prep(w, menu, model, laws, len(R)) for w in C]
    pt = [fe.prep(w, menu, model, laws, len(R)) for w in T]
    out = {"_groups": [sc.true_group(w) for w in T]}
    for name in NAMES:
        g = me.conformal_tau(np.array([bl.sup_score(bl.decisions(c, name)) for c in pc]), ALPHA)
        out[name] = [bl.apply_rule(bl.decisions(c, name), g) for c in pt]
    for fname, fn in [("basic", lambda w, m: lr.feats(w, m)), ("rich", rich)]:
        f = flags(C, T, menu, fn)
        out[f"_flag {fname}"] = float(f.mean())
        for name in NAMES:
            out[f"{name} | abstain {fname}"] = [(False, 0.0) if x else o for x, o in zip(f, out[name])]
        out[f"blend | fallback kNN {fname}"] = [k if x else o for x, o, k in
                                                zip(f, out["CAG-blend K=16"], out["CAG strata kNN10"])]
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
    name, i = args
    src, is_src, is_tgt = sc.SHIFTS[name]
    W = hh.load()[src]
    rng = np.random.default_rng([zlib.crc32(name.encode()), 0, i])
    R, C, T = sc.split_source(W, is_src, is_tgt, 0.0, rng)
    return j, run_split(R, C, T, sc.st.menu_of(name))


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
        report[bk]["_flag"] = {f: float(np.mean([r[f"_flag {f}"] for r in runs])) for f in ["basic", "rich"]}
        print(bk, json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2))
                              for k, v in report[bk].items() if not k.startswith("_")}), flush=True)
    json.dump(report, open(ROOT / "results" / "support_rich.json", "w"), indent=1)


if __name__ == "__main__":
    main()

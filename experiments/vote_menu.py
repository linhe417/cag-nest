"""Add the majority vote of the candidate updates to the menu. alpha = 0.1.

The vote predicts, per point, the label chosen by most updates (ties broken
in menu order); its confidence is the fraction of updates that agree with it.
CAG strata, CAG-blend (K = 16) and the learned selector are run with the
original menu and with the menu plus the vote, on identical splits.
Usage: python vote_menu.py [reps]
"""
import json
import os
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
import head_to_head as hh  # noqa: E402
import strata_calib as sc  # noqa: E402
import support_check as sp  # noqa: E402


def with_vote(w, menu):
    P = np.stack([w["pa"][a] for a in menu])
    k = max(10, int(P.max()) + 1)
    counts = np.zeros((k, P.shape[1]), int)
    for row in P:
        np.add.at(counts, (row, np.arange(P.shape[1])), 1)
    vote = P[0].copy()
    best = counts[vote, np.arange(P.shape[1])]
    for row in P[1:]:
        c = counts[row, np.arange(P.shape[1])]
        better = c > best
        vote[better], best[better] = row[better], c[better]
    v = dict(w)
    v["pa"] = dict(w["pa"])
    v["ca"] = dict(w["ca"])
    v["pa"]["vote"] = vote
    v["ca"]["vote"] = best / len(menu)
    return v


def job(j):
    kind, args = j
    if kind == "seen":
        setting, n, i = args
        src, menu = hh.settings()[setting]
        W = hh.load()[src]
        p = np.random.default_rng([n, i, 17]).permutation(len(W))
        lab, T = [W[k] for k in p[:n]], [W[k] for k in p[n:]]
        R, C = lab[:n // 2], lab[n // 2:]
    else:
        setting, gi, i = args
        src, menu = hh.settings()[setting]
        W = hh.load()[src]
        gname, is_test = hh.heldout_groups(setting)[gi]
        others = [w for w in W if not is_test(w)]
        T = [w for w in W if is_test(w)]
        p = np.random.default_rng([gi, i, 29]).permutation(len(others))
        R, C = [others[k] for k in p[:len(others) // 2]], [others[k] for k in p[len(others) // 2:]]
    out = {}
    base = sp.run_split(R, C, T, menu)
    vm = menu + ["vote"]
    aug = sp.run_split([with_vote(w, menu) for w in R], [with_vote(w, menu) for w in C],
                       [with_vote(w, menu) for w in T], vm)
    out["_groups"] = base["_groups"]
    for k in ["strata", "blend", "learned", "oracle"]:
        out[f"menu | {k}"] = base[k]
        out[f"menu+vote | {k}"] = aug[k]
    if kind == "heldout":
        out["_hgroup"] = gname
    return j, out


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 8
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
        print(bk, json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2)) for k, v in report[bk].items()}),
              flush=True)
    json.dump(report, open(ROOT / "results" / "vote_menu.json", "w"), indent=1)


if __name__ == "__main__":
    main()

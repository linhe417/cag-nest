"""PORTAL-style paired admission against CAG-based few-label rules. alpha = 0.1.

PORTAL (Zhang et al., 2026) labels a few points per batch, chosen where the
candidates disagree, and deploys a challenger only if it makes fewer errors
than the incumbent on the labelled points; ties keep the incumbent, and with
several challengers admission is empirical risk minimisation on those labels.
Implemented here with the label scores available in our caches (predicted
classes only):
    PORTAL disagree-first k  rank points by the number of distinct labels
                             among f0 and all candidates (random tie-break),
                             label the top k
    PORTAL uniform k         label k points drawn uniformly from the batch
Budgets k in {3, 12, 20} (3 is PORTAL's default per batch, 12 its cap).
Compared on the same splits with CAG-blend (zero labels), CAG-blend + veto,
and certify-then-choose with and without the model-assisted lower bound
(hybrid_select.py, hybrid_ppi.py). The Bayesian query allocation and
stopping rule of PORTAL are not reproduced.
Usage: python portal_compare.py [reps]
"""
import json
import os
import sys
import zlib
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
import context_model as i2  # noqa: E402
import meta_eval as me  # noqa: E402
import head_to_head as hh  # noqa: E402
import strata_calib as sc  # noqa: E402
import frozen_eval as fe  # noqa: E402
import veto_cal as vc  # noqa: E402
import hybrid_select as hs  # noqa: E402
import hybrid_ppi as hp  # noqa: E402
from cag import patterns  # noqa: E402

ALPHA = 0.1
KS = [3, 12, 20]
NAME = hs.NAME
I1 = hs.I1


def portal(w, c, menu, k, order):
    pick = order[:k]
    if not len(pick):
        return False, 0.0, 0
    y = w["y"][pick]
    err0 = int((w["p0"][pick] != y).sum())
    errs = {a: int((w["pa"][a][pick] != y).sum()) for a in menu}
    a = min(errs, key=errs.get)
    if errs[a] < err0:
        return True, c["act"][a]["gain"], len(pick)
    return False, 0.0, len(pick)


def orders(w, menu, seed):
    rng = np.random.default_rng(seed)
    m = len(w["y"])
    P = np.stack([w["p0"]] + [w["pa"][a] for a in menu])
    distinct = np.array([len(set(P[:, i])) for i in range(m)])
    tie = rng.random(m)
    dis = np.lexsort((tie, -distinct))
    return {"disagree-first": dis, "uniform": rng.permutation(m)}


def run_split(R, C, T, menu, seed):
    model = i2.fit_pattern_model(R, menu)
    laws = {"consensus": fe.LocalLaw(R, menu, "consensus")}
    pc = [fe.prep(w, menu, model, laws, len(R)) for w in C]
    pt = [fe.prep(w, menu, model, laws, len(R)) for w in T]
    Lt = [hs.lcb_table(c) for c in pt]
    ot = [hs.label_sample(w, menu, 0, [seed, 2, i]) for i, w in enumerate(T)]
    po = [orders(w, menu, [seed, 4, i]) for i, w in enumerate(T)]
    out = {"_groups": [sc.true_group(w) for w in T], "_labels": {}}

    def put(key, res):
        out[key] = [(d, x) for d, x, _ in res]
        out["_labels"][key] = float(np.mean([n for _, _, n in res]))

    g = me.conformal_tau(np.array([vc.sup(vc.decisions_veto(c, NAME, None)) for c in pc]), ALPHA)
    base = [vc.apply(vc.decisions_veto(c, NAME, None), g) for c in pt]
    put("CAG-blend", [(d, x, 0) for d, x, _ in base])
    rng = np.random.default_rng([seed, 3])
    for k in KS:
        okt = [vc.veto_ok(w, menu, k, rng) for w in T]
        put(f"CAG-blend veto k={k}", [(d and ok[a][0], x if d and ok[a][0] else 0.0, ok[a][1] if d else 0)
                                      for (d, x, a), ok in zip(base, okt)])
        put(f"certify+choose k={k}", [hs.hybrid_choice(w, c, L, I1, o, k) for w, c, L, o in zip(T, pt, Lt, ot)])
        put(f"certify+choose lcb k={k}", [hp.ppi_choice(w, c, L, I1, o, k, "lcb")
                                          for w, c, L, o in zip(T, pt, Lt, ot)])
        for kind in ["disagree-first", "uniform"]:
            put(f"PORTAL {kind} k={k}", [portal(w, c, menu, k, o[kind]) for w, c, o in zip(T, pt, po)])
    best = [max(v["gain"] for v in c["act"].values()) for c in pt]
    out["oracle"] = [(b > 0, max(0.0, b)) for b in best]
    return out


hs.run_split = run_split
job = hs.job


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    jobs = [("seen", (s, n, i)) for s in hh.settings() for n in [64, 160] for i in range(reps)]
    jobs += [("heldout", (s, gi, i)) for s in hh.settings() for gi in range(len(hh.heldout_groups(s)))
             for i in range(2)]
    jobs += [("shift", (name, 0.0, i)) for name in sc.SHIFTS for i in range(4)]
    with Pool(int(os.environ.get("WORKERS", os.cpu_count()))) as pool:
        res = pool.map(job, jobs, chunksize=1)
    buckets = defaultdict(list)
    for (kind, args), r in res:
        bk = {"seen": lambda: f"{args[0]}|seen|N={args[1]}", "heldout": lambda: f"{args[0]}|heldout",
              "shift": lambda: f"shift|{args[0]}"}[kind]()
        buckets[bk].append(r)
    report = {"_reps": reps}
    for bk, runs in buckets.items():
        keys = [k for k in runs[0] if not k.startswith("_")]
        report[bk] = {k: sc.summarise(runs, k) for k in keys}
        report[bk]["_labels"] = {k: float(np.mean([r["_labels"][k] for r in runs])) for k in runs[0]["_labels"]}
        print(bk, json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2)) for k, v in report[bk].items()
                              if not k.startswith("_")}), flush=True)
    json.dump(report, open(ROOT / "results" / "portal_compare.json", "w"), indent=1)


if __name__ == "__main__":
    main()

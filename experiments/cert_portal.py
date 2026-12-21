"""Certified set + PORTAL-style queries and admission. alpha = 0.1.

S = {a : Gamma = 1 estimate of CAG-blend > 0}. If S is empty, keep f0 and
spend no labels. Otherwise label the k points with the most disagreement
among f0 and the members of S (only points where some member of S flips),
and deploy the member of S with the fewest errors on them if it makes fewer
errors than f0 (cert+PORTAL), or at least m fewer (cert+PORTAL margin m).
Compared on the same splits with plain PORTAL (disagreement first, all
candidates), certify-then-choose (hybrid_select.py) and CAG-blend.
Usage: python cert_portal.py [reps]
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
import context_model as i2  # noqa: E402
import meta_eval as me  # noqa: E402
import head_to_head as hh  # noqa: E402
import strata_calib as sc  # noqa: E402
import frozen_eval as fe  # noqa: E402
import veto_cal as vc  # noqa: E402
import hybrid_select as hs  # noqa: E402
import portal_compare as pc_  # noqa: E402

ALPHA = 0.1
KS = [3, 10, 20]
NAME = hs.NAME
I1 = hs.I1


def cert_portal(w, c, L, k, margin, seed):
    S = [a for a in L if L[a][I1] > 0]
    if not S:
        return False, 0.0, 0
    P = np.stack([w["p0"]] + [w["pa"][a] for a in S])
    flips = np.any(P[1:] != P[0], axis=0)
    idx = np.nonzero(flips)[0]
    if not len(idx):
        return False, 0.0, 0
    distinct = np.array([len(set(P[:, i])) for i in idx])
    tie = np.random.default_rng(seed).random(len(idx))
    pick = idx[np.lexsort((tie, -distinct))][:k]
    y = w["y"][pick]
    err0 = int((w["p0"][pick] != y).sum())
    errs = {a: int((w["pa"][a][pick] != y).sum()) for a in S}
    a = min(errs, key=errs.get)
    if errs[a] <= err0 - margin:
        return True, c["act"][a]["gain"], len(pick)
    return False, 0.0, len(pick)


def run_split(R, C, T, menu, seed):
    model = i2.fit_pattern_model(R, menu)
    laws = {"consensus": fe.LocalLaw(R, menu, "consensus")}
    pc = [fe.prep(w, menu, model, laws, len(R)) for w in C]
    pt = [fe.prep(w, menu, model, laws, len(R)) for w in T]
    Lt = [hs.lcb_table(c) for c in pt]
    ot = [hs.label_sample(w, menu, 0, [seed, 2, i]) for i, w in enumerate(T)]
    po = [pc_.orders(w, menu, [seed, 4, i]) for i, w in enumerate(T)]
    out = {"_groups": [sc.true_group(w) for w in T], "_labels": {}}

    def put(key, res):
        out[key] = [(d, x) for d, x, _ in res]
        out["_labels"][key] = float(np.mean([n for _, _, n in res]))

    g = me.conformal_tau(np.array([vc.sup(vc.decisions_veto(c, NAME, None)) for c in pc]), ALPHA)
    put("CAG-blend", [(d, x, 0) for d, x, _ in [vc.apply(vc.decisions_veto(c, NAME, None), g) for c in pt]])
    for k in KS:
        put(f"certify+choose k={k}", [hs.hybrid_choice(w, c, L, I1, o, k) for w, c, L, o in zip(T, pt, Lt, ot)])
        put(f"PORTAL k={k}", [pc_.portal(w, c, menu, k, o["disagree-first"]) for w, c, o in zip(T, pt, po)])
        for m in [1, 2]:
            nm = f"cert+PORTAL k={k}" if m == 1 else f"cert+PORTAL margin{m} k={k}"
            put(nm, [cert_portal(w, c, L, k, m, [seed, 5, i]) for i, (w, c, L) in enumerate(zip(T, pt, Lt))])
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
    json.dump(report, open(ROOT / "results" / "cert_portal.json", "w"), indent=1)


if __name__ == "__main__":
    main()

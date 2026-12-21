"""Certify, then choose with a learned gain model (cached splits of prep_cache.py + prep_aux.py).

Candidates are the whole updates and their gated versions (rules_mask.py).
At every Gamma the certified candidates are those with a positive discounted
bound; the rule deploys the certified candidate with the largest predicted
gain. The gain model is a gradient-boosted regressor fitted on the
out-of-fold reference domains only (features: discounted and raw bounds at
several Gamma, flip and keep rates, update identity), so the calibration
domains are untouched and the grid-sup conformal step keeps its guarantee.
"Fixed" variants choose one candidate per domain (by the discounted bound at
Gamma = 1 or by the gain model) and certify only that candidate, so the rule
is nested in Gamma. "oracle choice" (largest realised gain) is a diagnostic,
not a rule.
Usage: python rules_choose.py [setting-substring]
"""
import json
import math
import os
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
import blend as bl  # noqa: E402
import point_postgate as ppg  # noqa: E402
import prep_aux as pa  # noqa: E402
import prep_cache as pc  # noqa: E402
import rules_fast as rf  # noqa: E402
import rules_mask as rm  # noqa: E402

I1 = rf.I1
G = len(bl.GRID)
STEPS = [I1, min(I1 + 3, G - 1), min(I1 + 6, G - 1), min(I1 + 9, G - 1)]
KINDS = ["d>-0.1"]


def table(c, x, menu, kinds=KINDS, kappa=0.5):
    """Candidates of one domain: name -> (discounted bounds over the grid, features, realised gain)."""
    m = c["m"]
    cand = rm.candidates(c, x, menu, kinds, kappa)
    out = {}
    for k, (s, est, gain) in cand.items():
        a = k if isinstance(k, str) else k[0]
        D2 = c["act"][a]["D"][rm.V2]
        n = len(D2)
        full = D2.sum(0) / m if n else np.zeros(G)
        if isinstance(k, str):
            keep = np.ones(n, bool)
        else:
            keep = rm.masks(c, x, a, len(menu), [k[1]])[k[1]]
        d2 = D2[:, I1] if n else np.zeros(0)
        f = [s[i] for i in STEPS] + [full[i] for i in STEPS] + [
            n / m, keep.sum() / m, float(d2.mean()) if n else 0.0, float((d2 > 0).mean()) if n else 0.0,
            float(not isinstance(k, str))] + [float(a == b) for b in menu]
        out[k] = (s, np.array(f), gain)
    return out


def fit_gain_model(S, A, menu):
    X, y = [], []
    for c, x in zip(S["oof"], A["oof"]):
        for s, f, g in table(c, x, menu).values():
            X.append(f)
            y.append(g)
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                         random_state=0).fit(np.array(X), np.array(y))


def chooser(model, menu, how, fixed=False):
    def dec(cx):
        c, x = cx
        T = table(c, x, menu)
        keys = list(T)
        if how == "learned":
            score = dict(zip(keys, model.predict(np.array([T[k][1] for k in keys]))))
        elif how == "oracle":
            score = {k: T[k][2] for k in keys}
        else:
            score = None
        if fixed:
            k = max(keys, key=(lambda k: T[k][0][I1]) if score is None else score.get)
            return [(True, T[k][2]) if T[k][0][gi] > 0 else (False, 0.0) for gi in range(G)]
        res = []
        for gi in range(G):
            ok = [k for k in keys if T[k][0][gi] > 0]
            if not ok:
                res.append((False, 0.0))
                continue
            k = max(ok, key=(lambda k: T[k][0][gi]) if score is None else score.get)
            res.append((True, T[k][2]))
        return res
    return dec


def evaluate(key):
    S, A = pc.load(key), pa.load(key)
    menu = S["menu"]
    model = fit_gain_model(S, A, menu)
    pcx, ptx = list(zip(S["pc"], A["pc"])), list(zip(S["pt"], A["pt"]))
    out = {"single v1": rf.calibrated(lambda c: ppg.decisions(c, menu, rm.V1, None), S["pc"], S["pt"])}
    for how, name in [("bound", "loose (choose by bound)"), ("learned", "loose, learned choice"),
                      ("oracle", "loose, oracle choice (diagnostic)")]:
        out[name] = rf.calibrated(chooser(model, menu, how), pcx, ptx)
        out[name.replace("loose", "fixed")] = rf.calibrated(chooser(model, menu, how, fixed=True), pcx, ptx)
    return key, out


def main():
    sub = sys.argv[1] if len(sys.argv) > 1 else ""
    keys = [k for k in pc.keys() if sub in k and (pc.CACHE / f"{k}.aux").exists()]
    with Pool(int(os.environ.get("WORKERS", 4))) as pool:
        outs = pool.map(evaluate, keys, chunksize=1)
    buckets = defaultdict(list)
    for k, o in outs:
        buckets[pc.bucket(k)].append(o)
    report = {}
    for bk, runs in sorted(buckets.items()):
        ref = np.array([100 * np.mean([g for _, g in r["single v1"]]) for r in runs])
        report[bk] = {"_n": len(runs)}
        print(f"\n{bk} (n={len(runs)})")
        for k in runs[0]:
            s = rf.summarise(runs, k)
            d = np.array([100 * np.mean([g for _, g in r[k]]) for r in runs]) - ref
            s["diff"] = [float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else 0.0]
            report[bk][k] = s
            print(f"  {k:36s} {100 * s['harm']:5.1f} / {s['gain']:5.2f}  ({s['diff'][0]:+.2f} +- {s['diff'][1]:.2f})")
    json.dump(report, open(ROOT / "results" / f"rules_choose{'_' + sub if sub else ''}.json", "w"), indent=1)


if __name__ == "__main__":
    main()

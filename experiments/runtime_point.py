"""Wall-clock cost of the point-wise rules on a CIFAR-10-C batch of 1000 images with 4 updates, one CPU thread.

Measured: fitting the v2 deep point model on 100 reference domains (offline),
scoring one test domain (point features, class probabilities and the Delta^-
bounds on the 30-point grid for every update), and the nested decision
("choose once at Gamma = 1, then certify") given those bounds.
Usage: OMP_NUM_THREADS=1 python runtime_point.py
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
import blend as bl  # noqa: E402
import cifar10c as cf  # noqa: E402
import gridsup as im  # noqa: E402
import meta_eval as me  # noqa: E402
import rich_point as rp  # noqa: E402
from cag import patterns  # noqa: E402

I1 = int(np.argmin(np.abs(np.log(bl.GRID))))


def timeit(fn, reps):
    fn()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    return 1000 * (time.perf_counter() - t) / reps


def main():
    W = pickle.load(open(ROOT / "results" / "cifar10c_worlds.pkl", "rb"))
    menu = cf.MENU
    R, w = W[:100], W[150]
    refs = {a: me.ref_counts(R, menu, a, "consensus") for a in menu}
    pooled = im.pooled_of(refs)
    lam = len(R) / (len(R) + 16)
    t = time.perf_counter()
    model = rp.fit(R, menu, rp.feats_v2, True)
    fit_ms = 1000 * (time.perf_counter() - t)
    models = {"v2 deep": model}

    def score():
        out = {}
        for a in menu:
            d = w["p0"] != w["pa"][a]
            s = me.strata_for(w, menu, a, "consensus")[d]
            Ps = np.array([bl.strata_probs(refs[a].get(int(k), pooled[a])) for k in s])
            X, _ = rp.feats_v2(w, menu, a)
            m = models["v2 deep"]
            P = lam * m.predict_proba(X)[:, [list(m.classes_).index(k) for k in (-1, 0, 1)]] + (1 - lam) * Ps
            out[a] = np.stack([rp.i2.dlo_vec(P, g) for g in bl.GRID], 1)
        return out

    D = score()
    m = w["y"].size

    def decide():
        cand = {}
        for a in menu:
            full = D[a].sum(0) / m
            keep = D[a][:, I1] > -0.1
            cand[a] = full
            cand[(a, "gate")] = full + 0.5 * (D[a][keep].sum(0) / m - full)
        k = max(cand, key=lambda k: cand[k][I1])
        return [bool(cand[k][gi] > 0) for gi in range(len(bl.GRID))]

    res = {"offline: fit v2 deep point model, 100 domains (ms)": fit_ms,
           "score one domain: features, probabilities, bounds (ms)": timeit(score, 5),
           "nested decision given the bounds (ms)": timeit(decide, 50),
           "flip points in the domain": int(sum((w["p0"] != w["pa"][a]).sum() for a in menu))}
    for k, v in res.items():
        print(f"{k:58s} {v:10.1f}")
    json.dump(res, open(ROOT / "results" / "runtime_point.json", "w"), indent=1)


if __name__ == "__main__":
    main()

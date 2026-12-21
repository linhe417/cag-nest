"""Wall-clock cost of one deployment decision on a CIFAR-10-C batch of 1000
images with 4 candidate updates, single CPU thread.

Decision rules only use cached predictions; for scale, the cost of one
forward pass of ResNet-20 over the same 1000 images is also measured. A
method that needs M stochastic forward passes per model (as AETTA does with
dropout) costs about M times that per candidate.
Usage: OMP_NUM_THREADS=1 python runtime.py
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
import context_model as i2  # noqa: E402
import gridsup as im  # noqa: E402
import label_free_baselines as lf  # noqa: E402
import meta_eval as me  # noqa: E402
import cifar10c as cf  # noqa: E402
from cag import certify  # noqa: E402


def timeit(fn, reps):
    fn()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    return 1000 * (time.perf_counter() - t) / reps


def main():
    import torch
    torch.set_num_threads(1)
    W = pickle.load(open(ROOT / "results" / "cifar10c_worlds.pkl", "rb"))
    menu = cf.MENU
    R, T = W[:100], W[100:120]
    w = T[0]
    out = {}
    t = time.perf_counter()
    refs = {a: me.ref_counts(R, menu, a, "consensus") for a in menu}
    out["offline: reference counts (100 domains)"] = 1000 * (time.perf_counter() - t)
    t = time.perf_counter()
    model = i2.fit_pattern_model(R, menu)
    out["offline: fit CAG-model (100 domains)"] = 1000 * (time.perf_counter() - t)
    pooled = im.pooled_of(refs)
    preds = {a: w["pa"][a] for a in menu}
    confs = {a: w["ca"][a] for a in menu}
    lib_refs = {a: me.ref_counts(R, menu, a, "consensus") for a in menu}
    out["CAG decision at fixed Gamma"] = timeit(
        lambda: certify(w["p0"], w["c0"], preds, lib_refs, 1.0, 0.1, confs=confs), 50)
    out["CAG decision + robustness values"] = timeit(
        lambda: certify(w["p0"], w["c0"], preds, lib_refs, 1.0, 0.1, confs=confs, with_robustness=True), 10)
    nr = len(R)
    lams = {"b": nr / (nr + 16)}
    out["CAG-blend decision (30-point Gamma grid)"] = timeit(
        lambda: bl.decisions(bl.prep(w, menu, model, refs, pooled, lams), "b"), 10)
    from sklearn.ensemble import RandomForestRegressor
    X = np.array([me.evidence_features(v, menu, a) for v in R for a in menu])
    y = np.array([float((v["pa"][a] == v["y"]).mean() - (v["p0"] == v["y"]).mean()) for v in R for a in menu])
    rf = RandomForestRegressor(200, min_samples_leaf=3, random_state=0, n_jobs=1).fit(X, y)
    out["learned selector decision"] = timeit(
        lambda: rf.predict(np.array([me.evidence_features(w, menu, a) for a in menu])), 20)
    st = lf.ref_stats(R, menu)
    out["Dis2 finite critic / risk monitor scores"] = timeit(lambda: lf.add_scores({}, w, menu, st), 50)

    from resnet_cifar import resnet20
    net = resnet20(ROOT / "data" / "weights" / "cifar10_resnet20-4118986f.pt").eval()
    x = torch.randn(1000, 3, 32, 32)

    def fwd():
        with torch.no_grad():
            for i in range(0, 1000, 200):
                net(x[i:i + 200])
    out["one ResNet-20 forward pass, 1000 images"] = timeit(fwd, 3)
    out = {k: round(v, 2) for k, v in out.items()}
    for k, v in out.items():
        print(f"{v:10.2f} ms  {k}")
    json.dump(dict(ms=out, batch=1000, updates=len(menu), threads=1), open(ROOT / "results" / "runtime.json", "w"),
              indent=1)


if __name__ == "__main__":
    main()

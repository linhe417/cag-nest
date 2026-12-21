"""CIFAR-10-C experiment.

Worlds: 15 corruptions x 5 severities x {uniform, Dirichlet(0.4)} prior
x batch size {16, 128}, 1000 images each.
Updates: bn, tent (Adam 1e-3), tent_hi (2e-2), pl (5e-3), online, BN in
batch-statistics mode. Strata: consensus x 1{conf_a > 0.9}.
Protocols:
    heldout  test = worlds of one corruption; the other corruptions are split
             evenly into reference and calibration.
    seen     100 reference worlds; 300 random 130/70 calibration/test splits.
Data: data/cifar10c_download/CIFAR-10-C/*.npy
Weights: data/weights/cifar10_resnet20-4118986f.pt
Usage: python cifar10c.py build | eval
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import digits_c as dc  # noqa: E402
import meta_eval as me  # noqa: E402
from resnet_cifar import resnet20  # noqa: E402

DATA = ROOT / "data" / "cifar10c_download" / "CIFAR-10-C"
CACHE = ROOT / "results" / "cifar10c_worlds.pkl"
CORR = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
        "motion_blur", "zoom_blur", "snow", "frost", "fog", "brightness", "contrast",
        "elastic_transform", "pixelate", "jpeg_compression"]
MEAN = np.array([0.4914, 0.4822, 0.4465], np.float32)[:, None, None]
STD = np.array([0.2023, 0.1994, 0.2010], np.float32)[:, None, None]
N = 1000
MENU = ["bn", "tent", "tent_hi", "pl"]


def build():
    src = resnet20(ROOT / "data" / "weights" / "cifar10_resnet20-4118986f.pt")
    labels = np.load(DATA / "labels.npy")
    worlds, t = [], time.time()
    done = pickle.load(open(CACHE, "rb")) if CACHE.exists() else []
    keys = {(w["fams"][0], w["sev"], w["regime"], w["b"]) for w in done}
    worlds = list(done)
    for c in CORR:
        arr = np.load(DATA / f"{c}.npy", mmap_mode="r")
        for sev in range(5):
            for regime in ["uniform", "skewed"]:
                for b in [16, 128]:
                    if (c, sev, regime, b) in keys:
                        continue
                    rng = np.random.default_rng(abs(hash((c, sev, regime, b))) % 2**32)
                    ys = labels[sev * 10000:(sev + 1) * 10000]
                    idx = dc.resample_prior(len(ys), ys, regime, rng)[:N]
                    x = np.asarray(arr[sev * 10000 + idx])
                    x = ((x.transpose(0, 3, 1, 2) / 255.0 - MEAN) / STD).astype(np.float32)
                    y = ys[idx]
                    p0, c0 = dc.predict(src, x)
                    w = dict(fams=[c], sev=sev, regime=regime, b=b, y=y, p0=p0, c0=c0, pa={}, ca={})
                    for a in MENU:
                        w["pa"][a], w["ca"][a] = dc.run_action(src, x, a, b)
                    worlds.append(w)
                    print(f"[{len(worlds)}/300] {c} s{sev + 1} {regime} b{b} acc0={np.mean(p0 == y):.3f} "
                          + " ".join(f"{a}={dc.gain(w, a):+.3f}" for a in MENU)
                          + f" {time.time() - t:.0f}s", flush=True)
                    if len(worlds) % 10 == 0:
                        pickle.dump(worlds, open(CACHE, "wb"))
    pickle.dump(worlds, open(CACHE, "wb"))


def evaluate():
    worlds = pickle.load(open(CACHE, "rb"))
    rng = np.random.default_rng(0)
    report = {}
    # Protocol A: held-out corruption family
    for alpha in [0.05, 0.1, 0.2]:
        per = {}
        for c in CORR:
            others = [w for w in worlds if w["fams"][0] != c]
            test_w = [w for w in worlds if w["fams"][0] == c]
            perm = rng.permutation(len(others))
            R = [others[i] for i in perm[: len(others) // 2]]
            C = [others[i] for i in perm[len(others) // 2:]]
            refs = {a: me.ref_counts(R, MENU, a, "consensus") for a in MENU}
            cal = [me.world_cache(w, MENU, refs, "consensus") for w in C]
            tst = [me.world_cache(w, MENU, refs, "consensus") for w in test_w]
            per[c] = me.evaluate(cal, tst, alpha)
        report[f"heldout|alpha={alpha}"] = {
            "mean": {k: {m: float(np.nanmean([r[k][m] for r in per.values()])) for m in ["harm", "deploy", "gain"]}
                     for k in per[CORR[0]] if not k.startswith("_")},
            "per_corruption": {c: {k: (float(v) if k.startswith("_") else {m: float(x) for m, x in v.items()})
                                   for k, v in r.items()} for c, r in per.items()}}
        print("heldout", alpha, json.dumps({k: v for k, v in report[f"heldout|alpha={alpha}"]["mean"].items()
                                            if k in ("CAG conformal", "CAG fixed G=1.0", "conf conformal",
                                                     "atc conformal", "always best-on-cal", "oracle")}), flush=True)
    # Protocol B: seen families
    perm = rng.permutation(len(worlds))
    R = [worlds[i] for i in perm[:100]]
    pool = [worlds[i] for i in perm[100:]]
    refs = {a: me.ref_counts(R, MENU, a, "consensus") for a in MENU}
    caches = [me.world_cache(w, MENU, refs, "consensus") for w in pool]
    for alpha in [0.05, 0.1, 0.2]:
        runs = []
        for _ in range(300):
            p = rng.permutation(len(caches))
            runs.append(me.evaluate([caches[i] for i in p[:130]], [caches[i] for i in p[130:]], alpha))
        report[f"seen|alpha={alpha}"] = me.average(runs)
        print("seen", alpha, json.dumps({k: v for k, v in report[f"seen|alpha={alpha}"].items()
                                         if k in ("CAG conformal", "CAG fixed G=1.0", "conf conformal",
                                                  "atc conformal", "always best-on-cal", "oracle")}), flush=True)
    json.dump(report, open(ROOT / "results" / "cifar10c.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    {"build": build, "eval": evaluate}[sys.argv[1]]()

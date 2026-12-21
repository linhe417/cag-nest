"""CIFAR-10-C worlds with a larger update menu: bn, tent, tent_hi, pl, eata, sar.

Same world grid and per-world seeds as aug_build.py (15 corruptions x 5
severities x {uniform, skewed} x batch {16, 128}, 1000 images), so the images
match those worlds. Updates are implemented in tta_modern.py. Runs on the GPU
when one is available.
Output: results/cifar10c_modern_worlds.pkl
With DATASET=cifar100 the same grid is built on CIFAR-100-C with a CIFAR-100
ResNet ($CIFAR100_WEIGHTS, depth $CIFAR100_DEPTH, default 56), written to
results/cifar100c_worlds.pkl.
With WILD=1 the worlds follow harder test-time conditions (results/
cifar10c_wild_worlds.pkl): every world mixes three corruptions in one stream,
batches have 4 or 16 images, and the label order is uniform, Dirichlet(0.4)
skewed or sorted by class (online label shift); 25 corruption mixes x
severities {3, 5} x 3 label orders x 2 batch sizes = 300 worlds.
With MENU_SET=extra the menu is deyo, lame, t3a, cotta on the same images
(output name gains _extra); join_menus.py merges the two menus per world.
With MENU_SET=lr the menu is tent, eata and sar at three learning rates each
(names "method@lr", output name gains _lr): the choice of a hyperparameter.
With MENU_SET=all10 the menu is all ten methods (output name gains _all10).
With RICH=1 every world also stores, for f0 and every update, the accuracy
proxies of the estimation baselines in acc_estimators.py (AETTA, COT, MaNo,
nuclear norm) as w["est"][model][name]; output name gains _rich. With
KEEP_LOGITS=1 the float16 logits are kept as well ("l0", "la").
With B1=1 the worlds are single-image streams (results/cifar10c_b1_worlds.pkl):
batch size 1 (a layer that needs batch statistics sees the new image and the
previous one, as tta_modern.run does for any batch of one), the learning rates
of tm.LR (and CoTTA's 1e-3) multiplied by 1/16 (linear scaling from batch 16),
and two independent draws per corruption, severity and class prior:
15 x 5 x {uniform, skewed} x 2 draws = 300 worlds (w["draw"]).
Usage: python cifar10c_modern.py [shard nshards]; python cifar10c_modern.py merge nshards
"""
import os
import pickle
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import acc_estimators as ae  # noqa: E402
import tta_modern as tm  # noqa: E402
from resnet_cifar import cifar_resnet  # noqa: E402

DATASET = os.environ.get("DATASET", "cifar10")
if DATASET == "cifar100":
    DATA = ROOT.parents[1] / "data" / "cifar100c_download" / "CIFAR-100-C"
    OUT = ROOT / "results" / "cifar100c_worlds.pkl"
    WEIGHTS = Path(os.environ.get("CIFAR100_WEIGHTS", ROOT.parents[1] / "data" / "weights" / "cifar100_resnet56.pt"))
    DEPTH, N_CLASSES = int(os.environ.get("CIFAR100_DEPTH", 56)), 100
    MEAN = np.array([0.5071, 0.4865, 0.4409], np.float32)[:, None, None]
    STD = np.array([0.2673, 0.2564, 0.2762], np.float32)[:, None, None]
else:
    DATA = ROOT.parents[1] / "data" / "cifar10c_download" / "CIFAR-10-C"
    OUT = ROOT / "results" / "cifar10c_modern_worlds.pkl"
    WEIGHTS = ROOT / "data" / "weights" / "cifar10_resnet20-4118986f.pt"
    DEPTH, N_CLASSES = 20, 10
    MEAN = np.array([0.4914, 0.4822, 0.4465], np.float32)[:, None, None]
    STD = np.array([0.2023, 0.1994, 0.2010], np.float32)[:, None, None]
CORR = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
        "motion_blur", "zoom_blur", "snow", "frost", "fog", "brightness", "contrast",
        "elastic_transform", "pixelate", "jpeg_compression"]
N = 1000
MENU = ["bn", "tent", "tent_hi", "pl", "eata", "sar"]
WILD = os.environ.get("WILD") == "1"
B1 = os.environ.get("B1") == "1"
if B1:
    if WILD or DATASET != "cifar10":
        raise ValueError("B1=1 is defined for the CIFAR-10-C grid only")
    OUT = ROOT / "results" / "cifar10c_b1_worlds.pkl"
if WILD:
    OUT = ROOT / "results" / ("cifar100c_wild_worlds.pkl" if DATASET == "cifar100" else "cifar10c_wild_worlds.pkl")
if os.environ.get("MENU_SET") == "extra":
    MENU = ["deyo", "lame", "t3a", "cotta"]
    OUT = OUT.with_name(OUT.stem.replace("_worlds", "_extra_worlds") + ".pkl")
if os.environ.get("MENU_SET") == "lr":
    MENU = [f"{a}@{lr:g}" for a, lrs in [("tent", [1e-4, 1e-3, 1e-2]), ("eata", [1e-3, 5e-3, 2.5e-2]),
                                         ("sar", [1e-3, 5e-3, 2.5e-2])] for lr in lrs]
    OUT = OUT.with_name(OUT.stem.replace("_worlds", "_lr_worlds") + ".pkl")
if os.environ.get("MENU_SET") == "all10":
    MENU = ["bn", "tent", "tent_hi", "pl", "eata", "sar", "deyo", "lame", "t3a", "cotta"]
    OUT = OUT.with_name(OUT.stem.replace("_worlds", "_all10_worlds") + ".pkl")
RICH = os.environ.get("RICH") == "1"
KEEP_LOGITS = os.environ.get("KEEP_LOGITS") == "1"
tm.RICH = RICH
if RICH:
    OUT = OUT.with_name(OUT.stem.replace("_worlds", "_rich_worlds") + ".pkl")


def run_update(src, x, a, b, device):
    """Runs update a; a name "method@lr" runs that method with the given learning rate."""
    if B1:
        lrs = {k: (kind, lr / 16) for k, (kind, lr) in tm.LR.items()}
        lrs["cotta"] = ("adam", 1e-3 / 16)
        if "@" in a:
            a, lr = a.split("@")
            lrs[a] = (tm.LR[a][0], float(lr) / 16)
        return tm.run(src, x, a, b, device, N_CLASSES, lrs)
    if "@" not in a:
        return tm.run(src, x, a, b, device, N_CLASSES)
    name, lr = a.split("@")
    return tm.run(src, x, name, b, device, N_CLASSES, lrs={name: (tm.LR[name][0], float(lr))})


_mix_rng = np.random.default_rng(2026)
MIXES = [tuple(int(c) for c in _mix_rng.choice(len(CORR), 3, replace=False)) for _ in range(25)]


def all_keys():
    if WILD:
        return [(m, s, r, b) for m in range(len(MIXES)) for s in [2, 4] for r in ["uniform", "skewed", "sorted"]
                for b in [4, 16]]
    if B1:
        return [(c, s, r, ("draw", d)) for c in CORR for s in range(5) for r in ["uniform", "skewed"] for d in [0, 1]]
    return [(c, s, r, b) for c in CORR for s in range(5) for r in ["uniform", "skewed"] for b in [16, 128]]


def key_of(w):
    if B1:
        return (w["fams"][0], w["sev"], w["regime"], ("draw", w["draw"]))
    return (w["mix"], w["sev"], w["regime"], w["b"]) if WILD else (w["fams"][0], w["sev"], w["regime"], w["b"])


def resample_prior(n, y, regime, rng):
    if regime == "uniform":
        return rng.permutation(n)
    w = rng.dirichlet(np.full(N_CLASSES, 0.4))
    p = w[y] / w[y].sum()
    return rng.choice(n, size=n, replace=True, p=p)


def shard_path(shard, nshards):
    return OUT if nshards == 1 else OUT.with_name(f"{OUT.stem}.{shard}of{nshards}.pkl")


def merge(nshards):
    worlds = []
    for s in range(nshards):
        worlds += pickle.load(open(shard_path(s, nshards), "rb"))
    order = {k: i for i, k in enumerate(all_keys())}
    worlds.sort(key=lambda w: order[key_of(w)])
    pickle.dump(worlds, open(OUT, "wb"))
    print(len(worlds), "worlds ->", OUT)


def main(shard=0, nshards=1):
    out = shard_path(shard, nshards)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    src = cifar_resnet(WEIGHTS, DEPTH, N_CLASSES).to(device).eval()
    labels = np.load(DATA / "labels.npy")
    keys = all_keys()[shard::nshards]
    worlds = pickle.load(open(out, "rb")) if out.exists() else []
    done = {key_of(w) for w in worlds}
    t = time.time()
    arrs = {}
    for key in keys:
        if key in done:
            continue
        c, sev, regime, b = key
        rng = np.random.default_rng(zlib.crc32(repr(key).encode()))
        if B1:
            b = 1
        ys = labels[sev * 10000:(sev + 1) * 10000]
        if WILD:
            parts, yparts = [], []
            for j, ci in enumerate(MIXES[c]):
                arr = arrs.setdefault(CORR[ci], np.load(DATA / f"{CORR[ci]}.npy", mmap_mode="r"))
                n_j = N // 3 + (1 if j < N % 3 else 0)
                idx = resample_prior(len(ys), ys, "skewed" if regime == "skewed" else "uniform", rng)[:n_j]
                parts.append(np.asarray(arr[sev * 10000 + idx]))
                yparts.append(ys[idx])
            x, yw = np.concatenate(parts), np.concatenate(yparts)
            order = np.argsort(yw, kind="stable") if regime == "sorted" else rng.permutation(len(yw))
            x, yw = x[order], yw[order]
            fams = [CORR[ci] for ci in MIXES[c]]
        else:
            arr = arrs.setdefault(c, np.load(DATA / f"{c}.npy", mmap_mode="r"))
            idx = resample_prior(len(ys), ys, regime, rng)[:N]
            x, yw, fams = np.asarray(arr[sev * 10000 + idx]), ys[idx], [c]
        x = ((x.transpose(0, 3, 1, 2) / 255.0 - MEAN) / STD).astype(np.float32)
        with torch.no_grad():
            p = torch.softmax(src(torch.tensor(x).to(device)), 1).cpu().numpy()
        w = dict(fams=fams, sev=sev, regime=regime, b=b, y=yw, p0=p.argmax(1), c0=p.max(1), pa={}, ca={})
        if WILD:
            w["mix"] = c
        if B1:
            w["draw"] = key[3][1]
        if RICH:
            r0 = tm.source_rich(src, x, b, device, N_CLASSES)
            w["est"] = {"f0": ae.scores(r0["logits"], r0["aetta"])}
            if KEEP_LOGITS:
                w["l0"], w["la"] = r0["logits"], {}
        for a in MENU:
            res = run_update(src, x, a, b, device)
            w["pa"][a], w["ca"][a] = res[0], res[1]
            if RICH:
                w["est"][a] = ae.scores(res[2]["logits"], res[2]["aetta"])
                if KEEP_LOGITS:
                    w["la"][a] = res[2]["logits"]
        worlds.append(w)
        acc0 = np.mean(w["p0"] == w["y"])
        g = " ".join(f"{a}={np.mean(w['pa'][a] == w['y']) - acc0:+.3f}" for a in MENU)
        print(f"[{len(worlds)}/{len(keys)}] {fams} s{sev + 1} {regime} b{b} acc0={acc0:.3f} {g} "
              f"{time.time() - t:.0f}s", flush=True)
        if len(worlds) % 20 == 0:
            pickle.dump(worlds, open(out, "wb"))
    pickle.dump(worlds, open(out, "wb"))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "merge":
        merge(int(sys.argv[2]))
    elif len(sys.argv) > 2:
        main(int(sys.argv[1]), int(sys.argv[2]))
    else:
        main()

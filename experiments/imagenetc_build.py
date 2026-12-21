"""ImageNet-C worlds for CAG: ResNet-50 or ViT-B/16, menu bn, tent, tent_hi, pl, eata, sar.

Worlds: 15 corruptions x 5 severities x {uniform, skewed class prior} x batch
{16, 128}, M images each, drawn with a deterministic seed per world from the
50,000 validation images of that corruption and severity. Images in
ImageNet-C are already 224 x 224 crops; they are only scaled and normalised.
Data:    $IMAGENET_C/<corruption>/<severity 1-5>/<wnid>/*.JPEG
Weights: $RESNET50 (torchvision ResNet-50 checkpoint, .pth or .safetensors)
         $VIT_B16  (torchvision vit_b_16 IMAGENET1K_V1 checkpoint) when ARCH=vit_b16
Output:  results/imagenetc_worlds[.<shard>of<n>].pkl
  ARCH=vit_b16    ViT-B/16 instead of ResNet-50 (vit_imagenet.py): output name gains _vit,
                  LayerNorm parameters are adapted with the ViT learning rates
                  (tm.LR_IMAGENET_VIT) and "bn" is dropped from every menu (it would
                  return f0 unchanged), so all10 has nine updates
Options (as in cifar10c_modern.py):
  MENU_SET=extra  menu deyo, lame, t3a, cotta (output name gains _extra; join_menus.py merges)
  MENU_SET=lr     tent, eata and sar at 0.1x, 1x and 10x their ImageNet learning rate
                  (names "method@lr", output name gains _lr)
  WILD=1          each world mixes three corruptions in one stream, batch 4 or 16, label
                  order uniform, Dirichlet(0.4) skewed or sorted by class; 25 mixes x
                  severities {3, 5} x 3 orders x 2 batch sizes = 300 worlds (output
                  imagenetc_wild_worlds.pkl)
  MENU_SET=all10  all ten methods in one run (output name gains _all10)
  RICH=1          also store the accuracy proxies of AETTA, COT, MaNo and the nuclear norm
                  for f0 and every update (w["est"]; acc_estimators.py), output name gains
                  _rich; KEEP_LOGITS=1 keeps the float16 logits too (large: 2 MB per model
                  and world)
Usage:   python imagenetc_build.py [shard nshards]; python imagenetc_build.py merge nshards
"""
import os
import pickle
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import acc_estimators as ae  # noqa: E402
import tta_modern as tm  # noqa: E402
from resnet_imagenet import resnet50  # noqa: E402
from vit_imagenet import vit_b16  # noqa: E402

DATA = Path(os.environ.get("IMAGENET_C", ROOT.parents[1] / "data" / "imagenet-c"))
WEIGHTS = Path(os.environ.get("RESNET50", ROOT.parents[1] / "data" / "weights" / "resnet50_imagenet.pth"))
ARCH = os.environ.get("ARCH", "r50")
if ARCH not in ("r50", "vit_b16"):
    raise ValueError(f"unknown ARCH {ARCH}")
VIT = ARCH == "vit_b16"
if VIT:
    WEIGHTS = Path(os.environ.get("VIT_B16", ROOT.parents[1] / "data" / "weights" / "vit_b_16_imagenet.pth"))
LR_TABLE = tm.LR_IMAGENET_VIT if VIT else tm.LR_IMAGENET
OUT = ROOT / "results" / ("imagenetc_vit_worlds.pkl" if VIT else "imagenetc_worlds.pkl")
CORR = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
        "motion_blur", "zoom_blur", "snow", "frost", "fog", "brightness", "contrast",
        "elastic_transform", "pixelate", "jpeg_compression"]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]
M = int(os.environ.get("WORLD_SIZE", 1000))
MENU = ["bn", "tent", "tent_hi", "pl", "eata", "sar"]
N_CLASSES = 1000
WILD = os.environ.get("WILD") == "1"
if WILD:
    OUT = ROOT / "results" / ("imagenetc_vit_wild_worlds.pkl" if VIT else "imagenetc_wild_worlds.pkl")
if os.environ.get("MENU_SET") == "extra":
    MENU = ["deyo", "lame", "t3a", "cotta"]
    OUT = OUT.with_name(OUT.stem.replace("_worlds", "_extra_worlds") + ".pkl")
if os.environ.get("MENU_SET") == "lr":
    MENU = [f"{a}@{LR_TABLE[a][1] * f:g}" for a in ["tent", "eata", "sar"] for f in [0.1, 1.0, 10.0]]
    OUT = OUT.with_name(OUT.stem.replace("_worlds", "_lr_worlds") + ".pkl")
if os.environ.get("MENU_SET") == "all10":
    MENU = ["bn", "tent", "tent_hi", "pl", "eata", "sar", "deyo", "lame", "t3a", "cotta"]
    OUT = OUT.with_name(OUT.stem.replace("_worlds", "_all10_worlds") + ".pkl")
if VIT:
    MENU = [a for a in MENU if a != "bn"]
RICH = os.environ.get("RICH") == "1"
KEEP_LOGITS = os.environ.get("KEEP_LOGITS") == "1"
tm.RICH = RICH
if RICH:
    OUT = OUT.with_name(OUT.stem.replace("_worlds", "_rich_worlds") + ".pkl")
_mix_rng = np.random.default_rng(2026)
MIXES = [tuple(int(c) for c in _mix_rng.choice(len(CORR), 3, replace=False)) for _ in range(25)]


def index(c, sev):
    """Sorted (path, label) list of one corruption and severity; labels follow sorted wnids."""
    root = DATA / c / str(sev + 1)
    wnids = sorted(p.name for p in root.iterdir() if p.is_dir())
    items = []
    for k, wn in enumerate(wnids):
        items += [(p, k) for p in sorted((root / wn).glob("*.JPEG"))]
    return items


def sample(items, regime, rng):
    y = np.array([k for _, k in items])
    if regime == "uniform":
        return rng.choice(len(items), M, replace=False)
    w = rng.dirichlet(np.full(N_CLASSES, 0.4))
    p = w[y] / w[y].sum()
    return rng.choice(len(items), M, replace=True, p=p)


def load_images(paths):
    x = np.stack([np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.0 for p in paths])
    return ((x.transpose(0, 3, 1, 2) - MEAN) / STD).astype(np.float32)


def predict(net, x, device, bs=256):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            out.append(torch.softmax(net(torch.tensor(x[i:i + bs]).to(device)), 1).cpu().numpy())
    p = np.concatenate(out)
    return p.argmax(1), p.max(1)


def keys():
    if WILD:
        return [(m, s, r, b) for m in range(len(MIXES)) for s in [2, 4] for r in ["uniform", "skewed", "sorted"]
                for b in [4, 16]]
    return [(c, s, r, b) for c in CORR for s in range(5) for r in ["uniform", "skewed"] for b in [16, 128]]


def key_of(w):
    return (w["mix"] if WILD else w["fams"][0], w["sev"], w["regime"], w["b"])


def run_update(src, x, a, b, device):
    """Runs update a with the ImageNet learning rates scaled by b / 64; "method@lr" sets the base rate."""
    lrs = {k: (kind, lr * b / 64) for k, (kind, lr) in LR_TABLE.items()}
    if "@" in a:
        a, lr = a.split("@")
        lrs[a] = (LR_TABLE[a][0], float(lr) * b / 64)
    return tm.run(src, x, a, b, device, N_CLASSES, lrs)


def world_images(key, idx_cache):
    """Images and labels of one world (deterministic in the key)."""
    c, sev, regime, b = key
    rng = np.random.default_rng(zlib.crc32(repr(key).encode()))
    if not WILD:
        items = idx_cache.setdefault((c, sev), index(c, sev))
        sel = sample(items, "skewed" if regime == "skewed" else "uniform", rng)
        return load_images([items[i][0] for i in sel]), np.array([items[i][1] for i in sel]), [c]
    xs, ys = [], []
    for j, ci in enumerate(MIXES[c]):
        items = idx_cache.setdefault((CORR[ci], sev), index(CORR[ci], sev))
        n_j = M // 3 + (1 if j < M % 3 else 0)
        sel = sample(items, "skewed" if regime == "skewed" else "uniform", rng)[:n_j]
        xs.append(load_images([items[i][0] for i in sel]))
        ys.append(np.array([items[i][1] for i in sel]))
    x, y = np.concatenate(xs), np.concatenate(ys)
    order = np.argsort(y, kind="stable") if regime == "sorted" else rng.permutation(len(y))
    return x[order], y[order], [CORR[ci] for ci in MIXES[c]]


def shard_path(shard, nshards):
    return OUT if nshards == 1 else OUT.with_name(f"{OUT.stem}.{shard}of{nshards}.pkl")


def main(shard=0, nshards=1):
    out = shard_path(shard, nshards)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    src = (vit_b16(WEIGHTS) if VIT else resnet50(WEIGHTS)).to(device).eval()
    worlds = pickle.load(open(out, "rb")) if out.exists() else []
    done = {key_of(w) for w in worlds}
    t = time.time()
    idx_cache = {}
    for key in keys()[shard::nshards]:
        if key in done:
            continue
        c, sev, regime, b = key
        x, y, fams = world_images(key, idx_cache)
        p0, c0 = predict(src, x, device)
        w = dict(fams=fams, sev=sev, regime=regime, b=b, y=y, p0=p0, c0=c0, pa={}, ca={})
        if WILD:
            w["mix"] = c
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
        acc0 = np.mean(p0 == y)
        g = " ".join(f"{a}={np.mean(w['pa'][a] == y) - acc0:+.3f}" for a in MENU)
        print(f"[{len(worlds)}] {fams} s{sev + 1} {regime} b{b} acc0={acc0:.3f} {g} {time.time() - t:.0f}s", flush=True)
        if len(worlds) % 10 == 0:
            pickle.dump(worlds, open(out, "wb"))
    pickle.dump(worlds, open(out, "wb"))


def merge(nshards):
    worlds = []
    for s in range(nshards):
        worlds += pickle.load(open(shard_path(s, nshards), "rb"))
    order = {k: i for i, k in enumerate(keys())}
    worlds.sort(key=lambda w: order[key_of(w)])
    pickle.dump(worlds, open(OUT, "wb"))
    print(len(worlds), "worlds ->", OUT)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "merge":
        merge(int(sys.argv[2]))
    elif len(sys.argv) > 2:
        main(int(sys.argv[1]), int(sys.argv[2]))
    else:
        main()

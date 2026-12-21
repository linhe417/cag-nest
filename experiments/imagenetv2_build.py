"""ImageNet-V2 worlds for CAG: a mild natural shift (a new test set collected like the original) for an ImageNet ResNet-50.

ImageNet-V2 has three test sets of 10,000 images (10 per class) collected the way
the ImageNet validation set was: matched-frequency, threshold0.7 and top-images.
Each archive holds imagenetv2-<variant>-format-val/<class index>/<name>.jpeg, the
class index being the position in the sorted list of the 1000 ImageNet wnids, the
order of the torchvision classifier. f0 is the ImageNet ResNet-50 used for ImageNet-C,
without training and with its 1000-way classifier.

Worlds: for each variant, K draws x {uniform, skewed class prior} x batch {16, 128},
M images each, drawn with a deterministic seed per world as in imagenetr_build.py
(uniform: without replacement; skewed: Dirichlet(0.4) class weights, with replacement).
Images are resized to 256 on the shorter side and centre-cropped to 224.
Fields as in imagenetc_build.py; fams = [variant], sev = draw index.
Menu: the ten methods of imagenetc_build.py MENU_SET=all10 with the same learning rates,
and the accuracy proxies of RICH=1 (w["est"]).

Steps:
  python imagenetv2_build.py index LISTING [LISTING ...]  # outputs of `tar -tzf` of the three
                                                          # archives -> results/imagenetv2_index.json
  python imagenetv2_build.py [shard nshards]              # needs $IMAGENET_V2 (directory holding the
                                                          # three imagenetv2-*-format-val folders)
  python imagenetv2_build.py merge nshards                # -> results/imagenetv2_all10_rich_worlds.pkl
  python imagenetv2_build.py transfer IMAGENETC           # ImageNet-C worlds (fams = corruption) plus the
                                                          # ImageNet-V2 worlds with fams = ["imagenet_v2"]
                                                          # -> results/imagenetv2_transfer_worlds.pkl
Environment: IMAGENET_V2, RESNET50, WORLD_SIZE (M, default 250), DRAWS (K, default 8),
LIMIT (debugging: at most this many worlds per shard).
ARCH=clip_b16: f0 is zero-shot CLIP ViT-B/16 (clip_zeroshot.py, $CLIP_B16) over the same
classes instead of the ResNet-50; the menu drops "bn" (no BatchNorm) and adds roid and
rmt (tta_modern.py), the learning rates are the ViT ones (tm.LR_IMAGENET_VIT, scaled by
b / 64), the output name gains _clip (results/imagenetv2_clip_rich_worlds.pkl,
imagenetv2_clip_f0.json), the f0 sanity range is [0.45, 0.8] and transfer does
not apply.
"""
import json
import os
import pickle
import re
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
import clip_zeroshot as cz  # noqa: E402
import tta_modern as tm  # noqa: E402
from resnet_imagenet import resnet50  # noqa: E402

DATA = Path(os.environ.get("IMAGENET_V2", ROOT.parents[1] / "data" / "imagenet-v2-root"))
WEIGHTS = Path(os.environ.get("RESNET50", ROOT.parents[1] / "data" / "weights" / "resnet50_imagenet.pth"))
INDEX = ROOT / "results" / "imagenetv2_index.json"
OUT = ROOT / "results" / "imagenetv2_all10_rich_worlds.pkl"
TRANSFER = ROOT / "results" / "imagenetv2_transfer_worlds.pkl"
M = int(os.environ.get("WORLD_SIZE", 250))
K = int(os.environ.get("DRAWS", 8))
LIMIT = int(os.environ.get("LIMIT", 0))
MENU = ["bn", "tent", "tent_hi", "pl", "eata", "sar", "deyo", "lame", "t3a", "cotta"]
ARCH = os.environ.get("ARCH", "r50")
if ARCH not in ("r50", "clip_b16"):
    raise ValueError(f"unknown ARCH {ARCH}")
CLIP = ARCH == "clip_b16"
LR_TABLE = tm.LR_IMAGENET_VIT if CLIP else tm.LR_IMAGENET
F0_JSON = ROOT / "results" / ("imagenetv2_clip_f0.json" if CLIP else "imagenetv2_f0.json")
if CLIP:
    MENU = [a for a in MENU if a != "bn"] + ["roid", "rmt"]
    OUT = OUT.with_name(OUT.name.replace("_all10_rich_worlds", "_clip_rich_worlds"))
N_CLASSES = 1000
VARIANTS = ["matched-frequency", "threshold0.7", "top-images"]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]
tm.RICH = True
PATH_RE = re.compile(r"^(?:\./)?imagenetv2-(matched-frequency|threshold0\.7|top-images)-format-val/(\d{1,3})/[^/]+"
                     r"\.(?:jpe?g|png)$", re.IGNORECASE)


def make_index(listings):
    """World list from the archive listings; no image is read."""
    files, skipped = [], 0
    for listing in listings:
        for line in open(listing):
            line = line.strip()
            if not line or line.endswith("/"):
                continue
            m = PATH_RE.match(line)
            if m is None:
                skipped += 1
                continue
            files.append((line, int(m.group(2)), m.group(1)))
    info = {"n_images": len(files), "n_skipped_entries": skipped, "variants": {}}
    for v in VARIANTS:
        labels = [lab for _, lab, var in files if var == v]
        per_class = np.bincount(labels, minlength=N_CLASSES) if labels else np.zeros(N_CLASSES, int)
        info["variants"][v] = {"images": len(labels), "classes": int((per_class > 0).sum()),
                               "min_per_class": int(per_class.min()), "max_per_class": int(per_class.max())}
        if len(labels) < M or max(labels, default=0) >= N_CLASSES:
            raise ValueError(f"variant {v}: {len(labels)} images; expected 10,000 in 1000 classes")
    items = [[p, lab, v] for p, lab, v in sorted(files)]
    worlds = [[v, k, regime, b] for v in VARIANTS for k in range(K) for regime in ["uniform", "skewed"]
              for b in [16, 128]]
    info.update({"M": M, "K": K, "n_worlds": len(worlds)})
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"info": info, "items": items, "worlds": worlds}, open(INDEX, "w"))
    print(json.dumps(info, indent=1))


def load_image(path):
    im = Image.open(DATA / path).convert("RGB")
    w, h = im.size
    s = 256 / min(w, h)
    im = im.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BILINEAR)
    w, h = im.size
    left, top = (w - 224) // 2, (h - 224) // 2
    x = np.asarray(im.crop((left, top, left + 224, top + 224)), np.float32) / 255.0
    return ((x.transpose(2, 0, 1) - MEAN) / STD).astype(np.float32)


def world_images(key, by_var):
    v, k, regime, b = key
    rng = np.random.default_rng(zlib.crc32(repr(("imagenet-v2", v, k, regime, b)).encode()))
    items = by_var[v]
    y = np.array([it[1] for it in items])
    if regime == "uniform":
        sel = rng.choice(len(items), M, replace=False)
    else:
        w = rng.dirichlet(np.full(N_CLASSES, 0.4))
        p = w[y] / w[y].sum()
        sel = rng.choice(len(items), M, replace=True, p=p)
    return np.stack([load_image(items[i][0]) for i in sel]), y[sel]


def predict(net, x, device, bs=250):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            out.append(torch.softmax(net(torch.tensor(x[i:i + bs]).to(device)), 1).cpu().numpy())
    p = np.concatenate(out)
    return p.argmax(1), p.max(1)


def run_update(src, x, a, b, device):
    lrs = {k: (kind, lr * b / 64) for k, (kind, lr) in LR_TABLE.items()}
    return tm.run(src, x, a, b, device, N_CLASSES, lrs)


def shard_path(shard, nshards):
    return OUT if nshards == 1 else OUT.with_name(f"{OUT.stem}.{shard}of{nshards}.pkl")


def key_of(w):
    return (w["fams"][0], w["sev"], w["regime"], w["b"])


def main(shard=0, nshards=1):
    ix = json.load(open(INDEX))
    by_var = {}
    for p, lab, v in ix["items"]:
        by_var.setdefault(v, []).append((p, lab))
    out = shard_path(shard, nshards)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    if CLIP:
        src = cz.clip_b16(cz.imagenet_classnames()).to(device).eval()
    else:
        src = resnet50(WEIGHTS).to(device).eval()
    worlds = pickle.load(open(out, "rb")) if out.exists() else []
    done = {key_of(w) for w in worlds}
    todo = [tuple(k) for k in ix["worlds"][shard::nshards] if tuple(k) not in done]
    if LIMIT:
        todo = todo[:LIMIT]
    t = time.time()
    for key in todo:
        v, k, regime, b = key
        x, y = world_images(key, by_var)
        p0, c0 = predict(src, x, device)
        w = dict(fams=[v], sev=k, regime=regime, b=b, y=y, p0=p0, c0=c0, pa={}, ca={})
        r0 = tm.source_rich(src, x, b, device, N_CLASSES)
        w["est"] = {"f0": ae.scores(r0["logits"], r0["aetta"])}
        for a in MENU:
            res = run_update(src, x, a, b, device)
            w["pa"][a], w["ca"][a] = res[0], res[1]
            w["est"][a] = ae.scores(res[2]["logits"], res[2]["aetta"])
        worlds.append(w)
        acc0 = np.mean(p0 == y)
        g = " ".join(f"{a}={np.mean(w['pa'][a] == y) - acc0:+.3f}" for a in MENU)
        print(f"[{len(worlds)}] {v} k{k} {regime} b{b} acc0={acc0:.3f} {g} {time.time() - t:.0f}s", flush=True)
        if len(worlds) % 10 == 0:
            pickle.dump(worlds, open(out, "wb"))
    pickle.dump(worlds, open(out, "wb"))


def merge(nshards):
    order = {tuple(k): i for i, k in enumerate(json.load(open(INDEX))["worlds"])}
    worlds = []
    for s in range(nshards):
        worlds += pickle.load(open(shard_path(s, nshards), "rb"))
    worlds.sort(key=lambda w: order[key_of(w)])
    if len({key_of(w) for w in worlds}) != len(worlds):
        raise ValueError("duplicate worlds")
    pickle.dump(worlds, open(OUT, "wb"))
    acc = {v: float(np.mean([np.mean(w["p0"] == w["y"]) for w in worlds
                             if w["regime"] == "uniform" and w["fams"][0] == v])) for v in VARIANTS}
    acc_u = float(np.mean(list(acc.values())))
    print(f"{len(worlds)} of {len(order)} worlds -> {OUT}; f0 accuracy on the uniform worlds {acc_u:.3f} {acc}")
    json.dump({"n_worlds": len(worlds), "f0_accuracy_uniform": acc_u, "by_variant": acc},
              open(F0_JSON, "w"), indent=1)
    lo, hi = (0.45, 0.8) if CLIP else (0.55, 0.85)
    if not lo <= acc_u <= hi:
        raise SystemExit(f"sanity check failed: f0 accuracy outside [{lo}, {hi}] (protocol)")


def transfer(imagenetc):
    """ImageNet-C worlds plus ImageNet-V2 worlds as one held-out group "imagenet_v2"."""
    if CLIP:
        raise ValueError("transfer applies to the ResNet-50 worlds only")
    c_worlds = pickle.load(open(imagenetc, "rb"))
    v_worlds = pickle.load(open(OUT, "rb"))
    for name, ws in [("ImageNet-C", c_worlds), ("ImageNet-V2", v_worlds)]:
        menus = {tuple(sorted(w["pa"])) for w in ws}
        ests = {tuple(sorted(w["est"])) for w in ws}
        if menus != {tuple(sorted(MENU))} or ests != {tuple(sorted(MENU + ["f0"]))}:
            raise ValueError(f"{name}: menu or proxies differ from the ten-method rich menu")
    if any(w["fams"][0] == "imagenet_v2" for w in c_worlds):
        raise ValueError("ImageNet-C worlds already contain the group imagenet_v2")
    out = list(c_worlds)
    for w in v_worlds:
        v = dict(w)
        v["variant"] = w["fams"][0]
        v["fams"] = ["imagenet_v2"]
        out.append(v)
    pickle.dump(out, open(TRANSFER, "wb"))
    print(f"{len(c_worlds)} ImageNet-C + {len(v_worlds)} ImageNet-V2 worlds -> {TRANSFER}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "index":
        make_index(sys.argv[2:])
    elif len(sys.argv) > 1 and sys.argv[1] == "merge":
        merge(int(sys.argv[2]))
    elif len(sys.argv) > 1 and sys.argv[1] == "transfer":
        transfer(sys.argv[2])
    elif len(sys.argv) > 2:
        main(int(sys.argv[1]), int(sys.argv[2]))
    else:
        main()

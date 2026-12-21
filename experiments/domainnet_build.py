"""DomainNet-126 worlds for CAG: natural multi-domain shift (real photos -> clipart, painting, sketch).

DomainNet-126 (Saito et al., 2019; the 126-class subset of Tan et al., 2020, as used by
AdaContrast and later TTA papers) has four domains. f0 is trained on real photos and
adapted on the other three. Image lists: <domain>_list.txt of the AdaContrast
repository (lines "real/<class>/<file>.jpg <label>"), images read directly from the
DomainNet zip archives (<domain>.zip, members "<domain>/<class>/<file>.jpg"), so
nothing is unpacked.

f0 (ARCH=r50): the torchvision ImageNet ResNet-50 ($RESNET50) with a new 126-way head,
fine-tuned on 90 % of real (the other 10 %, chosen by a hash of the path, is the
validation set): SGD with momentum 0.9, learning rate 0.01 for the head and 0.001 for
the rest, cosine schedule, weight decay 5e-4, batch 64, EPOCHS epochs (default 10),
random resized crop (scale 0.25-1) and horizontal flip, mixed precision. Sanity check:
validation accuracy at least 0.70, else the run stops.
f0 (ARCH=clip_b16): zero-shot CLIP ViT-B/16 (clip_zeroshot.py) over the 126 class
names (folder names with "_" read as spaces); no training.

Worlds: for each target domain (clipart, painting, sketch), K draws x {uniform, skewed
class prior} x batch {16, 64}, M images each (default K = 12, M = 500: 144 worlds),
drawn with a deterministic seed per world (uniform: without replacement; skewed:
Dirichlet(0.4) class weights, with replacement). Images are resized to 256 on the
shorter side and centre-cropped to 224. Fields as in imagenetc_build.py; fams =
[domain], sev = draw index.
Menu: the ten methods of imagenetc_build.py MENU_SET=all10 plus roid and rmt with the
ImageNet learning rates (scaled by b / 64); for CLIP without "bn" and with the ViT
learning rates. Accuracy proxies of RICH=1 (w["est"]).

Steps:
  python domainnet_build.py index          # checks lists against the archives, fixes the real
                                           # split -> results/domainnet126_index.json
  python domainnet_build.py train          # ARCH=r50 only -> $DOMAINNET_F0
                                           # (default data/weights/domainnet126_r50.pt)
                                           # and results/domainnet126_f0.json
  python domainnet_build.py [shard nshards]
  python domainnet_build.py merge nshards  # -> results/domainnet126[_clip]_rich_worlds.pkl
Environment: DOMAINNET (directory with clipart.zip, painting.zip, real.zip, sketch.zip and
the four <domain>_list.txt), RESNET50, DOMAINNET_F0, CLIP_B16, ARCH, WORLD_SIZE (M), DRAWS
(K), EPOCHS, WORKERS (data loading processes for training, default 8), LIMIT (debugging).
"""
import json
import math
import os
import pickle
import sys
import time
import zipfile
import zlib
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import acc_estimators as ae  # noqa: E402
import clip_zeroshot as cz  # noqa: E402
import tta_modern as tm  # noqa: E402
from resnet_imagenet import resnet50  # noqa: E402

DATA = Path(os.environ.get("DOMAINNET", ROOT.parents[1] / "data" / "domainnet"))
WEIGHTS = Path(os.environ.get("RESNET50", ROOT.parents[1] / "data" / "weights" / "resnet50_imagenet.pth"))
F0_WEIGHTS = Path(os.environ.get("DOMAINNET_F0", ROOT.parents[1] / "data" / "weights" / "domainnet126_r50.pt"))
ARCH = os.environ.get("ARCH", "r50")
if ARCH not in ("r50", "clip_b16"):
    raise ValueError(f"unknown ARCH {ARCH}")
CLIP = ARCH == "clip_b16"
INDEX = ROOT / "results" / "domainnet126_index.json"
OUT = ROOT / "results" / ("domainnet126_clip_rich_worlds.pkl" if CLIP else "domainnet126_rich_worlds.pkl")
F0_JSON = ROOT / "results" / ("domainnet126_clip_f0.json" if CLIP else "domainnet126_f0.json")
DOMAINS = ["clipart", "painting", "real", "sketch"]
TARGETS = ["clipart", "painting", "sketch"]
M = int(os.environ.get("WORLD_SIZE", 500))
K = int(os.environ.get("DRAWS", 12))
EPOCHS = int(os.environ.get("EPOCHS", 10))
LIMIT = int(os.environ.get("LIMIT", 0))
N_CLASSES = 126
MENU = ["bn", "tent", "tent_hi", "pl", "eata", "sar", "deyo", "lame", "t3a", "cotta", "roid", "rmt"]
LR_TABLE = tm.LR_IMAGENET_VIT if CLIP else tm.LR_IMAGENET
if CLIP:
    MENU = [a for a in MENU if a != "bn"]
F0_RANGE = (0.45, 0.90) if CLIP else (0.30, 0.80)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]
tm.RICH = True
_ZIPS = {}


def read_member(path):
    """Bytes of one image; one open archive per domain and process."""
    dom = path.split("/", 1)[0]
    key = (os.getpid(), dom)
    if key not in _ZIPS:
        _ZIPS[key] = zipfile.ZipFile(DATA / f"{dom}.zip")
    return _ZIPS[key].read(path)


def open_image(path):
    return Image.open(BytesIO(read_member(path))).convert("RGB")


def make_index():
    items, classes = {}, {}
    for d in DOMAINS:
        names = set(zipfile.ZipFile(DATA / f"{d}.zip").namelist())
        rows = []
        for line in open(DATA / f"{d}_list.txt", encoding="utf-8"):
            if not line.strip():
                continue
            path, lab = line.split()
            lab = int(lab)
            parts = path.split("/")
            if len(parts) != 3 or parts[0] != d or not 0 <= lab < N_CLASSES:
                raise ValueError(f"{d}_list.txt: unexpected line {line.strip()!r}")
            if classes.setdefault(lab, parts[1]) != parts[1]:
                raise ValueError(f"label {lab} names two classes: {classes[lab]}, {parts[1]}")
            if path not in names:
                raise ValueError(f"{path} is listed but not in {d}.zip")
            rows.append([path, lab])
        items[d] = sorted(rows)
    if sorted(classes) != list(range(N_CLASSES)):
        raise ValueError(f"expected labels 0-{N_CLASSES - 1}, found {len(classes)}")
    held = lambda p: zlib.crc32(p.encode()) % 10 == 0  # noqa: E731
    real_train = [r for r in items["real"] if not held(r[0])]
    real_val = [r for r in items["real"] if held(r[0])]
    worlds = [[d, k, regime, b] for d in TARGETS for k in range(K) for regime in ["uniform", "skewed"]
              for b in [16, 64]]
    info = {"n_images": {d: len(v) for d, v in items.items()}, "n_real_train": len(real_train),
            "n_real_val": len(real_val), "M": M, "K": K, "n_worlds": len(worlds)}
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"info": info, "classes": [classes[k] for k in range(N_CLASSES)], "real_train": real_train,
               "real_val": real_val, "targets": {d: items[d] for d in TARGETS}, "worlds": worlds}, open(INDEX, "w"))
    print(json.dumps(info, indent=1))


def center(im):
    w, h = im.size
    s = 256 / min(w, h)
    im = im.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BILINEAR)
    w, h = im.size
    left, top = (w - 224) // 2, (h - 224) // 2
    return im.crop((left, top, left + 224, top + 224))


def to_array(im):
    x = np.asarray(im, np.float32) / 255.0
    return ((x.transpose(2, 0, 1) - MEAN) / STD).astype(np.float32)


def random_crop(im, rng, scale=(0.25, 1.0), ratio=(3 / 4, 4 / 3)):
    w, h = im.size
    for _ in range(10):
        area = w * h * rng.uniform(*scale)
        r = math.exp(rng.uniform(math.log(ratio[0]), math.log(ratio[1])))
        cw, ch = round(math.sqrt(area * r)), round(math.sqrt(area / r))
        if 0 < cw <= w and 0 < ch <= h:
            left, top = rng.integers(0, w - cw + 1), rng.integers(0, h - ch + 1)
            im = im.crop((left, top, left + cw, top + ch))
            break
    else:
        im = center(im)
    im = im.resize((224, 224), Image.BILINEAR)
    return im.transpose(Image.FLIP_LEFT_RIGHT) if rng.random() < 0.5 else im


class Images(torch.utils.data.Dataset):
    def __init__(self, rows, train, epoch=0):
        self.rows, self.train, self.epoch = rows, train, epoch

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, lab = self.rows[i]
        im = open_image(path)
        if self.train:
            im = random_crop(im, np.random.default_rng([self.epoch, i, 7]))
        else:
            im = center(im)
        return torch.tensor(to_array(im)), lab


def evaluate(net, rows, device):
    dl = torch.utils.data.DataLoader(Images(rows, False), batch_size=128, num_workers=int(os.environ.get("WORKERS", 8)))
    hit = n = 0
    net.eval()
    with torch.no_grad(), torch.autocast(device, enabled=device == "cuda"):
        for x, y in dl:
            hit += int((net(x.to(device)).argmax(1).cpu() == y).sum())
            n += len(y)
    return hit / n


def train():
    if CLIP:
        raise ValueError("ARCH=clip_b16 needs no training")
    ix = json.load(open(INDEX))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    net = resnet50(WEIGHTS)
    net.fc = nn.Linear(net.fc.in_features, N_CLASSES)
    net = net.to(device)
    head_ids = {id(p) for p in net.fc.parameters()}
    groups = [{"params": [p for p in net.parameters() if id(p) not in head_ids], "lr": 1e-3},
              {"params": list(net.fc.parameters()), "lr": 1e-2}]
    opt = torch.optim.SGD(groups, momentum=0.9, weight_decay=5e-4)
    steps = EPOCHS * math.ceil(len(ix["real_train"]) / 64)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    t = time.time()
    for ep in range(EPOCHS):
        net.train()
        gen = torch.Generator().manual_seed(ep)
        dl = torch.utils.data.DataLoader(Images(ix["real_train"], True, ep), batch_size=64, shuffle=True, generator=gen,
                                         num_workers=int(os.environ.get("WORKERS", 8)), drop_last=True)
        tot = 0.0
        for x, y in dl:
            with torch.autocast(device, enabled=device == "cuda"):
                loss = F.cross_entropy(net(x.to(device)), y.to(device))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss)
        print(f"epoch {ep + 1}/{EPOCHS} loss {tot / max(1, len(dl)):.3f} {time.time() - t:.0f}s", flush=True)
    acc = evaluate(net, ix["real_val"], device)
    F0_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, F0_WEIGHTS)
    info = {"real_val_accuracy": acc, "epochs": EPOCHS, "n_train": len(ix["real_train"]),
            "n_val": len(ix["real_val"])}
    json.dump(info, open(ROOT / "results" / "domainnet126_train.json", "w"), indent=1)
    print(json.dumps(info))
    if acc < 0.70:
        raise SystemExit("sanity check failed: real validation accuracy below 0.70")


def source_model(classes):
    if CLIP:
        return cz.clip_b16([cz.readable(c) for c in classes])
    net = resnet50(WEIGHTS)
    net.fc = nn.Linear(net.fc.in_features, N_CLASSES)
    net.load_state_dict(torch.load(F0_WEIGHTS, map_location="cpu", weights_only=True), strict=True)
    return net


def world_images(key, targets):
    d, k, regime, b = key
    rng = np.random.default_rng(zlib.crc32(repr(("domainnet126", d, k, regime, b)).encode()))
    rows = targets[d]
    y = np.array([r[1] for r in rows])
    if regime == "uniform":
        sel = rng.choice(len(rows), M, replace=False)
    else:
        w = rng.dirichlet(np.full(N_CLASSES, 0.4))
        p = w[y] / w[y].sum()
        sel = rng.choice(len(rows), M, replace=True, p=p)
    return np.stack([to_array(center(open_image(rows[i][0]))) for i in sel]), y[sel]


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
    out = shard_path(shard, nshards)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    src = source_model(ix["classes"]).to(device).eval()
    worlds = pickle.load(open(out, "rb")) if out.exists() else []
    done = {key_of(w) for w in worlds}
    todo = [tuple(k) for k in ix["worlds"][shard::nshards] if tuple(k) not in done]
    if LIMIT:
        todo = todo[:LIMIT]
    t = time.time()
    for key in todo:
        d, k, regime, b = key
        x, y = world_images(key, ix["targets"])
        p0, c0 = predict(src, x, device)
        w = dict(fams=[d], sev=k, regime=regime, b=b, y=y, p0=p0, c0=c0, pa={}, ca={})
        r0 = tm.source_rich(src, x, b, device, N_CLASSES)
        w["est"] = {"f0": ae.scores(r0["logits"], r0["aetta"])}
        for a in MENU:
            res = run_update(src, x, a, b, device)
            w["pa"][a], w["ca"][a] = res[0], res[1]
            w["est"][a] = ae.scores(res[2]["logits"], res[2]["aetta"])
        worlds.append(w)
        acc0 = np.mean(p0 == y)
        g = " ".join(f"{a}={np.mean(w['pa'][a] == y) - acc0:+.3f}" for a in MENU)
        print(f"[{len(worlds)}] {d} k{k} {regime} b{b} acc0={acc0:.3f} {g} {time.time() - t:.0f}s", flush=True)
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
    acc = {d: float(np.mean([np.mean(w["p0"] == w["y"]) for w in worlds
                             if w["regime"] == "uniform" and w["fams"][0] == d])) for d in TARGETS}
    acc_u = float(np.mean(list(acc.values())))
    print(f"{len(worlds)} of {len(order)} worlds -> {OUT}; f0 accuracy on the uniform worlds {acc_u:.3f} {acc}")
    json.dump({"n_worlds": len(worlds), "f0_accuracy_uniform": acc_u, "by_domain": acc}, open(F0_JSON, "w"), indent=1)
    lo, hi = F0_RANGE
    if not lo <= acc_u <= hi:
        raise SystemExit(f"sanity check failed: f0 accuracy outside [{lo}, {hi}] (protocol_domainnet.md)")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "index":
        make_index()
    elif len(sys.argv) > 1 and sys.argv[1] == "train":
        train()
    elif len(sys.argv) > 1 and sys.argv[1] == "merge":
        merge(int(sys.argv[2]))
    elif len(sys.argv) > 2:
        main(int(sys.argv[1]), int(sys.argv[2]))
    else:
        main()

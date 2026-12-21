"""Camelyon17-WILDS worlds for CAG: tumour detection in lymph-node patches, natural shift across hospitals.

Camelyon17-WILDS v1.0 has 455,954 patches (96 x 96) from 50 whole-slide images,
10 slides from each of 5 hospitals (centers), labelled tumour / normal.
  - f0: a ResNet-50 initialised from the torchvision ImageNet weights, last layer
    replaced by 2 outputs, trained on the WILDS training patches (split 0) of the
    training hospitals 0, 3 and 4, except two held-out slides per hospital: SGD
    1e-3, momentum 0.9, weight decay 1e-2, batch 32, 5 epochs, no augmentation
    (the WILDS ERM recipe, with an ImageNet ResNet-50 instead of a DenseNet-121
    trained from scratch); mixed precision. No early stopping, no tuning.
  - Held-out slides: in each training hospital, the two slides with the
    smallest crc32("slide<id>").
  - Worlds: every patch of the held-out slides and of hospitals 1 and 2 (never
    used for training). Patches of a slide are shuffled with a seed fixed by the
    slide and cut into worlds of M patches, at most CAP per slide; batch size 16
    or 64, alternating. Group: the hospital (fams = ["center<c>"]), so a
    held-out split tests on a hospital none of whose worlds is labelled.
  - Menu: the ten methods of imagenetc_build.py MENU_SET=all10 with the ImageNet
    learning rates scaled by b / 64; rich worlds (accuracy proxies stored).
Data: $CAMELYON (metadata.csv and patches/patient_<p>_node_<n>/patch_patient_<p>_node_<n>_x_<x>_y_<y>.png).
Steps:
  python camelyon_build.py index           # -> results/camelyon_index.json (metadata only)
  python camelyon_build.py train           # -> $F0, results/camelyon_f0.json (resumable per epoch)
  python camelyon_build.py [shard nshards] # worlds
  python camelyon_build.py merge nshards   # -> results/camelyon_rich_worlds.pkl
Environment: CAMELYON, RESNET50, F0, WORLD_SIZE (M, default 250), CAP (default 10),
EPOCHS (default 5), WORKERS, LIMIT (debugging: at most this many training patches and worlds).
"""
import csv
import json
import os
import pickle
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import acc_estimators as ae  # noqa: E402
import tta_modern as tm  # noqa: E402
from resnet_imagenet import ResNet50  # noqa: E402

DATA = Path(os.environ.get("CAMELYON", ROOT.parents[1] / "data" / "camelyon17_v1.0"))
IMAGENET_WEIGHTS = Path(os.environ.get("RESNET50", ROOT.parents[1] / "data" / "weights" / "resnet50_imagenet.pth"))
F0 = Path(os.environ.get("F0", ROOT.parents[1] / "data" / "weights" / "camelyon_r50_erm.pt"))
INDEX = ROOT / "results" / "camelyon_index.json"
OUT = ROOT / "results" / "camelyon_rich_worlds.pkl"
N_CLASSES = 2
M = int(os.environ.get("WORLD_SIZE", 250))
CAP = int(os.environ.get("CAP", 10))
EPOCHS = int(os.environ.get("EPOCHS", 5))
LIMIT = int(os.environ.get("LIMIT", 0))
TRAIN_CENTERS = (0, 3, 4)
HELD_PER_CENTER = 2
MENU = ["bn", "tent", "tent_hi", "pl", "eata", "sar", "deyo", "lame", "t3a", "cotta"]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]
tm.RICH = True


def h(s):
    return zlib.crc32(str(s).encode())


def patch_path(r):
    p, n = r["patient"], r["node"]
    return f"patches/patient_{p}_node_{n}/patch_patient_{p}_node_{n}_x_{r['x_coord']}_y_{r['y_coord']}.png"


def read_metadata():
    with open(DATA / "metadata.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    need = {"patient", "node", "x_coord", "y_coord", "tumor", "slide", "center", "split"}
    if not need <= set(rows[0]):
        raise ValueError(f"unexpected metadata.csv columns: {sorted(rows[0])}")
    for r in rows:
        r["slide"], r["center"], r["split"], r["tumor"] = (int(r[k]) for k in ("slide", "center", "split", "tumor"))
    return rows


def build_index():
    rows = read_metadata()
    slides = {}
    for r in rows:
        slides.setdefault(r["center"], set()).add(r["slide"])
    held = {s for c in TRAIN_CENTERS for s in sorted(slides[c], key=lambda s: h(f"slide{s}"))[:HELD_PER_CENTER]}
    f0_train = [(patch_path(r), r["tumor"]) for r in rows
                if r["center"] in TRAIN_CENTERS and r["split"] == 0 and r["slide"] not in held]
    id_val = [(patch_path(r), r["tumor"]) for r in rows
              if r["center"] in TRAIN_CENTERS and r["split"] == 1 and r["slide"] not in held]
    pool = {}
    for r in rows:
        if r["slide"] in held or r["center"] not in TRAIN_CENTERS:
            pool.setdefault((r["center"], r["slide"]), []).append(r)
    worlds = []
    for (c, s), rs in sorted(pool.items()):
        rs.sort(key=patch_path)
        order = np.random.default_rng(h(f"slide{s}")).permutation(len(rs))
        for k in range(min(len(rs) // M, CAP)):
            chunk = [rs[i] for i in order[k * M:(k + 1) * M]]
            worlds.append({"center": c, "slide": s, "chunk": k, "origin": "heldout_slide" if s in held else "ood_center",
                           "b": 16 if (s + k) % 2 == 0 else 64,
                           "files": [patch_path(r) for r in chunk], "y": [r["tumor"] for r in chunk]})
    info = {"n_patches": len(rows), "held_slides": sorted(held), "n_f0_train": len(f0_train),
            "n_id_val": len(id_val), "n_worlds": len(worlds),
            "worlds_by_center": {str(c): sum(w["center"] == c for w in worlds) for c in range(5)},
            "tumour_share_by_center": {str(c): float(np.mean([y for w in worlds if w["center"] == c for y in w["y"]]))
                                       for c in range(5) if any(w["center"] == c for w in worlds)}}
    rng = np.random.default_rng(0)
    ood = [(w["files"][i], w["y"][i]) for w in worlds if w["origin"] == "ood_center" for i in range(len(w["y"]))]
    checks = {"id_val": [id_val[i] for i in rng.choice(len(id_val), min(5000, len(id_val)), replace=False)],
              "ood": [ood[i] for i in rng.choice(len(ood), min(5000, len(ood)), replace=False)]}
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"info": info, "f0_train": f0_train, "checks": checks, "worlds": worlds}, open(INDEX, "w"))
    print(json.dumps(info, indent=1))


def load_index():
    return json.load(open(INDEX))


def load_image(fn):
    im = Image.open(DATA / fn).convert("RGB")
    return ((np.asarray(im, np.float32).transpose(2, 0, 1) / 255.0 - MEAN) / STD).astype(np.float32)


class Patches(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        fn, y = self.items[i]
        return torch.from_numpy(load_image(fn)), y


def accuracy(net, items, device):
    loader = torch.utils.data.DataLoader(Patches(items), batch_size=256, num_workers=int(os.environ.get("WORKERS", 4)))
    net.eval()
    correct = 0
    with torch.no_grad():
        for x, y in loader:
            correct += (net(x.to(device)).argmax(1).cpu() == y).sum().item()
    return correct / len(items)


def train():
    ix = load_index()
    items = ix["f0_train"][:LIMIT] if LIMIT else ix["f0_train"]
    if not (DATA / items[0][0]).exists():
        raise FileNotFoundError(f"patch not found: {DATA / items[0][0]}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    net = ResNet50()
    net.load_state_dict(torch.load(IMAGENET_WEIGHTS, map_location="cpu", weights_only=True), strict=True)
    net.fc = nn.Linear(2048, N_CLASSES)
    net = net.to(device)
    opt = torch.optim.SGD(net.parameters(), lr=1e-3, momentum=0.9, weight_decay=1e-2)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    ckpt = F0.with_suffix(".ckpt")
    start, log = 0, []
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        start, log = int(state["epoch"]), json.loads(state["log"])
    gen = torch.Generator().manual_seed(0)
    loader = torch.utils.data.DataLoader(Patches(items), batch_size=32, shuffle=True, generator=gen,
                                         num_workers=int(os.environ.get("WORKERS", 4)), drop_last=False,
                                         pin_memory=device == "cuda")
    for ep in range(start, EPOCHS):
        gen.manual_seed(ep)
        net.train()
        t, tot, n, correct = time.time(), 0.0, 0, 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                out = net(x)
                loss = nn.functional.cross_entropy(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(y)
            n += len(y)
            correct += (out.argmax(1) == y).sum().item()
        log.append({"epoch": ep + 1, "loss": tot / n, "train_acc": correct / n, "seconds": time.time() - t})
        print(json.dumps(log[-1]), flush=True)
        F0.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1, "log": json.dumps(log)}, ckpt)
    acc = {k: accuracy(net, v, device) for k, v in ix["checks"].items()}
    print("f0 accuracy", acc, flush=True)
    torch.save(net.cpu().state_dict(), F0)
    json.dump({"epochs": EPOCHS, "n_images": len(items), "accuracy": acc, "log": log},
              open(ROOT / "results" / "camelyon_f0.json", "w"), indent=1)
    if acc["id_val"] < 0.85:
        raise SystemExit("sanity check failed: in-distribution accuracy below 0.85 (protocol_camelyon.md)")


def source_model():
    net = ResNet50(num_classes=N_CLASSES)
    net.load_state_dict(torch.load(F0, map_location="cpu", weights_only=True), strict=True)
    return net.eval()


def predict(net, x, device, bs=250):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            out.append(torch.softmax(net(torch.tensor(x[i:i + bs]).to(device)), 1).cpu().numpy())
    p = np.concatenate(out)
    return p.argmax(1), p.max(1)


def run_update(src, x, a, b, device):
    lrs = {k: (kind, lr * b / 64) for k, (kind, lr) in tm.LR_IMAGENET.items()}
    return tm.run(src, x, a, b, device, N_CLASSES, lrs)


def key_of(w):
    return (w["slide"], w["chunk"])


def shard_path(shard, nshards):
    return OUT if nshards == 1 else OUT.with_name(f"{OUT.stem}.{shard}of{nshards}.pkl")


def build(shard=0, nshards=1):
    out = shard_path(shard, nshards)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    src = source_model().to(device)
    spec = load_index()["worlds"]
    worlds = pickle.load(open(out, "rb")) if out.exists() else []
    done = {key_of(w) for w in worlds}
    todo = [s for s in spec[shard::nshards] if key_of(s) not in done]
    if LIMIT:
        todo = todo[:LIMIT]
    t = time.time()
    for s in todo:
        x = np.stack([load_image(fn) for fn in s["files"]])
        y = np.array(s["y"])
        b = s["b"]
        p0, c0 = predict(src, x, device)
        w = dict(fams=[f"center{s['center']}"], center=s["center"], slide=s["slide"], chunk=s["chunk"],
                 origin=s["origin"], sev=0, regime="natural", b=b, y=y, p0=p0, c0=c0, pa={}, ca={})
        r0 = tm.source_rich(src, x, b, device, N_CLASSES)
        w["est"] = {"f0": ae.scores(r0["logits"], r0["aetta"])}
        for a in MENU:
            res = run_update(src, x, a, b, device)
            w["pa"][a], w["ca"][a] = res[0], res[1]
            w["est"][a] = ae.scores(res[2]["logits"], res[2]["aetta"])
        worlds.append(w)
        acc0 = np.mean(p0 == y)
        g = " ".join(f"{a}={np.mean(w['pa'][a] == y) - acc0:+.3f}" for a in MENU)
        print(f"[{len(worlds)}] center{s['center']} slide{s['slide']}/{s['chunk']} b{b} acc0={acc0:.3f} {g} "
              f"{time.time() - t:.0f}s", flush=True)
        with open(f"{out}.part", "wb") as f:
            pickle.dump(worlds, f)
        os.replace(f"{out}.part", out)
    pickle.dump(worlds, open(out, "wb"))


def merge(nshards):
    order = {key_of(s): i for i, s in enumerate(load_index()["worlds"])}
    worlds = []
    for s in range(nshards):
        worlds += pickle.load(open(shard_path(s, nshards), "rb"))
    worlds.sort(key=lambda w: order[key_of(w)])
    if len({key_of(w) for w in worlds}) != len(worlds):
        raise ValueError("duplicate worlds")
    pickle.dump(worlds, open(OUT, "wb"))
    print(f"{len(worlds)} of {len(order)} worlds -> {OUT}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "index":
        build_index()
    elif cmd == "train":
        train()
    elif cmd == "merge":
        merge(int(sys.argv[2]))
    elif len(sys.argv) > 2:
        build(int(sys.argv[1]), int(sys.argv[2]))
    else:
        build()

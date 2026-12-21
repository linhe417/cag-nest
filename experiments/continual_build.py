"""Continual test-time adaptation streams for CAG: the model is never reset within a stream.

Every stream visits the 15 corruptions once, in its own random order, at one severity
(3 or 5) and one batch size (16 or 64), with SEGMENT images (default 1024) per
corruption drawn without replacement from the test images of that corruption and
severity, in random class order. Every update runs over the whole stream without
reset (state, optimiser and moving averages carry over from one corruption to the
next), as in the continual protocols of CoTTA, RDumb and ROID. The stream is then cut
into its 15 corruption segments, and each segment is one world: its predictions are
those the update made while passing through that segment. f0 is the source model,
which does not change. Streams alternate (severity, batch) over (3, 16), (5, 16),
(3, 64), (5, 64).

Datasets (DATASET): cifar10 (ResNet-20 of cifar10c_modern.py), cifar100 (the
CIFAR-100 ResNet of cifar10c_modern.py DATASET=cifar100: $CIFAR100_WEIGHTS, depth
$CIFAR100_DEPTH) and imagenet (torchvision ResNet-50, $RESNET50; images of ImageNet-C
as in imagenetc_build.py). Learning rates: those of cifar10c_modern.py on CIFAR and
of imagenetc_build.py on ImageNet (scaled by b / 64).
Menu: bn, tent, tent_hi, pl, eata, sar, deyo, lame, t3a, cotta (the ten methods of
MENU_SET=all10) plus rdumb, roid and rmt (tta_modern.py). bn and lame keep no state,
so they behave as in the episodic worlds. The accuracy proxies of RICH=1 are stored
for every segment (w["est"]); the AETTA estimate of a segment is the moving average
of the stream over the batches of that segment.
World fields as in imagenetc_build.py plus stream (index) and pos (0-14, place of the
segment in the stream); fams = [corruption], regime = "uniform".

Usage:  python continual_build.py [shard nshards]     (streams shard::nshards)
        python continual_build.py merge nshards
Output: results/continual_<dataset>_rich_worlds.pkl and
        results/continual_<dataset>_summary.json (accuracy by method and stream position)
Environment: DATASET, STREAMS (default 80 on CIFAR, 40 on ImageNet), SEGMENT,
CIFAR10C, CIFAR100C (directories of <corruption>.npy and labels.npy), IMAGENET_C,
CIFAR10_WEIGHTS, CIFAR100_WEIGHTS, CIFAR100_DEPTH (default 26), RESNET50,
LOAD_THREADS (image decoding threads, default 8), LIMIT (debugging: at most this many
streams per shard, and at most LIMIT_SEGMENTS segments per stream if set).
"""
import json
import os
import pickle
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import acc_estimators as ae  # noqa: E402
import tta_modern as tm  # noqa: E402

DATASET = os.environ.get("DATASET", "cifar10")
if DATASET not in ("cifar10", "cifar100", "imagenet"):
    raise ValueError(f"unknown DATASET {DATASET}")
CORR = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
        "motion_blur", "zoom_blur", "snow", "frost", "fog", "brightness", "contrast",
        "elastic_transform", "pixelate", "jpeg_compression"]
MENU = ["bn", "tent", "tent_hi", "pl", "eata", "sar", "deyo", "lame", "t3a", "cotta", "rdumb", "roid", "rmt"]
IMAGENET = DATASET == "imagenet"
STREAMS = int(os.environ.get("STREAMS", 40 if IMAGENET else 80))
SEGMENT = int(os.environ.get("SEGMENT", 1024))
TYPES = [(2, 16), (4, 16), (2, 64), (4, 64)]  # (severity index, batch size)
LIMIT = int(os.environ.get("LIMIT", 0))
LIMIT_SEGMENTS = int(os.environ.get("LIMIT_SEGMENTS", 0))
OUT = ROOT / "results" / f"continual_{DATASET}_rich_worlds.pkl"
SUMMARY = ROOT / "results" / f"continual_{DATASET}_summary.json"
DATA_ROOT = ROOT.parents[1] / "data"
if DATASET == "cifar10":
    DATA = Path(os.environ.get("CIFAR10C", DATA_ROOT / "cifar10c_download" / "CIFAR-10-C"))
    WEIGHTS = Path(os.environ.get("CIFAR10_WEIGHTS", ROOT / "data" / "weights" / "cifar10_resnet20-4118986f.pt"))
    DEPTH, N_CLASSES = 20, 10
    MEAN, STD = [0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010]
    F0_RANGE = (0.35, 0.85)
elif DATASET == "cifar100":
    DATA = Path(os.environ.get("CIFAR100C", DATA_ROOT / "cifar100c_download" / "CIFAR-100-C"))
    WEIGHTS = Path(os.environ.get("CIFAR100_WEIGHTS", DATA_ROOT / "weights" / "cifar100_resnet26.pt"))
    DEPTH, N_CLASSES = int(os.environ.get("CIFAR100_DEPTH", 26)), 100
    MEAN, STD = [0.5071, 0.4865, 0.4409], [0.2673, 0.2564, 0.2762]
    F0_RANGE = (0.15, 0.70)
else:
    DATA = Path(os.environ.get("IMAGENET_C", DATA_ROOT / "imagenet-c"))
    WEIGHTS = Path(os.environ.get("RESNET50", DATA_ROOT / "weights" / "resnet50_imagenet.pth"))
    N_CLASSES = 1000
    MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    F0_RANGE = (0.12, 0.50)
MEAN = np.array(MEAN, np.float32)[:, None, None]
STD = np.array(STD, np.float32)[:, None, None]
tm.RICH = True


class Stream:
    """Images of a stream kept as uint8 (N, H, W, 3); slices are returned normalised (N, 3, H, W)."""

    def __init__(self, u8):
        self.u8 = u8

    def __len__(self):
        return len(self.u8)

    def __getitem__(self, s):
        x = self.u8[s].astype(np.float32).transpose(0, 3, 1, 2) / 255.0
        return ((x - MEAN) / STD).astype(np.float32)


def stream_spec(s):
    """Corruption order, severity index and batch size of stream s (deterministic in s)."""
    rng = np.random.default_rng(zlib.crc32(repr(("continual", DATASET, s)).encode()))
    order = [int(c) for c in rng.permutation(len(CORR))]
    sev, b = TYPES[s % len(TYPES)]
    return order, sev, b, rng


def imagenet_index(c, sev):
    root = DATA / c / str(sev + 1)
    wnids = sorted(p.name for p in root.iterdir() if p.is_dir())
    if len(wnids) != N_CLASSES:
        raise ValueError(f"{root}: expected {N_CLASSES} class folders, found {len(wnids)}")
    items = []
    for k, wn in enumerate(wnids):
        items += [(p, k) for p in sorted((root / wn).glob("*.JPEG"))]
    return items


def load_jpeg(path):
    im = Image.open(path).convert("RGB")
    if im.size != (224, 224):
        raise ValueError(f"{path}: expected a 224 x 224 image, found {im.size}")
    return np.asarray(im, np.uint8)


def stream_data(s, cache):
    """uint8 images, labels and segment corruptions of stream s."""
    order, sev, b, rng = stream_spec(s)
    if LIMIT_SEGMENTS:
        order = order[:LIMIT_SEGMENTS]
    xs, ys = [], []
    for c in order:
        name = CORR[c]
        if IMAGENET:
            items = cache.setdefault((name, sev), imagenet_index(name, sev))
            sel = rng.choice(len(items), SEGMENT, replace=False)
            with ThreadPoolExecutor(int(os.environ.get("LOAD_THREADS", 8))) as ex:
                xs.append(np.stack(list(ex.map(load_jpeg, [items[i][0] for i in sel]))))
            ys.append(np.array([items[i][1] for i in sel]))
        else:
            arr = cache.setdefault(name, np.load(DATA / f"{name}.npy", mmap_mode="r"))
            labels = cache.setdefault("labels", np.load(DATA / "labels.npy"))
            sel = sev * 10000 + rng.choice(10000, SEGMENT, replace=False)
            xs.append(np.asarray(arr[np.sort(sel)])[np.argsort(np.argsort(sel))])
            ys.append(labels[sel])
    return Stream(np.concatenate(xs)), np.concatenate(ys), [CORR[c] for c in order], sev, b


def source_model():
    if IMAGENET:
        from resnet_imagenet import resnet50
        return resnet50(WEIGHTS)
    from resnet_cifar import cifar_resnet
    return cifar_resnet(WEIGHTS, DEPTH, N_CLASSES)


def run_update(src, x, a, b, device):
    if IMAGENET:
        lrs = {k: (kind, lr * b / 64) for k, (kind, lr) in tm.LR_IMAGENET.items()}
        return tm.run(src, x, a, b, device, N_CLASSES, lrs)
    return tm.run(src, x, a, b, device, N_CLASSES)


def predict(net, x, device, bs=256):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            out.append(torch.softmax(net(torch.tensor(x[i:i + bs]).to(device)), 1).cpu().numpy())
    p = np.concatenate(out)
    return p.argmax(1), p.max(1)


def segment_aetta(rich, j, b):
    """AETTA estimate of segment j: the stream's moving average over the batches of the segment."""
    per = SEGMENT // b
    ema, ns = rich["aetta_ema"][j * per:(j + 1) * per], rich["ns"][j * per:(j + 1) * per]
    return float(np.average(ema, weights=ns))


def build_stream(s, src, device, cache):
    x, y, fams, sev, b = stream_data(s, cache)
    worlds = []
    for j, c in enumerate(fams):
        lo, hi = j * SEGMENT, (j + 1) * SEGMENT
        xj = x[lo:hi]
        p0, c0 = predict(src, xj, device)
        r0 = tm.source_rich(src, xj, b, device, N_CLASSES)
        worlds.append(dict(fams=[c], sev=sev, regime="uniform", b=b, stream=s, pos=j, y=y[lo:hi], p0=p0, c0=c0,
                           pa={}, ca={}, est={"f0": ae.scores(r0["logits"], r0["aetta"])}))
    for a in MENU:
        pa, ca, rich = run_update(src, x, a, b, device)
        for j, w in enumerate(worlds):
            lo, hi = j * SEGMENT, (j + 1) * SEGMENT
            w["pa"][a], w["ca"][a] = pa[lo:hi], ca[lo:hi]
            w["est"][a] = ae.scores(rich["logits"][lo:hi], segment_aetta(rich, j, b))
    return worlds


def shard_path(shard, nshards):
    return OUT if nshards == 1 else OUT.with_name(f"{OUT.stem}.{shard}of{nshards}.pkl")


def main(shard=0, nshards=1):
    if SEGMENT % 64 or SEGMENT % 16:
        raise ValueError("SEGMENT must be a multiple of 64")
    out = shard_path(shard, nshards)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    src = source_model().to(device).eval()
    worlds = pickle.load(open(out, "rb")) if out.exists() else []
    done = {w["stream"] for w in worlds}
    todo = [s for s in range(STREAMS)[shard::nshards] if s not in done]
    if LIMIT:
        todo = todo[:LIMIT]
    cache, t = {}, time.time()
    for s in todo:
        ws = build_stream(s, src, device, cache)
        worlds += ws
        acc0 = np.mean([np.mean(w["p0"] == w["y"]) for w in ws])
        g = " ".join(f"{a}={np.mean([np.mean(w['pa'][a] == w['y']) for w in ws]) - acc0:+.3f}" for a in MENU)
        print(f"[stream {s}] sev{ws[0]['sev'] + 1} b{ws[0]['b']} acc0={acc0:.3f} {g} {time.time() - t:.0f}s",
              flush=True)
        pickle.dump(worlds, open(out.with_suffix(".tmp"), "wb"))
        out.with_suffix(".tmp").replace(out)


def summary(worlds):
    """Mean accuracy of f0 and every update by stream position (thirds of the stream)."""
    out = {"n_worlds": len(worlds), "n_streams": len({w["stream"] for w in worlds})}
    n_pos = max(w["pos"] for w in worlds) + 1
    thirds = {"first": range(0, n_pos // 3), "middle": range(n_pos // 3, 2 * n_pos // 3),
              "last": range(2 * n_pos // 3, n_pos)}
    for name, models in [("f0", None)] + [(a, a) for a in MENU]:
        acc = lambda w: np.mean((w["p0"] if models is None else w["pa"][models]) == w["y"])  # noqa: E731
        out[name] = {"all": float(np.mean([acc(w) for w in worlds]))}
        for part, rng in thirds.items():
            out[name][part] = float(np.mean([acc(w) for w in worlds if w["pos"] in rng]))
    return out


def merge(nshards):
    worlds = []
    for s in range(nshards):
        worlds += pickle.load(open(shard_path(s, nshards), "rb"))
    worlds.sort(key=lambda w: (w["stream"], w["pos"]))
    if len({(w["stream"], w["pos"]) for w in worlds}) != len(worlds):
        raise ValueError("duplicate worlds")
    pickle.dump(worlds, open(OUT, "wb"))
    info = summary(worlds)
    json.dump(info, open(SUMMARY, "w"), indent=1)
    print(f"{len(worlds)} worlds ({info['n_streams']} of {STREAMS} streams) -> {OUT}")
    print(json.dumps({k: v for k, v in info.items() if isinstance(v, dict)}, indent=None))
    lo, hi = F0_RANGE
    if not lo <= info["f0"]["all"] <= hi:
        raise SystemExit(f"sanity check failed: f0 accuracy {info['f0']['all']:.3f} outside [{lo}, {hi}]")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "merge":
        merge(int(sys.argv[2]))
    elif len(sys.argv) > 2:
        main(int(sys.argv[1]), int(sys.argv[2]))
    else:
        main()

"""CIFAR-10-C worlds with augmentation-consistency signals.

Same world grid and updates as cifar10c.py (15 corruptions x 5 severities x
{uniform, skewed} x batch {16, 128}, 1000 images, updates bn/tent/tent_hi/pl),
with a deterministic seed per world. In addition to the usual predictions, the
source model and every adapted model also predict three augmented views of
each image (horizontal flip, 3-pixel shifts right and down). For an adapted
model the views are predicted with the state reached after adapting on the
current mini-batch, so no extra adaptation is done on augmented images.
Stored per world: p0aug (3 x m), paaug[a] (3 x m).
Usage: python aug_build.py [workers]
"""
import os
import pickle
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
DATA = ROOT.parents[1] / "data" / "cifar10c_download" / "CIFAR-10-C"
OUT = ROOT / "results" / "cifar10c_aug_worlds.pkl"
CORR = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
        "motion_blur", "zoom_blur", "snow", "frost", "fog", "brightness", "contrast",
        "elastic_transform", "pixelate", "jpeg_compression"]
MEAN = np.array([0.4914, 0.4822, 0.4465], np.float32)[:, None, None]
STD = np.array([0.2023, 0.1994, 0.2010], np.float32)[:, None, None]
N = 1000
MENU = ["bn", "tent", "tent_hi", "pl"]


def views(xb):
    import torch
    return [torch.flip(xb, [3]), torch.roll(xb, 3, 3), torch.roll(xb, 3, 2)]


def source_preds(src, x):
    import torch
    import torch.nn.functional as F
    with torch.no_grad():
        xt = torch.tensor(x)
        p = F.softmax(src(xt), 1).numpy()
        aug = [F.softmax(src(v), 1).numpy().argmax(1) for v in views(xt)]
    return p.argmax(1), p.max(1), np.stack(aug)


def adapted_preds(src, x, action, b):
    import copy
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import digits_c as dc
    net = copy.deepcopy(src)
    net.train()
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = 0.0
    for p in net.parameters():
        p.requires_grad_(False)
    opt = None
    if action != "bn":
        for p in dc.bn_params(net):
            p.requires_grad_(True)
        opt = torch.optim.Adam(dc.bn_params(net), {"tent": 1e-3, "tent_hi": 2e-2, "pl": 5e-3}[action])
    preds, confs, augs = [], [], []
    xt = torch.tensor(x)
    for i in range(0, len(xt), b):
        xb = xt[i:i + b]
        if len(xb) < 2:
            xb = xt[max(0, i - 1):i + b]
        if opt is not None:
            logits = net(xb)
            if action.startswith("tent"):
                loss = -(F.softmax(logits, 1) * F.log_softmax(logits, 1)).sum(1).mean()
            else:
                pr = F.softmax(logits, 1)
                keep = pr.max(1).values > 0.9
                loss = F.cross_entropy(logits[keep], pr.argmax(1)[keep]) if keep.any() else logits.sum() * 0
            opt.zero_grad(); loss.backward(); opt.step()
        n_new = min(b, len(xt) - i)
        with torch.no_grad():
            pr = F.softmax(net(xb), 1).numpy()
            av = [F.softmax(net(v), 1).numpy().argmax(1)[-n_new:] for v in views(xb)]
        preds.append(pr.argmax(1)[-n_new:]); confs.append(pr.max(1)[-n_new:]); augs.append(np.stack(av))
    return np.concatenate(preds), np.concatenate(confs), np.concatenate(augs, 1)


def one(key):
    import torch
    torch.set_num_threads(1)
    import digits_c as dc
    from resnet_cifar import resnet20
    c, sev, regime, b = key
    src = resnet20(ROOT / "data" / "weights" / "cifar10_resnet20-4118986f.pt")
    src.eval()
    labels = np.load(DATA / "labels.npy")
    arr = np.load(DATA / f"{c}.npy", mmap_mode="r")
    rng = np.random.default_rng(zlib.crc32(repr(key).encode()))
    ys = labels[sev * 10000:(sev + 1) * 10000]
    idx = dc.resample_prior(len(ys), ys, regime, rng)[:N]
    x = np.asarray(arr[sev * 10000 + idx])
    x = ((x.transpose(0, 3, 1, 2) / 255.0 - MEAN) / STD).astype(np.float32)
    p0, c0, p0aug = source_preds(src, x)
    w = dict(fams=[c], sev=sev, regime=regime, b=b, y=ys[idx], p0=p0, c0=c0, p0aug=p0aug,
             pa={}, ca={}, paaug={})
    for a in MENU:
        w["pa"][a], w["ca"][a], w["paaug"][a] = adapted_preds(src, x, a, b)
    return w


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    keys = [(c, s, r, b) for c in CORR for s in range(5) for r in ["uniform", "skewed"] for b in [16, 128]]
    t = time.time()
    worlds = []
    with Pool(workers) as pool:
        for w in pool.imap(one, keys):
            worlds.append(w)
            g = " ".join(f"{a}={np.mean(w['pa'][a] == w['y']) - np.mean(w['p0'] == w['y']):+.3f}" for a in MENU)
            print(f"[{len(worlds)}/{len(keys)}] {w['fams'][0]} s{w['sev'] + 1} {w['regime']} b{w['b']} {g} "
                  f"{time.time() - t:.0f}s", flush=True)
            if len(worlds) % 20 == 0:
                pickle.dump(worlds, open(OUT, "wb"))
    pickle.dump(worlds, open(OUT, "wb"))


if __name__ == "__main__":
    main()

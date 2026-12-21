"""Build independent shift domains on Digits.

A domain combines one or two corruptions from 16 families at a continuous
severity, a random class prior and a random batch size.
Update menus:
    tta      bn, tent, tent_hi, pl
    replace  logreg, svm, rf, mlp, cnn_aug
Output: results/meta_worlds.pkl
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
import digits_c as dc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
N_DOMAINS = int(sys.argv[1]) if (__name__ == "__main__" and len(sys.argv) > 1) else 400

PHOTO = ["noise", "speckle", "saltpepper", "blur", "contrast", "brightness",
         "gamma", "posterize", "pixelate", "cutout"]
GEOM = ["shift_x", "shift_y", "rotate", "shear", "zoom", "dilate"]
FAMILIES = PHOTO + GEOM


def op(x, fam, u, rng):
    """Apply one corruption with severity u in [0, 1] to (N,1,8,8) in [0,1]."""
    x = x.copy()
    if fam == "noise":
        x += rng.normal(0, 0.1 + 0.4 * u, x.shape)
    elif fam == "speckle":
        x *= 1 + rng.normal(0, 0.2 + 0.8 * u, x.shape)
    elif fam == "saltpepper":
        p = 0.03 + 0.2 * u; r = rng.random(x.shape)
        x[r < p / 2] = 0; x[r > 1 - p / 2] = 1
    elif fam == "blur":
        x = ndimage.gaussian_filter(x, (0, 0, 0.4 + 0.9 * u, 0.4 + 0.9 * u))
    elif fam == "contrast":
        mu = x.mean((2, 3), keepdims=True); x = (x - mu) * (0.6 - 0.45 * u) + mu
    elif fam == "brightness":
        x += 0.15 + 0.5 * u
    elif fam == "gamma":
        x = np.clip(x, 0, 1) ** (1.5 + 2.5 * u)
    elif fam == "posterize":
        lv = max(2, int(round(5 - 3 * u))); x = np.round(np.clip(x, 0, 1) * (lv - 1)) / (lv - 1)
    elif fam == "pixelate":
        k = 2 if u < 0.6 else 4
        x = x.reshape(len(x), 1, 8 // k, k, 8 // k, k).mean((3, 5)).repeat(k, 2).repeat(k, 3)
    elif fam == "cutout":
        s = 2 + int(3 * u)
        for i in range(len(x)):
            r0, c0 = rng.integers(0, 9 - s, 2); x[i, :, r0:r0 + s, c0:c0 + s] = 0
    elif fam == "shift_x":
        x = np.roll(x, 1 + int(2.99 * u), axis=3)
    elif fam == "shift_y":
        x = np.roll(x, 1 + int(2.99 * u), axis=2)
    elif fam == "rotate":
        a = (10 + 40 * u) * rng.choice([-1, 1])
        x = ndimage.rotate(x, a, axes=(2, 3), reshape=False, order=1)
    elif fam == "shear":
        s = (0.2 + 0.5 * u) * rng.choice([-1, 1])
        x = np.stack([ndimage.affine_transform(i[0], [[1, s], [0, 1]], offset=[-s * 3.5, 0], order=1)[None] for i in x])
    elif fam == "zoom":
        z = 1.15 + 0.5 * u
        x = np.stack([ndimage.affine_transform(i[0], [[1 / z, 0], [0, 1 / z]],
                                               offset=[3.5 - 3.5 / z] * 2, order=1)[None] for i in x])
    elif fam == "dilate":
        x = ndimage.grey_dilation(x, size=(1, 1, 2, 2)) if u < 0.5 else ndimage.grey_dilation(x, size=(1, 1, 3, 3))
    return np.clip(x, 0, 1.5).astype(np.float32)


def train_replacements(xtr, ytr, src):
    flat = xtr.reshape(len(xtr), -1)
    models = {
        "logreg": LogisticRegression(max_iter=2000, C=1.0).fit(flat, ytr),
        "svm": SVC(probability=True, gamma="scale", random_state=0).fit(flat, ytr),
        "rf": RandomForestClassifier(300, random_state=0).fit(flat, ytr),
        "mlp": MLPClassifier((128,), max_iter=800, random_state=0).fit(flat, ytr),
    }
    # CNN trained with corruption augmentation
    rng = np.random.default_rng(1)
    aug = np.concatenate([xtr] + [op(xtr, f, rng.random(), rng) for f in ["noise", "blur", "contrast"]])
    cnn = dc.train_source(aug, np.tile(ytr, 4), seed=1)
    return models, cnn


def predict_replacements(models, cnn, x):
    flat = x.reshape(len(x), -1)
    out = {}
    for k, m in models.items():
        p = m.predict_proba(flat); out[k] = (p.argmax(1), p.max(1))
    out["cnn_aug"] = dc.predict(cnn, x)
    return out


def main():
    xtr, ytr, xs, ys, xtgt, ytgt = dc.load()
    src = dc.train_source(xtr, ytr)
    models, cnn = train_replacements(xtr, ytr, src)
    rng = np.random.default_rng(2026)
    worlds, t = [], time.time()
    for j in range(N_DOMAINS):
        fams = list(rng.choice(FAMILIES, size=rng.choice([1, 2], p=[0.6, 0.4]), replace=False))
        conc = rng.choice([None, 5.0, 1.0, 0.3])
        b = int(rng.choice([8, 16, 32, 64, 128]))
        if conc is None:
            idx = rng.permutation(len(ytgt))
        else:
            w = rng.dirichlet(np.full(10, conc)); p = w[ytgt] / w[ytgt].sum()
            idx = rng.choice(len(ytgt), len(ytgt), replace=True, p=p)
        x, y = xtgt[idx], ytgt[idx]
        sev = []
        for f in fams:
            u = rng.random(); sev.append(float(u)); x = op(x, f, u, rng)
        p0, c0 = dc.predict(src, x)
        w = dict(id=j, fams=fams, sev=sev, conc=conc, b=b, y=y, p0=p0, c0=c0,
                 geom=any(f in GEOM for f in fams), pa={}, ca={})
        for a in dc.ACTIONS:
            w["pa"][a], w["ca"][a] = dc.run_action(src, x, a, b)
        for a, (pr, cf) in predict_replacements(models, cnn, x).items():
            w["pa"][a], w["ca"][a] = pr, cf
        worlds.append(w)
        if (j + 1) % 25 == 0:
            print(f"[{j + 1}/{N_DOMAINS}] {time.time() - t:.0f}s", flush=True)
    pickle.dump(worlds, open(ROOT / "results" / "meta_worlds.pkl", "wb"))
    print("done", flush=True)


if __name__ == "__main__":
    main()

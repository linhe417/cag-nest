"""Digits-C pilot (CPU).

Worlds: corruption x severity x class prior x batch size x seed.
Updates: BN-Adapt, Tent (two learning rates), pseudo-labelling.
The reference for a world is built from labelled worlds of the other
corruptions.
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cag import certify, consensus_strata, reference_counts, merge_counts, patterns  # noqa: E402

torch.set_num_threads(1)
import pickle, time
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
ALPHA = 0.1
GAMMAS = [1.0, 1.25, 1.5, 2.0]


# ---------------------------------------------------------------- data
def load():
    d = load_digits()
    x = (d.images / 16.0).astype(np.float32)[:, None]
    y = d.target
    xtr, xrest, ytr, yrest = train_test_split(x, y, train_size=900, stratify=y, random_state=0)
    xsrc, xtgt, ysrc, ytgt = train_test_split(xrest, yrest, train_size=300, stratify=yrest, random_state=0)
    return xtr, ytr, xsrc, ysrc, xtgt, ytgt


def corrupt(x, kind, sev, rng):
    x = x.copy()
    if kind == "noise":
        x = x + rng.normal(0, [0.15, 0.3, 0.45][sev], x.shape)
    elif kind == "blur":
        x = np.stack([ndimage.gaussian_filter(i, [0, 0.6, 0.9, 1.2][sev + 1]) for i in x])
    elif kind == "contrast":
        c = [0.5, 0.3, 0.15][sev]
        x = (x - x.mean((2, 3), keepdims=True)) * c + x.mean((2, 3), keepdims=True)
    elif kind == "saltpepper":
        p = [0.05, 0.12, 0.2][sev]
        u = rng.random(x.shape)
        x[u < p / 2] = 0.0
        x[u > 1 - p / 2] = 1.0
    elif kind == "shift":
        k = [1, 2, 3][sev]
        x = np.roll(x, k, axis=3)
    elif kind == "rotate":
        a = [15, 30, 45][sev]
        x = np.stack([ndimage.rotate(i, a, axes=(1, 2), reshape=False, order=1) for i in x])
    elif kind == "brightness":
        x = x + [0.2, 0.4, 0.6][sev]
    return np.clip(x, 0, 1.5).astype(np.float32)


def resample_prior(n, y, regime, rng):
    if regime == "uniform":
        return rng.permutation(n)
    w = rng.dirichlet(np.full(10, 0.4))
    p = w[y] / w[y].sum()
    return rng.choice(n, size=n, replace=True, p=p)


# ---------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 32, 3, padding=1); self.b1 = nn.BatchNorm2d(32)
        self.c2 = nn.Conv2d(32, 64, 3, padding=1); self.b2 = nn.BatchNorm2d(64)
        self.fc = nn.Linear(64 * 4 * 4, 10)

    def forward(self, x):
        x = F.relu(self.b1(self.c1(x)))
        x = F.max_pool2d(F.relu(self.b2(self.c2(x))), 2)
        return self.fc(x.flatten(1))


def train_source(xtr, ytr, seed=0):
    torch.manual_seed(seed)
    net = Net()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    xt, yt = torch.tensor(xtr), torch.tensor(ytr)
    for _ in range(40):
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), 64):
            idx = perm[i:i + 64]
            opt.zero_grad()
            F.cross_entropy(net(xt[idx]), yt[idx]).backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def predict(net, x):
    p = F.softmax(net(torch.tensor(x)), 1).numpy()
    return p.argmax(1), p.max(1)


def bn_params(net):
    ps = []
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            ps += [m.weight, m.bias]
    return ps


def run_action(src, x, action, b):
    """Online transductive TTA: predict each mini-batch after adapting on it."""
    net = copy.deepcopy(src)
    net.train()  # BN uses batch statistics
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = 0.0  # do not drift running stats; use batch stats only
    for p in net.parameters():
        p.requires_grad_(False)
    opt = None
    if action != "bn":
        for p in bn_params(net):
            p.requires_grad_(True)
        lr = {"tent": 1e-3, "tent_hi": 2e-2, "pl": 5e-3}[action]
        opt = torch.optim.Adam(bn_params(net), lr)
    preds, confs = [], []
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
        with torch.no_grad():
            pr = F.softmax(net(xb), 1).numpy()
        n_new = min(b, len(xt) - i)
        preds.append(pr.argmax(1)[-n_new:]); confs.append(pr.max(1)[-n_new:])
    return np.concatenate(preds), np.concatenate(confs)


# ---------------------------------------------------------------- main
ACTIONS = ["bn", "tent", "tent_hi", "pl"]
CORR = ["noise", "blur", "contrast", "saltpepper", "shift", "rotate", "brightness"]


def build_worlds(src, xs, ys, xtgt, ytgt):
    worlds = []
    for c in CORR:
        for sev in range(3):
            for regime in ["uniform", "skewed"]:
                for b in [8, 64]:
                    for seed in range(2):
                        rng = np.random.default_rng(hash((c, sev, regime, b, seed)) % 2**32)
                        idx = resample_prior(len(ytgt), ytgt, regime, rng)
                        x = corrupt(xtgt[idx], c, sev, rng)
                        y = ytgt[idx]
                        p0, c0 = predict(src, x)
                        w = dict(corr=c, sev=sev, regime=regime, b=b, seed=seed,
                                 y=y, p0=p0, c0=c0, pa={}, ca={})
                        for a in ACTIONS:
                            w["pa"][a], w["ca"][a] = run_action(src, x, a, b)
                        worlds.append(w)
                        print(f"[{len(worlds)}/168] {c} s{sev} {regime} b{b} "
                              + " ".join(f"{a}={gain(w, a):+.3f}" for a in ACTIONS), flush=True)
    return worlds


def gain(w, a):
    return patterns(w["y"], w["p0"], w["pa"][a]).mean()


def evaluate(worlds, src_acc_thr):
    rows = []
    for w in worlds:
        cal = [v for v in worlds if v["corr"] != w["corr"]]
        refs = {a: merge_counts(*[reference_counts(v["y"], v["p0"], v["pa"][a],
                                                   consensus_strata(v["pa"], v["ca"], a)) for v in cal])
                for a in ACTIONS}
        g = {a: float(gain(w, a)) for a in ACTIONS}
        row = dict(corr=w["corr"], sev=w["sev"], regime=w["regime"], b=w["b"],
                   seed=w["seed"], gain=g, oracle=max(0.0, max(g.values())))
        for gm in GAMMAS:
            d = certify(w["p0"], w["c0"], w["pa"], refs, gm, ALPHA,
                        with_robustness=(gm == 1.0), confs=w["ca"])
            row[f"cag_{gm}"] = d.action
            if gm == 1.0:
                row["robustness"] = d.robustness
                row["lcb"] = d.lcb
        # label-free heuristics (point estimates of the gain, no guarantee)
        atc = {a: float((w["ca"][a] > src_acc_thr).mean() - (w["c0"] > src_acc_thr).mean()) for a in ACTIONS}
        ac = {a: float(w["ca"][a].mean() - w["c0"].mean()) for a in ACTIONS}
        for name, est in [("atc_diff", atc), ("conf_diff", ac)]:
            a = max(est, key=est.get)
            row[name] = a if est[a] > 0 else "keep"
        row["always_bn"] = "bn"
        row["always_tent"] = "tent"
        rows.append(row)
    return rows


def summarise(rows):
    methods = ["always_bn", "always_tent", "atc_diff", "conf_diff"] + [f"cag_{g}" for g in GAMMAS]
    out = {}
    for mth in methods:
        realised, harmful, deployed = [], 0, 0
        for r in rows:
            a = r[mth]
            gv = 0.0 if a == "keep" else r["gain"][a]
            realised.append(gv)
            if a != "keep":
                deployed += 1
                harmful += gv < 0
        out[mth] = dict(harmful_rate=harmful / len(rows), deploy_rate=deployed / len(rows),
                        mean_gain_pp=100 * float(np.mean(realised)))
    out["oracle"] = dict(mean_gain_pp=100 * float(np.mean([r["oracle"] for r in rows])))
    out["frac_worlds_some_action_harmful"] = float(np.mean([min(r["gain"].values()) < 0 for r in rows]))
    out["frac_worlds_all_actions_harmful"] = float(np.mean([max(r["gain"].values()) < 0 for r in rows]))
    return out


def main():
    xtr, ytr, xs, ys, xtgt, ytgt = load()
    src = train_source(xtr, ytr)
    p, c = predict(src, xs)
    acc = (p == ys).mean()
    thr = float(np.quantile(c, 1 - acc))  # ATC threshold on source hold-out
    print(f"source hold-out acc {acc:.3f}")
    cache = OUT / "digits_c_worlds.pkl"
    if cache.exists():
        worlds = pickle.load(open(cache, "rb"))
    else:
        t = time.time()
        worlds = build_worlds(src, xs, ys, xtgt, ytgt)
        pickle.dump(worlds, open(cache, "wb"))
        print(f"built worlds in {time.time() - t:.0f}s", flush=True)
    rows = evaluate(worlds, thr)
    summ = summarise(rows)
    json.dump({"summary": summ, "rows": rows}, open(OUT / "digits_c.json", "w"), indent=1, default=float)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()

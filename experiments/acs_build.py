"""ACS income worlds for CAG: a tabular benchmark with natural shift across US states and years.

Task: the ACSIncome prediction task of Ding et al. (2021): predict whether the
personal income PINCP exceeds 50,000 USD from age, class of worker,
education, marital status, occupation, place of birth, relationship, hours
worked per week, sex and race, for adults (AGEP > 16) with PINCP > 100,
WKHP > 0 and PWGTP >= 1. Occupation codes changed in 2018, so OCCP is mapped
to its 23 major groups (the code ranges are the same in both coding schemes)
and place of birth to US / five world regions.

Source model f0: an MLP (three blocks of linear layer, batch normalisation
and ReLU, then a linear head) trained on California 2014.
Worlds: the 50 other states and DC x years {2014, 2016, 2018} x batch size
{16, 128}; 1000 people per world drawn without replacement with a
deterministic seed per world; the people arrive in random order. A world's
"fams" entry is its census division (used for held-out groups), "sev" the
year index (0, 1, 2), and "rich" marks states whose share of positive labels
(pooled over the three years) is above the median of the 50 states.
Menu (10 updates): bn, tent, tent_hi, pl, eata, sar, lame, t3a, cotta as in
tta_modern.py (cotta augments by Gaussian noise of scale 0.1 on the
standardised inputs instead of image transforms) and em, the EM prior
correction of Saerens et al. (2002) run online on the stream (the class
prior is re-estimated by EM on all points seen so far and the source
posteriors are reweighted by the ratio of target to source prior).
With RICH=1 every world also stores the accuracy proxies of
acc_estimators.py (COT with the source label distribution).

Data: $ACS_DIR/csv_pus_<year>.zip (census.gov ACS 1-year PUMS person files).
Usage: python acs_build.py extract   (zips -> $ACS_DIR/acs_<year>.npz)
       python acs_build.py train     (-> data/weights/acs_mlp_ca2014.pt)
       python acs_build.py [shard nshards]; python acs_build.py merge nshards
Output: results/acs_income_worlds.pkl (acs_income_rich_worlds.pkl with RICH=1)
"""
import copy
import json
import os
import pickle
import sys
import time
import zipfile
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import acc_estimators as ae  # noqa: E402
import tta_modern as tm  # noqa: E402

ACS_DIR = Path(os.environ.get("ACS_DIR", ROOT.parents[1] / "data" / "acs_pums"))
WEIGHTS = ROOT / "data" / "weights" / "acs_mlp_ca2014.pt"
OUT = ROOT / "results" / "acs_income_worlds.pkl"
RICH = os.environ.get("RICH") == "1"
tm.RICH = RICH
if RICH:
    OUT = OUT.with_name("acs_income_rich_worlds.pkl")
YEARS = [2014, 2016, 2018]
SOURCE = (6, 2014)
N, N_CLASSES = 1000, 2
MENU = ["bn", "tent", "tent_hi", "pl", "eata", "sar", "lame", "t3a", "cotta", "em"]
COLS = ["ST", "AGEP", "COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "WKHP", "SEX", "RAC1P", "PINCP", "PWGTP"]
DIVISIONS = {
    "new_england": [9, 23, 25, 33, 44, 50], "middle_atlantic": [34, 36, 42],
    "east_north_central": [17, 18, 26, 39, 55], "west_north_central": [19, 20, 27, 29, 31, 38, 46],
    "south_atlantic": [10, 11, 12, 13, 24, 37, 45, 51, 54], "east_south_central": [1, 21, 28, 47],
    "west_south_central": [5, 22, 40, 48], "mountain": [4, 8, 16, 30, 32, 35, 49, 56],
    "pacific": [2, 6, 15, 41, 53]}
DIV_OF = {st: d for d, sts in DIVISIONS.items() for st in sts}
STATES = sorted(st for st in DIV_OF if st != SOURCE[0])
# Upper ends of the occupation major groups (2010 and 2018 Census occupation codes).
OCC_EDGES = [440, 960, 1240, 1560, 1980, 2060, 2180, 2555, 2920, 3550, 3655, 3960, 4160, 4255, 4655, 4965,
             5940, 6130, 6950, 7640, 8990, 9760, 9830]


def extract():
    """Reads the needed columns of the PUMS person files and applies the ACSIncome filter."""
    import pandas as pd
    for y in YEARS:
        z = zipfile.ZipFile(ACS_DIR / f"csv_pus_{y}.zip")
        parts = []
        for name in sorted(n for n in z.namelist() if n.lower().endswith(".csv")):
            for chunk in pd.read_csv(z.open(name), usecols=lambda c: c.upper() in COLS, chunksize=500_000, na_values=[" ", ""],
                                     dtype=np.float64):
                chunk.columns = [c.upper() for c in chunk.columns]
                c = chunk[COLS]
                c = c[(c.AGEP > 16) & (c.PINCP > 100) & (c.WKHP > 0) & (c.PWGTP >= 1)]
                parts.append(c.to_numpy(np.float64))
        a = np.concatenate(parts)
        np.savez_compressed(ACS_DIR / f"acs_{y}.npz", data=a, cols=np.array(COLS))
        print(y, a.shape, flush=True)


def load_year(y):
    d = np.load(ACS_DIR / f"acs_{y}.npz")
    return {c: d["data"][:, i] for i, c in enumerate(d["cols"])}


def onehot(v, values):
    v = np.nan_to_num(v, nan=-1)
    return np.stack([(v == k) for k in values], 1).astype(np.float32)


def encode(t):
    """Feature matrix of the ACSIncome features (100 columns); continuous columns standardised with
    fixed constants so that every year and state uses the same encoding."""
    occ = np.nan_to_num(t["OCCP"], nan=-1)
    occg = np.where(occ < 0, len(OCC_EDGES), np.searchsorted(OCC_EDGES, occ, side="left"))
    pob = np.nan_to_num(t["POBP"], nan=-1)
    pobg = np.select([pob < 100, pob < 200, pob < 300, pob < 400, pob < 500], [0, 1, 2, 3, 4], 5)
    cont = np.stack([(t["AGEP"] - 42) / 14, (t["WKHP"] - 38) / 12, (np.nan_to_num(t["SCHL"], nan=0) - 18) / 4], 1)
    return np.concatenate([cont.astype(np.float32),
                           onehot(t["COW"], range(1, 10)), onehot(t["SCHL"], range(1, 25)),
                           onehot(t["MAR"], range(1, 6)), onehot(t["RELP"], range(0, 18)),
                           onehot(t["SEX"], [1, 2]), onehot(t["RAC1P"], range(1, 10)),
                           onehot(occg, range(len(OCC_EDGES) + 1)), onehot(pobg, range(6))], 1)


def labels(t):
    return (t["PINCP"] > 50000).astype(np.int64)


class BN(nn.BatchNorm2d):
    """Batch normalisation of feature vectors, implemented as BatchNorm2d on (n, d, 1, 1) so that the
    updates of tta_modern.py (which act on BatchNorm2d layers) apply unchanged."""

    def forward(self, x):
        return super().forward(x[:, :, None, None])[:, :, 0, 0]


class Block(nn.Sequential):
    def __init__(self, i, o):
        super().__init__(nn.Linear(i, o), BN(o), nn.ReLU())


class MLP(nn.Module):
    def __init__(self, d, h=256):
        super().__init__()
        self.layer1, self.layer2, self.layer3 = Block(d, h), Block(h, h), Block(h, h // 2)
        self.fc = nn.Linear(h // 2, N_CLASSES)

    def forward(self, x):
        return self.fc(self.layer3(self.layer2(self.layer1(x))))


def train():
    torch.manual_seed(0)
    t = load_year(SOURCE[1])
    m = t["ST"] == SOURCE[0]
    x, y = encode({k: v[m] for k, v in t.items()}), labels({k: v[m] for k, v in t.items()})
    p = np.random.default_rng(0).permutation(len(y))
    tr, va = p[:int(0.8 * len(p))], p[int(0.8 * len(p)):]
    net = MLP(x.shape[1])
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-5)
    xt, yt = torch.tensor(x), torch.tensor(y)
    best, state = 0.0, None
    for ep in range(20):
        net.train()
        for i in range(0, len(tr), 256):
            j = torch.tensor(tr[i:i + 256])
            if len(j) < 2:
                continue
            loss = F.cross_entropy(net(xt[j]), yt[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            acc = float((net(xt[va]).argmax(1) == yt[va]).float().mean())
        if acc > best:
            best, state = acc, copy.deepcopy(net.state_dict())
        print(f"epoch {ep} val acc {acc:.4f}", flush=True)
        np.random.default_rng(ep + 1).shuffle(tr)
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, WEIGHTS)
    info = {"source": "California 2014", "n_train": int(len(tr)), "n_val": int(len(va)), "val_acc": best,
            "d": int(x.shape[1]), "prior": np.bincount(y, minlength=2).tolist()}
    json.dump(info, open(ROOT / "results" / "source_models_acs.json", "w"), indent=1)
    print(info)


def load_model(d):
    net = MLP(d)
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return net.eval()


def tab_augment(x, gen):
    return x + 0.1 * torch.randn(x.shape, device=x.device, generator=gen)


def em_prior(probs, prior_s, iters=50):
    """EM estimate of the target class prior for fixed source posteriors (Saerens et al., 2002)."""
    q = prior_s.copy()
    for _ in range(iters):
        w = probs * (q / prior_s)
        w /= w.sum(1, keepdims=True)
        q_new = w.mean(0)
        if np.abs(q_new - q).max() < 1e-6:
            q = q_new
            break
        q = q_new
    return q


def run_em(src, x, b, prior_s):
    """Online EM prior correction: before each batch the prior is re-estimated on all points so far."""
    net = src.eval()
    with torch.no_grad():
        logits = net(torch.tensor(x)).numpy().astype(np.float64)
    probs = ae.softmax(logits)
    preds, confs, lgs, errs, ns = [], [], [], [], []
    for i in range(0, len(x), b):
        q = em_prior(probs[:i + b], prior_s)
        r = np.log(q / prior_s)
        adj = ae.softmax(logits[i:i + b] + r)
        preds.append(adj.argmax(1))
        confs.append(adj.max(1))
        if RICH:
            xb = torch.tensor(x[i:i + b])
            rt = torch.tensor(r, dtype=torch.float32)
            fn = (lambda z: F.softmax(net(z) + rt, 1))
            errs.append(tm.aetta_batch(net, xb, torch.tensor(adj.argmax(1)), fn, N_CLASSES, len(xb)))
            ns.append(len(xb))
            lgs.append((logits[i:i + b] + r).astype(np.float32))
    out = np.concatenate(preds), np.concatenate(confs)
    if RICH:
        return out + ({"logits": np.concatenate(lgs).astype(np.float16), "aetta": tm.aetta_domain(errs, ns)},)
    return out


def all_keys():
    return [(st, yi, b) for st in STATES for yi in range(len(YEARS)) for b in [16, 128]]


def shard_path(shard, nshards):
    return OUT if nshards == 1 else OUT.with_name(f"{OUT.stem}.{shard}of{nshards}.pkl")


def merge(nshards):
    worlds = []
    for s in range(nshards):
        worlds += pickle.load(open(shard_path(s, nshards), "rb"))
    order = {k: i for i, k in enumerate(all_keys())}
    worlds.sort(key=lambda w: order[(w["state"], w["sev"], w["b"])])
    pickle.dump(worlds, open(OUT, "wb"))
    print(len(worlds), "worlds ->", OUT)


def main(shard=0, nshards=1):
    tm.augment = tab_augment
    torch.manual_seed(0)
    data = {y: load_year(y) for y in YEARS}
    src_t = data[SOURCE[1]]
    m = src_t["ST"] == SOURCE[0]
    y_src = labels({k: v[m] for k, v in src_t.items()})
    prior_s = np.bincount(y_src, minlength=2) / len(y_src)
    rate = {st: np.mean(np.concatenate([labels(data[y])[data[y]["ST"] == st] for y in YEARS])) for st in STATES}
    med = float(np.median(list(rate.values())))
    src = load_model(encode({k: v[:1] for k, v in src_t.items()}).shape[1])
    out = shard_path(shard, nshards)
    worlds = pickle.load(open(out, "rb")) if out.exists() else []
    done = {(w["state"], w["sev"], w["b"]) for w in worlds}
    t0 = time.time()
    for key in all_keys()[shard::nshards]:
        if key in done:
            continue
        st, yi, b = key
        t = data[YEARS[yi]]
        idx = np.flatnonzero(t["ST"] == st)
        rng = np.random.default_rng(zlib.crc32(repr(("acs",) + key).encode()))
        idx = rng.choice(idx, size=N, replace=False)
        sub = {k: v[idx] for k, v in t.items()}
        x, yw = encode(sub), labels(sub)
        with torch.no_grad():
            p = torch.softmax(src(torch.tensor(x)), 1).numpy()
        w = dict(fams=[DIV_OF[st]], sev=yi, regime="natural", b=b, y=yw, p0=p.argmax(1), c0=p.max(1), pa={},
                 ca={}, state=st, year=YEARS[yi], rich=bool(rate[st] > med), base_rate=float(rate[st]))
        if RICH:
            r0 = tm.source_rich(src, x, b, "cpu", N_CLASSES)
            w["est"] = {"f0": ae.scores(r0["logits"], r0["aetta"], prior_s)}
        for a in MENU:
            res = run_em(src, x, b, prior_s) if a == "em" else tm.run(src, x, a, b, "cpu", N_CLASSES)
            w["pa"][a], w["ca"][a] = res[0], res[1]
            if RICH:
                w["est"][a] = ae.scores(res[2]["logits"], res[2]["aetta"], prior_s)
        worlds.append(w)
        acc0 = np.mean(w["p0"] == w["y"])
        g = " ".join(f"{a}={np.mean(w['pa'][a] == w['y']) - acc0:+.3f}" for a in MENU)
        print(f"{st} {YEARS[yi]} b={b} acc0={acc0:.3f} {g} ({time.time() - t0:.0f}s)", flush=True)
        pickle.dump(worlds, open(out, "wb"))
    print(len(worlds), "worlds ->", out)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "extract":
        extract()
    elif len(sys.argv) > 1 and sys.argv[1] == "train":
        train()
    elif len(sys.argv) > 1 and sys.argv[1] == "merge":
        merge(int(sys.argv[2]))
    else:
        main(*(int(a) for a in sys.argv[1:3]))

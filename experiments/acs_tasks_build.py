"""Worlds for three more ACS tasks (results/protocol_acs_tasks.md): employment, public coverage and
travel time, with the source model, worlds and menu of acs_build.py (ACS income).

Targets, filters and features follow the folktables tasks of Ding et al. (2021); state and
place-of-work codes are dropped because states are the domains.
  employment  ESR == 1;        16 < AGEP < 90, PWGTP >= 1
  coverage    PUBCOV == 1;     AGEP < 65, PINCP <= 30,000, PWGTP >= 1
  travel      JWMNP > 20;      AGEP > 16, PWGTP >= 1, ESR == 1
Categorical features are one-hot over fixed code lists plus a missing-value column; AGEP, SCHL,
PINCP and POVPIP are also given as numbers standardised with fixed constants.

Source model f0: the MLP of acs_build.py trained on California 2014 for the task.
Worlds: the 50 other states and DC x years {2014, 2016, 2018} x batch size {16, 128}, 1000 people
each (a state and year with fewer eligible people is dropped), fields as in acs_build.py.
Menu: the ten updates of acs_build.py. RICH=1 stores the accuracy proxies.

Environment: TASK (employment, coverage or travel), ACS_DIR (as acs_build.py), RICH.
Usage: python acs_tasks_build.py extract   (PUMS zips -> $ACS_DIR/acs_<task>_<year>.npz, all tasks)
       python acs_tasks_build.py train     (-> data/weights/acs_mlp_<task>_ca2014.pt, with the sanity check)
       python acs_tasks_build.py [shard nshards]; python acs_tasks_build.py merge nshards
Output: results/acs_<task>_worlds.pkl (acs_<task>_rich_worlds.pkl with RICH=1)
"""
import copy
import json
import os
import pickle
import sys
import time
import zipfile
import zlib

import numpy as np
import torch
import torch.nn.functional as F

import acs_build as ab
import acc_estimators as ae
import tta_modern as tm

TASKS = {
    "employment": dict(
        cols=["AGEP", "SCHL", "MAR", "RELP", "DIS", "ESP", "CIT", "MIG", "MIL", "ANC", "NATIVITY", "DEAR", "DEYE",
              "DREM", "SEX", "RAC1P", "ESR"],
        keep=lambda c: (c["AGEP"] > 16) & (c["AGEP"] < 90) & (c["PWGTP"] >= 1),
        label=lambda t: t["ESR"] == 1, nonfeat={"ESR"}),
    "coverage": dict(
        cols=["AGEP", "SCHL", "MAR", "SEX", "DIS", "ESP", "CIT", "MIG", "MIL", "ANC", "NATIVITY", "DEAR", "DEYE",
              "DREM", "PINCP", "ESR", "FER", "RAC1P", "PUBCOV"],
        keep=lambda c: (c["AGEP"] < 65) & (c["PINCP"] <= 30000) & (c["PWGTP"] >= 1),
        label=lambda t: t["PUBCOV"] == 1, nonfeat={"PUBCOV"}),
    "travel": dict(
        cols=["AGEP", "SCHL", "MAR", "SEX", "DIS", "ESP", "MIG", "RELP", "RAC1P", "CIT", "OCCP", "JWTR", "POVPIP",
              "JWMNP", "ESR"],
        keep=lambda c: (c["AGEP"] > 16) & (c["PWGTP"] >= 1) & (c["ESR"] == 1),
        label=lambda t: t["JWMNP"] > 20, nonfeat={"JWMNP", "ESR"}),
}
CODES = {"SCHL": range(1, 25), "MAR": range(1, 6), "RELP": range(0, 18), "SEX": [1, 2], "RAC1P": range(1, 10),
         "DIS": [1, 2], "ESP": range(1, 9), "CIT": range(1, 6), "MIG": range(1, 4), "MIL": range(1, 5),
         "ANC": [1, 2, 3, 4, 8], "NATIVITY": [1, 2], "DEAR": [1, 2], "DEYE": [1, 2], "DREM": [1, 2],
         "ESR": range(1, 7), "FER": [1, 2], "JWTR": range(1, 13)}

TASK = os.environ.get("TASK", "employment")
if TASK not in TASKS:
    raise ValueError(f"unknown TASK {TASK}")
SPEC = TASKS[TASK]
WEIGHTS = ab.ROOT / "data" / "weights" / f"acs_mlp_{TASK}_ca2014.pt"
OUT = ab.ROOT / "results" / (f"acs_{TASK}_rich_worlds.pkl" if ab.RICH else f"acs_{TASK}_worlds.pkl")
INFO = ab.ROOT / "results" / f"source_models_acs_{TASK}.json"


def extract():
    """Reads every column any task needs once per year and stores the filtered rows of each task."""
    import pandas as pd
    need = sorted({"ST", "PWGTP"} | {c for s in TASKS.values() for c in s["cols"]})
    for y in ab.YEARS:
        z = zipfile.ZipFile(ab.ACS_DIR / f"csv_pus_{y}.zip")
        parts = {t: [] for t in TASKS}
        for name in sorted(n for n in z.namelist() if n.lower().endswith(".csv")):
            for chunk in pd.read_csv(z.open(name), usecols=lambda c: c.upper() in need, chunksize=500_000,
                                     na_values=[" ", ""], dtype=np.float64):
                chunk.columns = [c.upper() for c in chunk.columns]
                for t, s in TASKS.items():
                    cols = ["ST", "PWGTP"] + s["cols"]
                    c = chunk[cols]
                    parts[t].append(c[s["keep"](c)].to_numpy(np.float32))
        for t, s in TASKS.items():
            a = np.concatenate(parts[t])
            np.savez_compressed(ab.ACS_DIR / f"acs_{t}_{y}.npz", data=a, cols=np.array(["ST", "PWGTP"] + s["cols"]))
            print(t, y, a.shape, flush=True)


def load_year(y):
    d = np.load(ab.ACS_DIR / f"acs_{TASK}_{y}.npz")
    return {c: d["data"][:, i].astype(np.float64) for i, c in enumerate(d["cols"])}


def onehot(v, values):
    """One-hot over the code list plus a final column for missing values."""
    return np.concatenate([ab.onehot(v, values), np.isnan(v)[:, None].astype(np.float32)], 1)


def encode(t):
    feats = [c for c in SPEC["cols"] if c not in SPEC["nonfeat"]]
    num = [(t["AGEP"] - 42) / 14, (np.nan_to_num(t["SCHL"], nan=0) - 18) / 4]
    if "PINCP" in feats:
        num.append((np.nan_to_num(t["PINCP"], nan=0) - 10000) / 10000)
    if "POVPIP" in feats:
        num += [(np.nan_to_num(t["POVPIP"], nan=250) - 250) / 150, np.isnan(t["POVPIP"]).astype(np.float64)]
    out = [np.stack(num, 1).astype(np.float32)]
    for c in feats:
        if c in CODES:
            out.append(onehot(t[c], CODES[c]))
        elif c == "OCCP":
            occ = np.nan_to_num(t["OCCP"], nan=-1)
            occg = np.where(occ < 0, len(ab.OCC_EDGES), np.searchsorted(ab.OCC_EDGES, occ, side="left"))
            out.append(ab.onehot(occg, range(len(ab.OCC_EDGES) + 1)))
    return np.concatenate(out, 1)


def labels(t):
    return np.asarray(SPEC["label"](t), dtype=np.int64)


def train():
    torch.manual_seed(0)
    t = load_year(ab.SOURCE[1])
    m = t["ST"] == ab.SOURCE[0]
    sub = {k: v[m] for k, v in t.items()}
    x, y = encode(sub), labels(sub)
    p = np.random.default_rng(0).permutation(len(y))
    tr, va = p[:int(0.8 * len(p))], p[int(0.8 * len(p)):]
    net = ab.MLP(x.shape[1])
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
    majority = float(max(np.mean(y[va]), 1 - np.mean(y[va])))
    info = {"task": TASK, "source": "California 2014", "n_train": int(len(tr)), "n_val": int(len(va)),
            "val_acc": best, "majority_rate_val": majority, "sanity_ok": bool(best >= majority + 0.02),
            "d": int(x.shape[1]), "prior": np.bincount(y, minlength=2).tolist()}
    json.dump(info, open(INFO, "w"), indent=1)
    print(info)
    if not info["sanity_ok"]:
        raise SystemExit("sanity check failed: validation accuracy below majority rate + 2 points "
                         "(protocol_acs_tasks.md)")


def all_keys():
    return [(st, yi, b) for st in ab.STATES for yi in range(len(ab.YEARS)) for b in [16, 128]]


def shard_path(shard, nshards):
    return OUT if nshards == 1 else OUT.with_name(f"{OUT.stem}.{shard}of{nshards}.pkl")


def merge(nshards):
    worlds = []
    for s in range(nshards):
        worlds += pickle.load(open(shard_path(s, nshards), "rb"))
    order = {k: i for i, k in enumerate(all_keys())}
    worlds.sort(key=lambda w: order[(w["state"], w["sev"], w["b"])])
    pickle.dump(worlds, open(OUT, "wb"))
    acc0 = float(np.mean([np.mean(w["p0"] == w["y"]) for w in worlds]))
    print(len(worlds), "worlds ->", OUT, "f0 accuracy", round(acc0, 4))


def main(shard=0, nshards=1, limit=0):
    info = json.load(open(INFO))
    if not info["sanity_ok"]:
        raise SystemExit("the source model failed the sanity check; no worlds are built")
    tm.augment = ab.tab_augment
    torch.manual_seed(0)
    data = {y: load_year(y) for y in ab.YEARS}
    src_t = data[ab.SOURCE[1]]
    m = src_t["ST"] == ab.SOURCE[0]
    y_src = labels({k: v[m] for k, v in src_t.items()})
    prior_s = np.bincount(y_src, minlength=2) / len(y_src)
    rate = {st: np.mean(np.concatenate([labels(data[y])[data[y]["ST"] == st] for y in ab.YEARS]))
            for st in ab.STATES}
    med = float(np.median(list(rate.values())))
    net = ab.MLP(info["d"])
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    src = net.eval()
    out = shard_path(shard, nshards)
    worlds = pickle.load(open(out, "rb")) if out.exists() else []
    done = {(w["state"], w["sev"], w["b"]) for w in worlds}
    t0, built = time.time(), 0
    for key in all_keys()[shard::nshards]:
        if key in done:
            continue
        if limit and built >= limit:
            break
        st, yi, b = key
        t = data[ab.YEARS[yi]]
        idx = np.flatnonzero(t["ST"] == st)
        if len(idx) < ab.N:
            print(f"{st} {ab.YEARS[yi]}: {len(idx)} eligible people < {ab.N}, dropped", flush=True)
            continue
        rng = np.random.default_rng(zlib.crc32(repr(("acs", TASK) + key).encode()))
        idx = rng.choice(idx, size=ab.N, replace=False)
        sub = {k: v[idx] for k, v in t.items()}
        x, yw = encode(sub), labels(sub)
        with torch.no_grad():
            p = torch.softmax(src(torch.tensor(x)), 1).numpy()
        w = dict(fams=[ab.DIV_OF[st]], sev=yi, regime="natural", b=b, y=yw, p0=p.argmax(1), c0=p.max(1), pa={},
                 ca={}, state=st, year=ab.YEARS[yi], rich=bool(rate[st] > med), base_rate=float(rate[st]))
        if ab.RICH:
            r0 = tm.source_rich(src, x, b, "cpu", ab.N_CLASSES)
            w["est"] = {"f0": ae.scores(r0["logits"], r0["aetta"], prior_s)}
        for a in ab.MENU:
            res = ab.run_em(src, x, b, prior_s) if a == "em" else tm.run(src, x, a, b, "cpu", ab.N_CLASSES)
            w["pa"][a], w["ca"][a] = res[0], res[1]
            if ab.RICH:
                w["est"][a] = ae.scores(res[2]["logits"], res[2]["aetta"], prior_s)
        worlds.append(w)
        built += 1
        acc0 = np.mean(w["p0"] == w["y"])
        g = " ".join(f"{a}={np.mean(w['pa'][a] == w['y']) - acc0:+.3f}" for a in ab.MENU)
        print(f"{TASK} {st} {ab.YEARS[yi]} b={b} acc0={acc0:.3f} {g} ({time.time() - t0:.0f}s)", flush=True)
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
        main(*(int(a) for a in sys.argv[1:4]))

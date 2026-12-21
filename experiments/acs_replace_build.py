"""ACS income worlds with a model-replacement menu (registered in results/protocol_acs_replace.md).

The worlds, people and f0 are exactly those of acs_build.py; the menu holds
nine replacement models trained on the same California 2014 training split
as f0 (retrained with other seeds, other widths, other model families, or
f0 compressed). Candidates do not adapt, so a world's predictions do not
depend on its batch size.

Usage: python acs_replace_build.py train   (-> data/weights/acs_rep_*.{pt,pkl})
       python acs_replace_build.py         (-> results/acs_income_replace_worlds.pkl)
"""
import copy
import json
import pickle
import sys
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as F

import acs_build as ab
import acc_estimators as ae

ROOT = ab.ROOT
WDIR = ROOT / "data" / "weights"
OUT = ROOT / "results" / "acs_income_replace_worlds.pkl"
MLPS = {"mlp_seed1": (1, 256), "mlp_seed2": (2, 256), "mlp_wide": (0, 512), "mlp_small": (0, 64)}
SKL = ["logreg", "gbdt", "rf"]
COMPRESS = ["int8", "prune50"]
MENU = list(MLPS) + SKL + COMPRESS


def source_split():
    t = ab.load_year(ab.SOURCE[1])
    m = t["ST"] == ab.SOURCE[0]
    sub = {k: v[m] for k, v in t.items()}
    x, y = ab.encode(sub), ab.labels(sub)
    p = np.random.default_rng(0).permutation(len(y))  # the split of acs_build.train
    return x, y, p[:int(0.8 * len(p))], p[int(0.8 * len(p)):]


def train_mlp(x, y, tr, va, seed, h):
    """acs_build.train with a given seed (initialisation and data order) and width."""
    torch.manual_seed(seed)
    tr = tr.copy()
    net = ab.MLP(x.shape[1], h)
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
        np.random.default_rng(1000 * seed + ep + 1).shuffle(tr)
    return state, best


def compress(net, kind):
    net = copy.deepcopy(net)
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, torch.nn.Linear):
                w = m.weight
                if kind == "int8":
                    s = w.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127
                    w.copy_(torch.round(w / s).clamp(-127, 127) * s)
                else:  # prune50
                    w.mul_((w.abs() > w.abs().flatten().median()).float())
    return net.eval()


def train():
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    x, y, tr, va = source_split()
    info = {}
    for name, (seed, h) in MLPS.items():
        t0 = time.time()
        state, best = train_mlp(x, y, tr, va, seed, h)
        torch.save(state, WDIR / f"acs_rep_{name}.pt")
        info[name] = {"val_acc": best, "seconds": round(time.time() - t0)}
        print(name, info[name], flush=True)
    models = {"logreg": LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000),
              "gbdt": HistGradientBoostingClassifier(random_state=0),
              "rf": RandomForestClassifier(200, min_samples_leaf=5, random_state=0, n_jobs=4)}
    for name, mdl in models.items():
        t0 = time.time()
        mdl.fit(x[tr], y[tr])
        pickle.dump(mdl, open(WDIR / f"acs_rep_{name}.pkl", "wb"))
        info[name] = {"val_acc": float((mdl.predict(x[va]) == y[va]).mean()), "seconds": round(time.time() - t0)}
        print(name, info[name], flush=True)
    f0 = ab.load_model(x.shape[1])
    with torch.no_grad():
        info["f0"] = {"val_acc": float((f0(torch.tensor(x[va])).argmax(1).numpy() == y[va]).mean())}
        for k in COMPRESS:
            info[k] = {"val_acc": float((compress(f0, k)(torch.tensor(x[va])).argmax(1).numpy() == y[va]).mean())}
    json.dump(info, open(ROOT / "results" / "source_models_acs_replace.json", "w"), indent=1)
    print(info)


def load_menu(d):
    f0 = ab.load_model(d)
    nets = {}
    for name, (_, h) in MLPS.items():
        net = ab.MLP(d, h)
        net.load_state_dict(torch.load(WDIR / f"acs_rep_{name}.pt", map_location="cpu", weights_only=True))
        nets[name] = net.eval()
    for k in COMPRESS:
        nets[k] = compress(f0, k)
    skl = {k: pickle.load(open(WDIR / f"acs_rep_{k}.pkl", "rb")) for k in SKL}  # written by train() above
    return f0, nets, skl


def logits_of(model, x):
    if isinstance(model, torch.nn.Module):
        with torch.no_grad():
            return model(torch.tensor(x)).numpy()
    return np.log(np.clip(model.predict_proba(x), 1e-7, 1.0))


def est_of(lg, prior_s):
    s = ae.scores(lg.astype(np.float16), 0.0, prior_s)
    s.pop("aetta")  # needs dropout inside a network; not defined for the whole menu
    return s


def main():
    torch.manual_seed(0)
    data = {y: ab.load_year(y) for y in ab.YEARS}
    src_t = data[ab.SOURCE[1]]
    m = src_t["ST"] == ab.SOURCE[0]
    y_src = ab.labels({k: v[m] for k, v in src_t.items()})
    prior_s = np.bincount(y_src, minlength=2) / len(y_src)
    rate = {st: np.mean(np.concatenate([ab.labels(data[y])[data[y]["ST"] == st] for y in ab.YEARS]))
            for st in ab.STATES}
    med = float(np.median(list(rate.values())))
    d = ab.encode({k: v[:1] for k, v in src_t.items()}).shape[1]
    f0, nets, skl = load_menu(d)
    models = {**nets, **skl}
    ref = {(w["state"], w["sev"], w["b"]): w["p0"] for w in pickle.load(open(ROOT / "results" / "acs_income_rich_worlds.pkl", "rb"))}
    worlds, t0 = [], time.time()
    for key in ab.all_keys():
        st, yi, b = key
        t = data[ab.YEARS[yi]]
        idx = np.flatnonzero(t["ST"] == st)
        rng = np.random.default_rng(zlib.crc32(repr(("acs",) + key).encode()))
        idx = rng.choice(idx, size=ab.N, replace=False)
        sub = {k: v[idx] for k, v in t.items()}
        x, yw = ab.encode(sub), ab.labels(sub)
        lg0 = logits_of(f0, x)
        p = ae.softmax(lg0.astype(np.float64))
        w = dict(fams=[ab.DIV_OF[st]], sev=yi, regime="natural", b=b, y=yw, p0=p.argmax(1), c0=p.max(1).astype(np.float32),
                 pa={}, ca={}, state=st, year=ab.YEARS[yi], rich=bool(rate[st] > med), base_rate=float(rate[st]),
                 est={"f0": est_of(lg0, prior_s)})
        assert np.array_equal(w["p0"], ref[key]), f"f0 predictions differ from the ACS method task on {key}"
        for a in MENU:
            lg = logits_of(models[a], x)
            pa = ae.softmax(lg.astype(np.float64))
            w["pa"][a], w["ca"][a] = pa.argmax(1), pa.max(1).astype(np.float32)
            w["est"][a] = est_of(lg, prior_s)
        worlds.append(w)
        acc0 = np.mean(w["p0"] == yw)
        g = " ".join(f"{a}={np.mean(w['pa'][a] == yw) - acc0:+.3f}" for a in MENU)
        print(f"{st} {ab.YEARS[yi]} b={b} acc0={acc0:.3f} {g} ({time.time() - t0:.0f}s)", flush=True)
    pickle.dump(worlds, open(OUT, "wb"))
    print(len(worlds), "worlds ->", OUT)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        train()
    else:
        main()

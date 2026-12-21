"""Two further label-free baselines on the same splits as CAG.

Risk monitor (Schirmer et al., 2025), adapted to a one-shot batch decision.
    The proxy loss of a model is 1{max-prob < tau}; tau is chosen per model by
    F1 for predicting errors on the reference domains. An alarm fires for
    update a when a Hoeffding lower bound on its proxy risk on the target
    batch exceeds a Clopper-Pearson upper bound on the reference error of f0.
    Plug-in rule: take the update with the largest proxy-risk reduction and
    deploy it unless its alarm fires. Conformal rule: the score
    proxy_0 - proxy_a with the domain-level threshold used for the other
    heuristics.

Disagreement discrepancy (Rosenfeld and Garg, 2023) with a finite critic
class. UB_T(h) = err_R(h) + max_h' [dis_T(h, h') - dis_R(h, h')], h' ranging
over f0 and the other candidates (only predictions are cached, so no critic
is trained). Score UB_T(f0) - UB_T(f_a); plug-in rule deploys if positive.

Accuracy-estimation baselines (worlds built with RICH=1, acc_estimators.py):
AETTA, COT, MaNo and the nuclear norm. The score of update a is its accuracy
proxy minus that of f0; plug-in rule deploys the best update if its score is
positive, conformal rule uses the domain-level threshold as above.

Learn then Test (ltt.py): every thresholded score above (confidence, ATC,
risk monitor, disagreement discrepancy, the accuracy estimators and the
learned selector) is also calibrated by LTT on the harm indicator, which
gives P(harm rate <= alpha) >= 1 - delta (delta = 0.1) instead of the
marginal guarantee of the conformal threshold.

Protocols (alpha = 0.1): CIFAR-10-C seen (100 splits) and held-out corruption,
Digits seen (100 splits) and held-out family, both menus.
Usage: python label_free_baselines.py [splits]
"""
import json
import math
import os
import pickle
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
import ltt  # noqa: E402
import meta_eval as me  # noqa: E402
import cifar10c as cf  # noqa: E402
from meta_build import FAMILIES  # noqa: E402
from cag.bounds import _cp_upper  # noqa: E402

ALPHA = 0.1
TAUS = np.linspace(0.3, 0.995, 80)
ESTIMATORS = ["aetta", "cot", "mano", "nuclear"]
ESTIMATOR_LABEL = {"aetta": "AETTA", "cot": "COT", "mano": "MaNo", "nuclear": "nuclear norm"}
KEEP = ["CAG conformal", "learned selector conformal", "atc conformal", "conf conformal",
        "always best-on-cal", "DISCERN zero-label (eps=0.01)", "oracle"]


def _p(w, h):
    return w["p0"] if h == "f0" else w["pa"][h]


def _c(w, h):
    return w["c0"] if h == "f0" else w["ca"][h]


def ref_stats(R, menu):
    hs = ["f0"] + list(menu)
    y = np.concatenate([w["y"] for w in R])
    P = {h: np.concatenate([_p(w, h) for w in R]) for h in hs}
    C = {h: np.concatenate([_c(w, h) for w in R]) for h in hs}
    err = {h: float((P[h] != y).mean()) for h in hs}
    dis = {(h, g): float((P[h] != P[g]).mean()) for h in hs for g in hs if h != g}
    tau = {}
    for h in hs:
        e = P[h] != y
        f1 = [2 * ((C[h] < t) & e).sum() / max((C[h] < t).sum() + e.sum(), 1) for t in TAUS]
        tau[h] = float(TAUS[int(np.argmax(f1))])
    src_ucb = _cp_upper(int((P["f0"] != y).sum()), y.size, ALPHA / 2)
    return dict(hs=hs, err=err, dis=dis, tau=tau, src_ucb=src_ucb)


def add_scores(c, w, menu, st):
    m = w["y"].size
    proxy = {h: float((_c(w, h) < st["tau"][h]).mean()) for h in st["hs"]}
    slack = math.sqrt(math.log(2 * len(menu) / ALPHA) / (2 * m))
    c["rm"] = {a: proxy["f0"] - proxy[a] for a in menu}
    c["rm_alarm"] = {a: proxy[a] - slack > st["src_ucb"] for a in menu}

    def ub(h):
        return st["err"][h] + max(float((_p(w, h) != _p(w, g)).mean()) - st["dis"][(h, g)]
                                  for g in st["hs"] if g != h)
    u0 = ub("f0")
    c["dis"] = {a: u0 - ub(a) for a in menu}
    if "est" in w:
        for e in ESTIMATORS:
            if all(e in w["est"][h] for h in ["f0", *menu]):  # a task may omit an estimator (acs_replace: AETTA)
                c[e] = {a: w["est"][a][e] - w["est"]["f0"][e] for a in menu}
    return c


def caches_for(worlds, R, menu):
    refs = {a: me.ref_counts(R, menu, a, "consensus") for a in menu}
    st = ref_stats(R, menu)
    return [add_scores(me.world_cache(w, menu, refs, "consensus"), w, menu, st) for w in worlds]


def decide_rm(c):
    a = max(c["rm"], key=c["rm"].get)
    return "keep" if c["rm_alarm"][a] else a


def evaluate(cal, test):
    res = {k: v for k, v in me.evaluate(cal, test, ALPHA).items() if k in KEEP}
    methods = {"risk monitor (plug-in)": decide_rm,
               "Dis2 finite critic (plug-in)": lambda c: me.heur_decide(c, "dis", 0.0)}
    pairs = [("rm", "risk monitor"), ("dis", "Dis2 finite critic")]
    for e in ESTIMATORS:
        if e in cal[0]:
            pairs.append((e, ESTIMATOR_LABEL[e]))
            methods[f"{ESTIMATOR_LABEL[e]} (plug-in)"] = (lambda e: lambda c: me.heur_decide(c, e, 0.0))(e)
    for key, name in pairs:
        tau = me.conformal_tau(np.array([me.heur_score(c, key) for c in cal]), ALPHA)
        methods[f"{name} (conformal)"] = (lambda key, tau: lambda c: me.heur_decide(c, key, tau))(key, tau)
    for key, name in [("conf", "conf"), ("atc", "atc")] + pairs:
        tau = ltt.heur_tau(cal, key, ALPHA)
        methods[f"{name} (LTT)"] = (lambda key, tau: lambda c: me.heur_decide(c, key, tau))(key, tau)
    methods["learned selector (LTT)"] = ltt.learned_selector(cal, ALPHA)
    for name, fn in methods.items():
        o = [me.outcome(c, fn(c)) for c in test]
        res[name] = dict(harm=float(np.mean([x[1] for x in o])), deploy=float(np.mean([x[2] for x in o])),
                         gain=100 * float(np.mean([x[0] for x in o])))
    return {k: {m: float(x) for m, x in v.items()} for k, v in res.items()}


def summarise(runs, groups=None):
    out = {}
    for k in runs[0]:
        g = np.array([r[k]["gain"] for r in runs])
        out[k] = {m: float(np.nanmean([r[k][m] for r in runs])) for m in ["harm", "deploy", "gain"]}
        out[k]["se_gain"] = float(g.std(ddof=1) / math.sqrt(len(g))) if len(g) > 1 else float("nan")
        if groups is not None:
            per = {}
            for gname, r in zip(groups, runs):
                per.setdefault(gname, []).append(r[k]["harm"])
            ph = [float(np.mean(v)) for v in per.values()]
            out[k]["worst_group_harm"] = max(ph)
            out[k]["groups_over_alpha"] = int(sum(v > ALPHA for v in ph))
            out[k]["n_groups"] = len(ph)
    return out


def task(args):
    name, splits = args
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    if name == "cifar|seen":
        C = pickle.load(open(ROOT / "results" / "cifar10c_worlds.pkl", "rb"))
        perm = rng.permutation(len(C))
        cache = caches_for([C[i] for i in perm[100:]], [C[i] for i in perm[:100]], cf.MENU)
        runs = []
        for _ in range(splits):
            p = rng.permutation(len(cache))
            runs.append(evaluate([cache[i] for i in p[:130]], [cache[i] for i in p[130:]]))
        return name, summarise(runs)
    if name == "cifar|heldout":
        C = pickle.load(open(ROOT / "results" / "cifar10c_worlds.pkl", "rb"))
        runs, groups = [], []
        for corr in cf.CORR:
            others = [w for w in C if w["fams"][0] != corr]
            tw = [w for w in C if w["fams"][0] == corr]
            for _ in range(4):
                p = rng.permutation(len(others))
                R = [others[i] for i in p[:len(others) // 2]]
                Cw = [others[i] for i in p[len(others) // 2:]]
                runs.append(evaluate(caches_for(Cw, R, cf.MENU), caches_for(tw, R, cf.MENU)))
                groups.append(corr)
        return name, summarise(runs, groups)
    D = pickle.load(open(ROOT / "results" / "meta_worlds.pkl", "rb"))
    _, mname, proto = name.split("|")
    menu = me.MENUS[mname]
    if proto == "seen":
        cache = caches_for(D[100:], D[:100], menu)
        runs = []
        for _ in range(splits):
            p = rng.permutation(len(cache))
            runs.append(evaluate([cache[i] for i in p[:200]], [cache[i] for i in p[200:]]))
        return name, summarise(runs)
    runs, groups = [], []
    for f in FAMILIES:
        Rf = [w for w in D[:100] if f not in w["fams"]]
        cal = caches_for([w for w in D[100:] if f not in w["fams"]], Rf, menu)
        tst = caches_for([w for w in D[100:] if f in w["fams"]], Rf, menu)
        if len(tst) >= 5:
            runs.append(evaluate(cal, tst))
            groups.append(f)
    return name, summarise(runs, groups)


def main():
    splits = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    names = ["cifar|seen", "cifar|heldout"] + [f"digits|{m}|{p}" for m in me.MENUS for p in ["seen", "heldout"]]
    with Pool(int(os.environ.get("WORKERS", len(names)))) as pool:
        res = dict(pool.map(task, [(n, splits) for n in names], chunksize=1))
    for n in names:
        print(n, json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2)) for k, v in res[n].items()}), flush=True)
    res["_splits"] = splits
    json.dump(res, open(ROOT / "results" / "label_free_baselines.json", "w"), indent=1)


if __name__ == "__main__":
    main()

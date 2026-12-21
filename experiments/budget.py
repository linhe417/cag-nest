"""Gain as a function of the number N of labelled domains.

CAG uses N/2 domains as reference and N/2 for calibration; the learned
selector trains on N/2 and calibrates on N/2. All other domains are test
domains. Two calibration scores are compared for each method: one that
blocks every harmful candidate, and one that uses only the selected action.
"""
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import meta_eval as me  # noqa: E402
import cifar10c as cf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ALPHA = 0.1
rng = np.random.default_rng(11)
I1 = int(np.searchsorted(me.GRID, 1.0))


def q(scores, alpha=ALPHA):
    return me.conformal_tau(np.asarray(scores, float), alpha)


def cag_pick(c):
    gs = {a: me.gamma_star_grid(c["lcb"][a]) for a in c["lcb"]}
    a = max(gs, key=lambda k: (gs[k], c["lcb"][k][I1]))
    return a, gs[a]


def run_methods(train, cal, test, menu):
    """train: domains for the learned selector; cal: calibration domains.
    CAG caches were built with reference = train (same budget)."""
    res = {}

    def summ(acts):
        g = [0.0 if a == "keep" else c["gains"][a] for c, a in zip(test, acts)]
        h = [a != "keep" and c["gains"][a] <= 0 for c, a in zip(test, acts)]
        return dict(harm=float(np.mean(h)), gain=100 * float(np.mean(g)),
                    deploy=float(np.mean([a != "keep" for a in acts])))

    # CAG, original any-harmful score
    gh = me.calibrate_gamma([me.cag_score(c) for c in cal], ALPHA, floor=float(me.GRID[0]))
    res["CAG conformal (any)"] = summ([me.cag_decide(c, gh) for c in test])
    # CAG, selection-aware
    sc = []
    for c in cal:
        a, gs = cag_pick(c)
        sc.append(gs if c["gains"][a] <= 0 else 0.0)
    gsel = q(sc)
    acts = []
    for c in test:
        a, gs = cag_pick(c)
        acts.append(a if gsel < gs else "keep")
    res["CAG conformal (selection-aware)"] = summ(acts)

    # learned selector
    X = np.array([c["feats"][a] for c in train for a in menu])
    y = np.array([c["gains"][a] for c in train for a in menu])
    rf = RandomForestRegressor(100, min_samples_leaf=3, random_state=0, n_jobs=1).fit(X, y)
    P = lambda c: dict(zip(menu, rf.predict(np.array([c["feats"][a] for a in menu]))))
    pc = [P(c) for c in cal]
    pt = [P(c) for c in test]
    tau_any = q([max([v for a, v in p.items() if c["gains"][a] <= 0], default=-math.inf)
                 for c, p in zip(cal, pc)])
    acts = []
    for p in pt:
        a = max(p, key=p.get); acts.append(a if p[a] > tau_any else "keep")
    res["learned conformal (any)"] = summ(acts)
    sc = []
    for c, p in zip(cal, pc):
        a = max(p, key=p.get); sc.append(p[a] if c["gains"][a] <= 0 else -math.inf)
    tau_sel = q(sc)
    acts = []
    for p in pt:
        a = max(p, key=p.get); acts.append(a if p[a] > tau_sel else "keep")
    res["learned conformal (selection-aware)"] = summ(acts)
    res["oracle"] = dict(harm=0.0, gain=100 * float(np.mean([max(0.0, max(c["gains"].values())) for c in test])),
                         deploy=float("nan"))
    return res


def budget_curve(worlds, menu, budgets, reps):
    out = {}
    for n in budgets:
        runs = []
        for _ in range(reps):
            p = rng.permutation(len(worlds))
            lab = [worlds[i] for i in p[:n]]
            test_w = [worlds[i] for i in p[n:]]
            half = n // 2
            ref_w, cal_w = lab[:half], lab[half:]
            refs = {a: me.ref_counts(ref_w, menu, a, "consensus") for a in menu}
            cache = lambda ws: [me.world_cache(w, menu, refs, "consensus") for w in ws]
            runs.append(run_methods(cache(ref_w), cache(cal_w), cache(test_w), menu))
        out[n] = {k: {m: float(np.nanmean([r[k][m] for r in runs])) for m in ["harm", "gain", "deploy"]}
                  for k in runs[0]}
        print(n, json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2)) for k, v in out[n].items()}),
              flush=True)
    return out


def main():
    me.GRID = np.exp(np.linspace(math.log(0.2), math.log(50), 40))  # coarser grid for speed
    global I1
    I1 = int(np.searchsorted(me.GRID, 1.0))
    report = {}
    C = pickle.load(open(ROOT / "results" / "cifar10c_worlds.pkl", "rb"))
    print("== CIFAR-10-C", flush=True)
    report["cifar"] = budget_curve(C, cf.MENU, [20, 32, 64, 128, 200], reps=10)
    D = pickle.load(open(ROOT / "results" / "meta_worlds.pkl", "rb"))
    for name, menu in [("tta", me.MENUS["tta"])]:
        print(f"== Digits {name}", flush=True)
        report[f"digits_{name}"] = budget_curve(D, menu, [20, 32, 64, 128, 300], reps=10)
    json.dump(report, open(ROOT / "results" / "budget.json", "w"), indent=1)


if __name__ == "__main__":
    main()

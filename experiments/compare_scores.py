"""Stratified CAG, CAG-model and the learned selector on identical splits
with few labelled domains (20 repetitions).
"""
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
import gridsup as im  # noqa: E402
import context_model as i2  # noqa: E402
import meta_eval as me  # noqa: E402
import cifar10c as cf  # noqa: E402

GRID = np.exp(np.linspace(math.log(0.05), math.log(50), 30))
im.GRID = GRID
i2.GRID = GRID
rng = np.random.default_rng(99)


def one(worlds, menu, n):
    p = rng.permutation(len(worlds))
    lab, test = [worlds[i] for i in p[:n]], [worlds[i] for i in p[n:]]
    R, C = lab[:n // 2], lab[n // 2:]
    refs = {a: me.ref_counts(R, menu, a, "consensus") for a in menu}
    pooled = im.pooled_of(refs)
    model = i2.fit_pattern_model(R, menu)
    out = {}
    # stratified CAG
    s_cal = [im.decisions(im.prep(w, menu, refs, pooled))["cag_lcb"] for w in C]
    s_tst = [(im.decisions(c := im.prep(w, menu, refs, pooled))["cag_lcb"]) for w in test]
    g = me.conformal_tau(np.array([im.sup_score(d) for d in s_cal]), im.ALPHA)
    o = [im.apply_rule(d, g) for d in s_tst]
    out["CAG strata"] = dict(harm=float(np.mean([a and b <= 0 for a, b in o])), gain=100 * float(np.mean([b for _, b in o])))
    # CAG-model, learned selector, oracle
    r = i2.evaluate_lite([i2.prep(w, menu, model) for w in R], [i2.prep(w, menu, model) for w in C],
                         [i2.prep(w, menu, model) for w in test], menu)
    out["CAG-model"] = r["cag_model"]; out["learned"] = r["learned"]; out["oracle"] = r["oracle"]
    return out


def main():
    rep = {}
    D = pickle.load(open(ROOT / "results" / "meta_worlds.pkl", "rb"))
    C = pickle.load(open(ROOT / "results" / "cifar10c_worlds.pkl", "rb"))
    for name, worlds, menu in [("digits_tta", D, me.MENUS["tta"]), ("digits_replace", D, me.MENUS["replace"]),
                               ("cifar", C, cf.MENU)]:
        for n in [20, 32]:
            runs = [one(worlds, menu, n) for _ in range(20)]
            rep[f"{name}|N={n}"] = {k: {m: float(np.mean([r[k][m] for r in runs])) for m in runs[0][k]}
                                    for k in runs[0]}
            rep[f"{name}|N={n}"]["_se_gain"] = {k: float(np.std([r[k]["gain"] for r in runs]) / math.sqrt(len(runs)))
                                                for k in runs[0]}
            im.show(f"{name} N={n}", {k: v for k, v in rep[f"{name}|N={n}"].items() if not k.startswith("_")})
            print("   s.e. gain", {k: round(v, 2) for k, v in rep[f"{name}|N={n}"]["_se_gain"].items()}, flush=True)
    json.dump(rep, open(ROOT / "results" / "compare_scores.json", "w"), indent=1)


if __name__ == "__main__":
    main()

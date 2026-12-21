"""Stress tests and diagnostics (alpha = 0.1).

shift      Reference and calibration domains come from one part of the
           domain space and test domains from another, so the calibration
           and test domains are not exchangeable. 5 random reference /
           calibration splits of the source part per scenario.
strata     Sensitivity of CAG conformal to the stratification, seen protocol,
           100 splits; for consensus strata also the result by batch size.
gamma_star Is the robustness value Gamma* informative? For every (test domain,
           update) pair: AUROC for separating harmful (gain <= 0) from helpful
           updates, against confidence and ATC differences and the learned
           selector's prediction; harm rate by Gamma* bin.
Usage: python stress.py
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
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
import meta_eval as me  # noqa: E402
import cifar10c as cf  # noqa: E402
import head_to_head as hh  # noqa: E402
from meta_build import GEOM  # noqa: E402

ALPHA = 0.1
_base_strata = me.strata_for


def strata_for(w, menu, a, kind):
    if kind == "consensus_conf0":
        base = _base_strata(w, menu, a, "consensus")
        return base * 4 + np.digitize(w["c0"], [0.5, 0.7, 0.9])
    return _base_strata(w, menu, a, kind)


me.strata_for = strata_for
KEEP = ["CAG conformal", "conf conformal", "atc conformal", "always best-on-cal", "learned selector conformal"]


def worlds_of(src):
    return pickle.load(open(ROOT / "results" / ("cifar10c_worlds.pkl" if src == "cifar" else "meta_worlds.pkl"), "rb"))


def is_geom(w):
    return any(f in GEOM for f in w["fams"])


SCENARIOS = {
    "cifar|severity low->high": ("cifar", lambda w: w["sev"] <= 2, lambda w: w["sev"] >= 3),
    "cifar|severity high->low": ("cifar", lambda w: w["sev"] >= 2, lambda w: w["sev"] <= 1),
    "cifar|prior uniform->skewed": ("cifar", lambda w: w["regime"] == "uniform", lambda w: w["regime"] == "skewed"),
    "cifar|prior skewed->uniform": ("cifar", lambda w: w["regime"] == "skewed", lambda w: w["regime"] == "uniform"),
    "cifar|batch 128->16": ("cifar", lambda w: w["b"] == 128, lambda w: w["b"] == 16),
    "cifar|batch 16->128": ("cifar", lambda w: w["b"] == 16, lambda w: w["b"] == 128),
}
# Prior shift covered by calibration: R and C hold every uniform domain and the
# skewed domains of one half of the corruptions; T holds the skewed domains of
# the other half (each corruption family is split across the two halves).
SKEW_A = {"gaussian_noise", "impulse_noise", "glass_blur", "zoom_blur", "frost", "brightness",
          "elastic_transform", "jpeg_compression"}


def _skew_cov(half):
    def is_src(w):
        return w["regime"] == "uniform" or (w["regime"] == "skewed" and (w["fams"][0] in SKEW_A) == half)

    def is_tgt(w):
        return w["regime"] == "skewed" and (w["fams"][0] in SKEW_A) != half
    return is_src, is_tgt


SCENARIOS["cifar|prior skew-covered A->B"] = ("cifar",) + _skew_cov(True)
SCENARIOS["cifar|prior skew-covered B->A"] = ("cifar",) + _skew_cov(False)
# ACS income worlds (acs_build.py): natural shifts across years, batch sizes and income levels.
SCENARIOS["acs|year 2014,2016->2018"] = ("acs", lambda w: w["sev"] <= 1, lambda w: w["sev"] == 2)
SCENARIOS["acs|batch 16->128"] = ("acs", lambda w: w["b"] == 16, lambda w: w["b"] == 128)
SCENARIOS["acs|batch 128->16"] = ("acs", lambda w: w["b"] == 128, lambda w: w["b"] == 16)
SCENARIOS["acs|income low->high states"] = ("acs", lambda w: not w["rich"], lambda w: w["rich"])
for _m in ["tta", "replace"]:
    SCENARIOS.update({
        f"digits_{_m}|one family->two": ("digits", lambda w: len(w["fams"]) == 1, lambda w: len(w["fams"]) == 2),
        f"digits_{_m}|photometric->geometric": ("digits", lambda w: not is_geom(w), is_geom),
        f"digits_{_m}|geometric->photometric": ("digits", is_geom, lambda w: not is_geom(w)),
        f"digits_{_m}|batch >=64 -> <=16": ("digits", lambda w: w["b"] >= 64, lambda w: w["b"] <= 16),
    })


def menu_of(name):
    s = name.split("|")[0]
    return cf.MENU if s == "cifar" else me.MENUS[s.split("_")[1]]


def shift_job(args):
    name, i = args
    src, is_src, is_tgt = SCENARIOS[name]
    menu = menu_of(name)
    W = worlds_of(src)
    S = [w for w in W if is_src(w)]
    T = [w for w in W if is_tgt(w)]
    rng = np.random.default_rng([zlib.crc32(name.encode()), i])
    p = rng.permutation(len(S))
    R, C = [S[j] for j in p[:len(S) // 2]], [S[j] for j in p[len(S) // 2:]]
    refs = {a: me.ref_counts(R, menu, a, "consensus") for a in menu}
    base = me.evaluate([me.world_cache(w, menu, refs, "consensus") for w in C],
                       [me.world_cache(w, menu, refs, "consensus") for w in T], ALPHA)
    out = {k: {m: float(v[m]) for m in ["harm", "deploy", "gain"]} for k, v in base.items() if k in KEEP}
    r = hh.run_split(R, C, T, menu)
    for k in ["CAG strata", "CAG-blend K=16", "CAG-blend K=64", "learned rf", "learned_cv", "oracle"]:
        out[k] = r[k]
    out["_sizes"] = [len(R), len(C), len(T)]
    return ("shift", name, i), out


def strata_job(args):
    setting, kind = args
    menu = cf.MENU if setting == "cifar" else me.MENUS[setting.split("_")[1]]
    W = worlds_of("cifar" if setting == "cifar" else "digits")
    rng = np.random.default_rng([zlib.crc32(f"{setting}{kind}".encode())])
    if setting == "cifar":
        perm = rng.permutation(len(W))
        R, pool, n_cal = [W[i] for i in perm[:100]], [W[i] for i in perm[100:]], 130
    else:
        R, pool, n_cal = W[:100], W[100:], 200
    refs = {a: me.ref_counts(R, menu, a, kind) for a in menu}
    caches = [me.world_cache(w, menu, refs, kind) for w in pool]
    bs = np.array([w["b"] for w in pool])
    runs, by_b = [], {}
    for _ in range(100):
        p = rng.permutation(len(caches))
        cal, tst = p[:n_cal], p[n_cal:]
        r = me.evaluate([caches[i] for i in cal], [caches[i] for i in tst], ALPHA)
        runs.append({k: r[k] for k in ["CAG conformal", "oracle"]})
        if kind == "consensus":
            g_hat = r["_gamma_hat"]
            for b in np.unique(bs[tst]):
                o = [me.outcome(caches[i], me.cag_decide(caches[i], g_hat)) for i in tst if bs[i] == b]
                by_b.setdefault(int(b), []).append((np.mean([x[1] for x in o]), 100 * np.mean([x[0] for x in o]),
                                                    100 * np.mean([max(0.0, max(caches[i]["gains"].values()))
                                                                   for i in tst if bs[i] == b])))
    out = {k: {m: float(np.nanmean([float(r[k][m]) for r in runs])) for m in ["harm", "deploy", "gain"]}
           for k in runs[0]}
    if by_b:
        out["by_batch"] = {b: dict(harm=float(np.mean([x[0] for x in v])), gain=float(np.mean([x[1] for x in v])),
                                   oracle=float(np.mean([x[2] for x in v]))) for b, v in sorted(by_b.items())}
    return ("strata", setting, kind), out


def gamma_job(setting):
    menu = cf.MENU if setting == "cifar" else me.MENUS[setting.split("_")[1]]
    W = worlds_of("cifar" if setting == "cifar" else "digits")
    if setting == "cifar":
        perm = np.random.default_rng(0).permutation(len(W))
        R, pool = [W[i] for i in perm[:100]], [W[i] for i in perm[100:]]
    else:
        R, pool = W[:100], W[100:]
    refs = {a: me.ref_counts(R, menu, a, "consensus") for a in menu}
    tr = [me.world_cache(w, menu, refs, "consensus") for w in R]
    te = [me.world_cache(w, menu, refs, "consensus") for w in pool]
    rf = RandomForestRegressor(200, min_samples_leaf=3, random_state=0, n_jobs=1).fit(
        np.array([c["feats"][a] for c in tr for a in menu]), np.array([c["gains"][a] for c in tr for a in menu]))
    rows = []
    for c in te:
        pred = dict(zip(menu, rf.predict(np.array([c["feats"][a] for a in menu]))))
        for a in menu:
            gs = me.gamma_star_grid(c["lcb"][a])
            rows.append(dict(gs=gs, gain=c["gains"][a], conf=c["conf"][a], atc=c["atc"][a], learned=pred[a]))
    helpful = np.array([r["gain"] > 0 for r in rows])
    gs = np.array([r["gs"] for r in rows])
    score = {"Gamma* (CAG)": np.log(np.clip(gs, 0.05, 1e3)),
             "confidence difference": np.array([r["conf"] for r in rows]),
             "ATC difference": np.array([r["atc"] for r in rows]),
             "learned selector prediction": np.array([r["learned"] for r in rows])}
    auroc = {k: float(roc_auc_score(helpful, v)) for k, v in score.items()}
    bins = [("not certified on the grid", gs == 0), ("(0, 1]", (gs > 0) & (gs <= 1)),
            ("(1, 1.5]", (gs > 1) & (gs <= 1.5)),
            ("(1.5, 2]", (gs > 1.5) & (gs <= 2)), ("(2, 4]", (gs > 2) & (gs <= 4)), ("> 4", gs > 4)]
    table = {}
    for name, mask in bins:
        if mask.any():
            g = np.array([r["gain"] for r in rows])[mask]
            table[name] = dict(n=int(mask.sum()), harmful_rate=float((g <= 0).mean()), mean_gain=100 * float(g.mean()))
    return ("gamma_star", setting, ""), dict(auroc=auroc, by_gamma_star=table, n_pairs=len(rows),
                                             helpful_rate=float(helpful.mean()))


def job(j):
    kind, args = j
    return {"shift": shift_job, "strata": strata_job, "gamma": gamma_job}[kind](args)


def main():
    jobs = [("gamma", s) for s in ["cifar", "digits_tta", "digits_replace"]]
    jobs += [("strata", (s, k)) for s in ["cifar", "digits_tta", "digits_replace"]
             for k in ["conf0", "consensus", "consensus_collapse", "consensus_conf0"]]
    jobs += [("shift", (n, i)) for n in SCENARIOS for i in range(5)]
    with Pool(int(os.environ.get("WORKERS", os.cpu_count()))) as pool:
        res = pool.map(job, jobs, chunksize=1)
    report = {"shift": {}, "strata": {}, "gamma_star": {}}
    for (kind, a, b), r in res:
        if kind == "strata":
            report["strata"].setdefault(a, {})[b] = r
        elif kind == "gamma_star":
            report["gamma_star"][a] = r
    for n in SCENARIOS:
        runs = [r for (kind, a, _), r in res if kind == "shift" and a == n]
        ms = [k for k in runs[0] if not k.startswith("_")]
        report["shift"][n] = {k: {m: float(np.nanmean([r[k][m] for r in runs])) for m in ["harm", "deploy", "gain"]}
                              for k in ms}
        report["shift"][n]["_sizes"] = runs[0]["_sizes"]
        print(n, json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2))
                             for k, v in report["shift"][n].items() if not k.startswith("_")}), flush=True)
    for s, r in report["strata"].items():
        print("strata", s, json.dumps({k: (round(100 * v["CAG conformal"]["harm"], 1),
                                           round(v["CAG conformal"]["gain"], 2)) for k, v in r.items()}))
    for s, r in report["gamma_star"].items():
        print("gamma*", s, json.dumps(r["auroc"]))
    json.dump(report, open(ROOT / "results" / "stress.json", "w"), indent=1)


if __name__ == "__main__":
    main()

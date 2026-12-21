"""Compare decision rules on the cached splits of prep_cache.py (seconds, not hours).

A rule maps (pc, pt, oof, menu) to outcomes on T. Defined here:
  single v1 / single v2 deep            CAG-blend on whole updates
  post-gate v1 t / post-gate v2 deep t  CAG-blend decision, gated update deployed
  gate+comb v1 / gate+comb v2 deep      gated and combined candidates in the menu
  choose(base, alt, delta)              alt if its paired out-of-fold gain over
                                        base passes a one-sided test at level
                                        delta / (number of alternatives)
Usage: python rules_fast.py [quick]   (quick: 2 repetitions, no held-out groups)
       SETTINGS=a,b restricts the evaluation to those settings (output rules_fast_a_b.json).
"""
import json
import math
import os
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
from statistics import NormalDist

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
import blend as bl  # noqa: E402
import meta_eval as me  # noqa: E402
import point_gate_rich as pgr  # noqa: E402
import point_postgate as ppg  # noqa: E402
import prep_cache as pcache  # noqa: E402

ALPHA = 0.1
KAPPAS = [0.25, 0.5, 0.75]
SHIFTS = [2, 4, 6]
I1 = int(np.argmin(np.abs(np.log(bl.GRID))))
NM = {"v1": "CAG-blend v1", "v2 deep": "CAG-blend v2 deep"}


def calibrated(dec, pc, pt):
    g = me.conformal_tau(np.array([bl.sup_score(dec(c)) for c in pc]), ALPHA)
    return [bl.apply_rule(dec(c), g) for c in pt]


def shrink_decisions(c, menu, nm, kappa, use_comb):
    """Gated (and combined) candidates keep only (1 - kappa) of their bound's excess over the full update."""
    res = []
    for gi in range(len(bl.GRID)):
        full = {a: float(c["act"][a]["D"][nm][:, gi].sum() / c["m"]) for a in menu}
        s = dict(full)
        for a in menu:
            x = float(c["act"][f"{a}|{nm}"]["D"][nm][:, gi].sum() / c["m"])
            s[f"{a}|{nm}"] = full[a] + (1 - kappa) * (x - full[a])
        if use_comb:
            x = float(c["act"][f"comb|{nm}"]["D"][nm][:, gi].sum() / c["m"])
            b = max(full.values())
            s[f"comb|{nm}"] = b + (1 - kappa) * (x - b)
        k = max(s, key=s.get)
        res.append((s[k] > 0, c["act"][k]["gain"] if s[k] > 0 else 0.0))
    return res


def penalised_decisions(c, menu, nm, shift, use_comb):
    """Point-wise candidates are scored shift grid steps more conservatively than whole updates."""
    G = len(bl.GRID)
    res = []
    for gi in range(G):
        gj = min(gi + shift, G - 1)
        s = {a: float(c["act"][a]["D"][nm][:, gi].sum() / c["m"]) for a in menu}
        for a in menu:
            s[f"{a}|{nm}"] = float(c["act"][f"{a}|{nm}"]["D"][nm][:, gj].sum() / c["m"])
        if use_comb:
            s[f"comb|{nm}"] = float(c["act"][f"comb|{nm}"]["D"][nm][:, gj].sum() / c["m"])
        k = max(s, key=s.get)
        res.append((s[k] > 0, c["act"][k]["gain"] if s[k] > 0 else 0.0))
    return res


def loose_gate_decisions(c, menu, t, kappa):
    """Gates at a threshold t < 0 (v2 deep scores), shrunk by kappa, competing with whole updates."""
    nm = "CAG-blend v2 deep"
    res = []
    for gi in range(len(bl.GRID)):
        s, gain = {}, {}
        for a in menu:
            D = c["act"][a]["D"][nm]
            full = float(D[:, gi].sum() / c["m"])
            x = float(D[D[:, I1] > t, gi].sum() / c["m"]) if len(D) else 0.0
            s[a], gain[a] = full, c["act"][a]["gain"]
            s[("g", a)], gain[("g", a)] = full + (1 - kappa) * (x - full), c["post"][(a, t)]
        k = max(s, key=s.get)
        res.append((s[k] > 0, gain[k] if s[k] > 0 else 0.0))
    return res


def loose_gate_point(c, menu, t, kappa):
    """As loose_gate_decisions, but among candidates with a positive bound deploy the one with the
    largest Gamma = 1 estimate."""
    nm = "CAG-blend v2 deep"
    res = []
    for gi in range(len(bl.GRID)):
        s, est, gain = {}, {}, {}
        for a in menu:
            D = c["act"][a]["D"][nm]
            full = float(D[:, gi].sum() / c["m"])
            keep = D[:, I1] > t if len(D) else np.zeros(0, bool)
            x = float(D[keep, gi].sum() / c["m"]) if len(D) else 0.0
            s[a], est[a], gain[a] = full, float(D[:, I1].sum() / c["m"]) if len(D) else 0.0, c["act"][a]["gain"]
            s[("g", a)] = full + (1 - kappa) * (x - full)
            est[("g", a)] = float(D[keep, I1].sum() / c["m"]) if len(D) else 0.0
            gain[("g", a)] = c["post"][(a, t)]
        ok = [k for k in s if s[k] > 0]
        if not ok:
            res.append((False, 0.0))
            continue
        k = max(ok, key=lambda k: est[k])
        res.append((True, gain[k]))
    return res


def gate_decide(c, menu, nm):
    """Choose the update by its whole-update bound, deploy its gated version if the gated bound is positive."""
    res = []
    for gi in range(len(bl.GRID)):
        full = {a: float(c["act"][a]["D"][nm][:, gi].sum() / c["m"]) for a in menu}
        a = max(full, key=full.get)
        x = float(c["act"][f"{a}|{nm}"]["D"][nm][:, gi].sum() / c["m"])
        res.append((x > 0, c["act"][f"{a}|{nm}"]["gain"] if x > 0 else 0.0))
    return res


def base_rules(menu):
    R = {}
    for tag, nm in NM.items():
        R[f"single {tag}"] = lambda c, nm=nm: ppg.decisions(c, menu, nm, None)
        for t in ppg.TS:
            R[f"post-gate {tag} t={t}"] = lambda c, nm=nm, t=t: ppg.decisions(c, menu, nm, t)
        names = list(menu) + [f"{a}|{nm}" for a in menu] + [f"comb|{nm}"]
        R[f"gate+comb {tag}"] = lambda c, nm=nm, names=names: pgr.decisions(c, names, nm)
        R[f"gate only {tag}"] = lambda c, nm=nm: pgr.decisions(c, list(menu) + [f"{a}|{nm}" for a in menu], nm)
        R[f"gate-decide {tag}"] = lambda c, nm=nm: gate_decide(c, menu, nm)
        for kappa in KAPPAS:
            R[f"shrink {tag} k={kappa}"] = lambda c, nm=nm, k=kappa: shrink_decisions(c, menu, nm, k, True)
            R[f"shrink gate {tag} k={kappa}"] = lambda c, nm=nm, k=kappa: shrink_decisions(c, menu, nm, k, False)
        for sh in SHIFTS:
            R[f"penalty {tag} +{sh}"] = lambda c, nm=nm, sh=sh: penalised_decisions(c, menu, nm, sh, True)
    for t in [-0.1, -0.2]:
        for kappa in [0.0, 0.5]:
            R[f"loose gate t={t} k={kappa}"] = lambda c, t=t, k=kappa: loose_gate_decisions(c, menu, t, k)
    R["loose gate point t=-0.1 k=0.5"] = lambda c: loose_gate_point(c, menu, -0.1, 0.5)
    return R


def choose(oof_gain, base, alts, delta):
    z = float(NormalDist().inv_cdf(1 - delta / len(alts)))
    ok = []
    for v in alts:
        d = np.array(oof_gain[v]) - np.array(oof_gain[base])
        if d.mean() - z * d.std(ddof=1) / math.sqrt(len(d)) > 0:
            ok.append(v)
    return max(ok, key=lambda v: float(np.mean(oof_gain[v]))) if ok else base


SELECTORS = {
    "select: single v1 -> {gate+comb v2 deep} d=0.05": ("single v1", ["gate+comb v2 deep"], 0.05),
    "select: single v1 -> {gate+comb v2 deep} d=0.2": ("single v1", ["gate+comb v2 deep"], 0.2),
    "select: post-gate v1 t=0.0 -> {gate+comb v2 deep} d=0.05": ("post-gate v1 t=0.0", ["gate+comb v2 deep"], 0.05),
    "select: post-gate v1 t=0.0 -> {gate+comb v2 deep} d=0.2": ("post-gate v1 t=0.0", ["gate+comb v2 deep"], 0.2),
    "select: single v1 -> {shrink v2 deep, gate+comb v2 deep} d=0.1":
        ("single v1", ["shrink v2 deep k=0.25", "shrink v2 deep k=0.5", "shrink v2 deep k=0.75",
                       "gate+comb v2 deep"], 0.1),
    "select: single v1 -> {all} d=0.05": ("single v1", None, 0.05),
    "select: single v1 -> {all} d=0.2": ("single v1", None, 0.2),
    "select: single v1 -> {all} mean": ("single v1", None, None),
}


def evaluate(split):
    menu, pc, pt, oof = split["menu"], split["pc"], split["pt"], split["oof"]
    rules = base_rules(menu)
    out = {k: calibrated(dec, pc, pt) for k, dec in rules.items()}
    oofg = {k: [x for _, x in calibrated(dec, oof, oof)] for k, dec in rules.items()}
    for nm, (base, alts, delta) in SELECTORS.items():
        alts = alts or [k for k in rules if k != base]
        if delta is None:
            c = max([base] + alts, key=lambda v: float(np.mean(oofg[v])))
        else:
            c = choose(oofg, base, alts, delta)
        out[nm] = out[c]
        out[f"_c {nm}"] = c
    best = [max(c["act"][a]["gain"] for a in menu) for c in pt]
    out["oracle single"] = [(b > 0, max(0.0, b)) for b in best]
    out["_groups"] = split["groups"]
    return out


def evaluate_key(k):
    return evaluate(pcache.load(k))


def summarise(runs, key):
    gains = [100 * np.mean([g for _, g in r[key]]) for r in runs]
    harm = np.mean([np.mean([d and g <= 0 for d, g in r[key]]) for r in runs])
    return {"harm": float(harm), "gain": float(np.mean(gains))}


def main():
    quick = len(sys.argv) > 1 and sys.argv[1] == "quick"
    keys = pcache.keys()
    only = [x.strip() for x in os.environ.get("SETTINGS", "").split(",") if x.strip()]
    if only:
        keys = [k for k in keys if k.split("__")[1] in only]
    if quick:
        keys = [k for k in keys if k.startswith("seen") and int(k.split("__")[3]) < 2]
    with Pool(int(os.environ.get("WORKERS", 8))) as pool:
        outs = pool.map(evaluate_key, keys, chunksize=1)
    buckets = defaultdict(list)
    for k, o in zip(keys, outs):
        buckets[pcache.bucket(k)].append(o)
    report = {}
    for bk, runs in sorted(buckets.items()):
        ks = [k for k in runs[0] if not k.startswith("_")]
        ref = np.array([100 * np.mean([g for _, g in r["single v1"]]) for r in runs])
        report[bk] = {}
        for k in ks:
            s = summarise(runs, k)
            d = np.array([100 * np.mean([x for _, x in r[k]]) for r in runs]) - ref
            s["diff"] = [float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else 0.0]
            report[bk][k] = s
        report[bk]["_n"] = len(runs)
        print(f"\n{bk} (n={len(runs)})")
        for k in ks:
            s = report[bk][k]
            print(f"  {k:58s} {100 * s['harm']:5.1f} / {s['gain']:5.2f}  ({s['diff'][0]:+.2f} +- {s['diff'][1]:.2f})")
    name = "rules_fast_quick.json" if quick else "rules_fast.json"
    if only:
        name = name.replace(".json", "_" + "_".join(only) + ".json")
    json.dump(report, open(ROOT / "results" / name, "w"), indent=1)


if __name__ == "__main__":
    main()

"""Variants of the nested rule ("choose once, then certify") on the cached splits.

Candidates as in rules_mask.py: whole updates and gated updates (threshold
t on the v2 deep scores, a fraction kappa of the excess bound discounted).
A nested rule fixes one candidate per domain and deploys it at Gamma iff its
discounted bound at Gamma is positive. Choices compared here:
  at Gamma = 1          largest discounted bound at Gamma = 1 (rules_mask "loose fixed")
  certifiable at g0     among candidates with a positive bound at grid index g0, the one
                        with the largest bound at Gamma = 1 ("est") or at g0 ("bound");
                        if none, the Gamma = 1 choice
  g0 = oof              g0 is the calibrated index of the Gamma = 1 rule on the
                        out-of-fold reference domains (calibration domains untouched)
  debiased choice       largest predicted gain, from a per-candidate line fitted on the
                        out-of-fold reference domains (RULESET=debias)
  comb                  the point-wise combination of the menu as an extra candidate
                        (RULESET=comb)
Usage: python rules_fixed.py [setting-substring]
"""
import json
import math
import os
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
import blend as bl  # noqa: E402
import meta_eval as me  # noqa: E402
import point_postgate as ppg  # noqa: E402
import prep_aux as pa  # noqa: E402
import prep_cache as pc  # noqa: E402
import rules_fast as rf  # noqa: E402
import rules_mask as rm  # noqa: E402

I1 = rf.I1
G = len(bl.GRID)


def nested(t=-0.1, kappa=0.5, g0=None, by="est"):
    kind = f"d>{t}"

    def dec(cx):
        c, x, menu = cx
        cand = rm.candidates(c, x, menu, [kind], kappa)
        keys = list(cand)
        k = max(keys, key=lambda k: cand[k][0][I1])
        if g0 is not None:
            ok = [j for j in keys if cand[j][0][g0] > 0]
            if ok:
                k = max(ok, key=(lambda j: cand[j][0][I1]) if by == "est" else (lambda j: cand[j][0][g0]))
        s, _, g = cand[k]
        return [(True, g) if s[gi] > 0 else (False, 0.0) for gi in range(G)]
    return dec


def debias_fit(S, A, menu, t=-0.1, kappa=0.5):
    """Per candidate, a least-squares line gain ~ a + b * (discounted bound at Gamma = 1) on the
    out-of-fold reference domains."""
    pts = defaultdict(list)
    for c, x in zip(S["oof"], A["oof"]):
        for k, (s, _, g) in rm.candidates(c, x, menu, [f"d>{t}"], kappa).items():
            pts[k].append((s[I1], g))
    fit = {}
    for k, v in pts.items():
        e, g = np.array(v).T
        if len(e) >= 5 and e.var() > 1e-12:
            b, a = np.polyfit(e, g, 1)
        else:
            a, b = float(np.mean(g - e)), 1.0
        fit[k] = (float(a), float(b))
    return fit


def nested_debiased(fit, t=-0.1, kappa=0.5, g0=None):
    kind = f"d>{t}"

    def dec(cx):
        c, x, menu = cx
        cand = rm.candidates(c, x, menu, [kind], kappa)
        keys = list(cand)
        pred = {k: fit.get(k, (0.0, 1.0))[0] + fit.get(k, (0.0, 1.0))[1] * cand[k][0][I1] for k in keys}
        pool = keys
        if g0 is not None:
            ok = [j for j in keys if cand[j][0][g0] > 0]
            pool = ok or keys
        k = max(pool, key=pred.get)
        s, _, g = cand[k]
        return [(True, g) if s[gi] > 0 else (False, 0.0) for gi in range(G)]
    return dec


def nested_comb(kappa_comb, t=-0.1, kappa=0.5):
    """Nested rule whose candidates also include the point-wise combination of the menu (largest
    v2 deep score per point), credited with (1 - kappa_comb) of its excess over the best whole update."""
    kind = f"d>{t}"
    ck = f"comb|{rm.V2}"

    def dec(cx):
        c, x, menu = cx
        cand = rm.candidates(c, x, menu, [kind], kappa)
        best = np.max([cand[a][0] for a in menu], axis=0)
        xc = c["act"][ck]["D"][rm.V2].sum(0) / c["m"] if len(c["act"][ck]["D"][rm.V2]) else np.zeros(G)
        cand["comb"] = (best + (1 - kappa_comb) * (xc - best), 0.0, c["act"][ck]["gain"])
        k = max(cand, key=lambda k: cand[k][0][I1])
        s, _, g = cand[k]
        return [(True, g) if s[gi] > 0 else (False, 0.0) for gi in range(G)]
    return dec


def oof_index(S, A, menu):
    oo = [(c, x, menu) for c, x in zip(S["oof"], A["oof"])]
    dec = nested()
    tau = me.conformal_tau(np.array([bl.sup_score(dec(cx)) for cx in oo]), rf.ALPHA)
    if not np.isfinite(tau):
        return G - 1
    idx = np.nonzero(bl.GRID > tau)[0]
    return int(idx[0]) if idx.size else G - 1


def evaluate(key):
    S, A = pc.load(key), pa.load(key)
    menu = S["menu"]
    pcx = [(c, x, menu) for c, x in zip(S["pc"], A["pc"])]
    ptx = [(c, x, menu) for c, x in zip(S["pt"], A["pt"])]
    g_oof = oof_index(S, A, menu)
    if os.environ.get("RULESET") == "comb":
        rules = {
            "fixed at Gamma=1": nested(),
            "fixed + comb k=0.5": nested_comb(0.5),
            "fixed + comb k=0.75": nested_comb(0.75),
            "fixed + comb k=0.9": nested_comb(0.9),
        }
    elif os.environ.get("RULESET") == "debias":
        fit = debias_fit(S, A, menu)
        rules = {
            "fixed at Gamma=1": nested(),
            "fixed, debiased choice": nested_debiased(fit),
            "fixed, debiased choice, certifiable at oof": nested_debiased(fit, g0=g_oof),
            "fixed, debiased choice, certifiable at I1+3": nested_debiased(fit, g0=min(I1 + 3, G - 1)),
        }
    else:
        rules = {
            "fixed at Gamma=1": nested(),
            "fixed, certifiable at I1+3, est": nested(g0=min(I1 + 3, G - 1)),
            "fixed, certifiable at I1+6, est": nested(g0=min(I1 + 6, G - 1)),
            "fixed, certifiable at I1+9, est": nested(g0=min(I1 + 9, G - 1)),
            "fixed, certifiable at oof, est": nested(g0=g_oof),
            "fixed, certifiable at oof, bound": nested(g0=g_oof, by="bound"),
            "fixed t=-0.2": nested(t=-0.2),
            "fixed t=0.0": nested(t=0.0),
            "fixed k=0.25": nested(kappa=0.25),
            "fixed k=0.75": nested(kappa=0.75),
            "fixed t=-0.2, certifiable at oof, est": nested(t=-0.2, g0=g_oof),
        }
    out = {"single v1": rf.calibrated(lambda c: ppg.decisions(c, menu, rm.V1, None), S["pc"], S["pt"]),
           "_g_oof": g_oof}
    for name, dec in rules.items():
        out[name] = rf.calibrated(dec, pcx, ptx)
    return key, out


def main():
    sub = sys.argv[1] if len(sys.argv) > 1 else ""
    keys = [k for k in pc.keys() if sub in k and (pc.CACHE / f"{k}.aux").exists()]
    with Pool(int(os.environ.get("WORKERS", 4))) as pool:
        outs = pool.map(evaluate, keys, chunksize=1)
    buckets = defaultdict(list)
    for k, o in outs:
        buckets[pc.bucket(k)].append(o)
    report = {}
    for bk, runs in sorted(buckets.items()):
        ref = np.array([100 * np.mean([g for _, g in r["single v1"]]) for r in runs])
        report[bk] = {"_n": len(runs), "_g_oof": [r["_g_oof"] for r in runs]}
        print(f"\n{bk} (n={len(runs)}, oof index {np.mean([r['_g_oof'] for r in runs]):.1f}, I1 = {I1})")
        for k in [k for k in runs[0] if not k.startswith("_")]:
            s = rf.summarise(runs, k)
            d = np.array([100 * np.mean([g for _, g in r[k]]) for r in runs]) - ref
            s["diff"] = [float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else 0.0]
            s["deploy"] = float(np.mean([np.mean([dd for dd, _ in r[k]]) for r in runs]))
            report[bk][k] = s
            print(f"  {k:40s} {100 * s['harm']:5.1f} / {s['gain']:5.2f}  ({s['diff'][0]:+.2f} +- {s['diff'][1]:.2f})"
                  f"  deploy {s['deploy']:.2f}")
    tag = ("_" + os.environ["RULESET"] if os.environ.get("RULESET") else "") + ("_" + sub if sub else "")
    json.dump(report, open(ROOT / "results" / f"rules_fixed{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()

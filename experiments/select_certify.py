"""Select-then-certify: a learned selector proposes one update, CAG certifies it.

Rules compared on identical splits (alpha = 0.1):
    CAG-blend K=16      argmax of the blended lower bound, Gamma calibrated (baseline)
    learned_cv          CV-tuned gain regressor with a conformal threshold (baseline)
    STC strata          proposer = CV-tuned regressor; deploy its choice a* iff the
                        stratified lower bound LCB_Gamma(a*) > 0; Gamma calibrated
                        on the grid exactly as for CAG (the rule is monotone in
                        Gamma for a fixed a*, so the grid-sup calibration applies)
    STC blend           same, with the blended lower bound (K=16)
    learned AND CAG-blend   deploy only if both calibrated rules deploy the same
                        update (valid because each is valid on its own)

The proposer is fitted on the reference domains only, so calibration and test
domains stay exchangeable. Usage: python select_certify.py [reps]
"""
import json
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
import blend as bl  # noqa: E402
import gridsup as im  # noqa: E402
import context_model as i2  # noqa: E402
import meta_eval as me  # noqa: E402
import head_to_head as hh  # noqa: E402

ALPHA = 0.1


def fixed_decisions(c, name, a):
    lcb = c["act"][a]["D"][name].sum(0) / c["m"]
    g = c["act"][a]["gain"]
    return [(bool(v > 0), g if v > 0 else 0.0) for v in lcb]


def calibrated(pc, pt, dec_fn):
    g_hat = me.conformal_tau(np.array([bl.sup_score(dec_fn(c)) for c in pc]), ALPHA)
    return [bl.apply_rule(dec_fn(c), g_hat) for c in pt], g_hat


def summ(o):
    return dict(harm=float(np.mean([d and g <= 0 for d, g, *_ in o])),
                deploy=float(np.mean([d for d, *_ in o])),
                gain=100 * float(np.mean([g for _, g, *_ in o])))


def run_split(R, C, test, menu):
    refs = {a: me.ref_counts(R, menu, a, "consensus") for a in menu}
    pooled = im.pooled_of(refs)
    model = i2.fit_pattern_model(R, menu)
    nr = len(R)
    lams = {"strata": 0.0, "blend": nr / (nr + 16)}
    pc = [bl.prep(w, menu, model, refs, pooled, lams) for w in C]
    pt = [bl.prep(w, menu, model, refs, pooled, lams) for w in test]
    pr = [bl.prep(w, menu, model, refs, pooled, {"strata": 0.0}) for w in R]
    X = np.array([c["feats"][a] for c in pr for a in menu])
    y = np.array([c["act"][a]["gain"] for c in pr for a in menu])
    groups = np.repeat(np.arange(len(pr)), len(menu))
    choice = hh.cv_choice(X, y, groups)
    reg = hh.VARIANTS[choice]().fit(X, y)

    def propose(c):
        q = dict(zip(menu, reg.predict(np.array([c["feats"][a] for a in menu]))))
        a = max(q, key=q.get)
        return a, q[a]

    out = {"_cv_choice": choice}
    # baselines
    ob, _ = calibrated(pc, pt, lambda c: bl.decisions(c, "blend"))
    blend_pick = []
    g_hat_b = me.conformal_tau(np.array([bl.sup_score(bl.decisions(c, "blend")) for c in pc]), ALPHA)
    for c in pt:
        idx = np.nonzero(bl.GRID > g_hat_b)[0]
        if not np.isfinite(g_hat_b) or not idx.size:
            blend_pick.append(None)
            continue
        gi = idx[0]
        sc = {a: float(v["D"]["blend"][:, gi].sum() / c["m"]) for a, v in c["act"].items()}
        a = max(sc, key=sc.get)
        blend_pick.append(a if sc[a] > 0 else None)
    out["CAG-blend K=16"] = summ(ob)
    sc = [v if c["act"][a]["gain"] <= 0 else -math.inf for c in pc for a, v in [propose(c)]]
    tau = me.conformal_tau(np.array(sc), ALPHA)
    ol, lpick = [], []
    for c in pt:
        a, v = propose(c)
        ol.append((v > tau, c["act"][a]["gain"] if v > tau else 0.0))
        lpick.append(a if v > tau else None)
    out["learned_cv"] = summ(ol)
    # select-then-certify
    for name in ["strata", "blend"]:
        o, g_hat = calibrated(pc, pt, lambda c, n=name: fixed_decisions(c, n, propose(c)[0]))
        out[f"STC {name}"] = summ(o)
        out[f"STC {name}"]["gamma_hat"] = float(g_hat)
    # conjunction of two calibrated rules
    oa = []
    for c, a1, a2 in zip(pt, lpick, blend_pick):
        dep = a1 is not None and a1 == a2
        oa.append((dep, c["act"][a1]["gain"] if dep else 0.0))
    out["learned AND CAG-blend"] = summ(oa)
    out["oracle"] = dict(harm=0.0, deploy=float("nan"),
                         gain=100 * float(np.mean([max(0.0, max(v["gain"] for v in c["act"].values())) for c in pt])))
    return out


def seen_job(args):
    setting, n, i = args
    src, menu = hh.settings()[setting]
    worlds = hh.load()[src]
    rng = np.random.default_rng([n, i, 17])
    p = rng.permutation(len(worlds))
    lab, test = [worlds[j] for j in p[:n]], [worlds[j] for j in p[n:]]
    return (setting, n, i), run_split(lab[:n // 2], lab[n // 2:], test, menu)


def heldout_job(args):
    setting, gi, i = args
    src, menu = hh.settings()[setting]
    worlds = hh.load()[src]
    gname, is_test = hh.heldout_groups(setting)[gi]
    others = [w for w in worlds if not is_test(w)]
    tst = [w for w in worlds if is_test(w)]
    rng = np.random.default_rng([gi, i, 29])
    p = rng.permutation(len(others))
    R = [others[j] for j in p[:len(others) // 2]]
    C = [others[j] for j in p[len(others) // 2:]]
    return (setting, gname, i), run_split(R, C, tst, menu)


def job(j):
    kind, args = j
    key, r = (seen_job if kind == "seen" else heldout_job)(args)
    return (kind, key), r


def aggregate(runs, groups=None):
    ms = [k for k in runs[0] if not k.startswith("_")]
    out = {}
    for m in ms:
        g = np.array([r[m]["gain"] for r in runs])
        h = np.array([r[m]["harm"] for r in runs])
        res = dict(harm=float(h.mean()), gain=float(g.mean()),
                   deploy=float(np.nanmean([r[m]["deploy"] for r in runs])))
        for ref in ["CAG-blend K=16", "learned_cv"]:
            dg = g - np.array([r[ref]["gain"] for r in runs])
            dh = h - np.array([r[ref]["harm"] for r in runs])
            res[f"dgain_vs_{ref}"] = [float(dg.mean()), float(dg.std(ddof=1) / math.sqrt(len(dg)))]
            res[f"dharm_vs_{ref}"] = [float(dh.mean()), float(dh.std(ddof=1) / math.sqrt(len(dh)))]
        if groups is not None:
            per = {}
            for gname, r in zip(groups, runs):
                per.setdefault(gname, []).append(r[m]["harm"])
            res["groups_over_alpha"] = int(sum(np.mean(v) > ALPHA for v in per.values()))
            res["n_groups"] = len(per)
        out[m] = res
    return out


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    jobs = [("seen", (s, n, i)) for s in hh.settings() for n in [20, 64, 160] for i in range(reps)]
    jobs += [("heldout", (s, gi, i)) for s in hh.settings() for gi in range(len(hh.heldout_groups(s)))
             for i in range(4)]
    with Pool(int(os.environ.get("WORKERS", os.cpu_count()))) as pool:
        res = pool.map(job, jobs, chunksize=1)
    report = {"_reps": reps}
    for s in hh.settings():
        keys = [(f"{s}|seen|N={n}", [r for (k, key), r in res if k == "seen" and key[:2] == (s, n)], None)
                for n in [20, 64, 160]]
        items = [(key, r) for (k, key), r in res if k == "heldout" and key[0] == s]
        keys.append((f"{s}|heldout", [r for _, r in items], [key[1] for key, _ in items]))
        for name, runs, groups in keys:
            report[name] = aggregate(runs, groups)
            print(name, json.dumps({m: (round(100 * v["harm"], 1), round(v["gain"], 2))
                                    for m, v in report[name].items()}), flush=True)
    json.dump(report, open(ROOT / "results" / "select_certify.json", "w"), indent=1)


if __name__ == "__main__":
    main()

"""Menu-size-invariant strata, empirical-Bayes shrinkage, and weighted /
group-conditional (Mondrian) calibration of Gamma. alpha = 0.1.

Part A: reference law (score variants)
    strata   consensus      number of other updates agreeing with f_a, x 1{conf_a > 0.9}
             prop3_confa    fraction of other updates agreeing, in 3 bins, x 1{conf_a > 0.9}
             prop3_conf0    fraction in 3 bins x confidence of f0 in 4 bins
    shrink   none           (counts + 0.5) / (n + 1.5), as in blend.py
             EB kappa       (counts + kappa * q_k) / (n + kappa), q_k the law of stratum k
                            pooled over all updates of the menu
    Each variant is used alone (lambda = 0) and the consensus and the
    prop3_conf0 EB10 variants also inside CAG-blend (K = 16).

Part B: calibration of Gamma for three base rules
    marginal        split conformal over calibration domains (as before)
    mondrian batch  separate Gamma for batch size >= 64 and < 64
    mondrian skew   separate Gamma for domains whose f0 prediction marginal has
                    entropy below / above the median of the reference domains
    mondrian both   the four cells of the two splits above
    weighted        localized conformal: calibration domain i gets weight
                    exp(-|z_i - z|^2 / 2h^2), h in {1, 2}, with z the standardised label-free
                    domain features (log batch size, entropy of the f0
                    prediction marginal, mean f0 confidence, mean flip rate);
                    weighted (1 - alpha) quantile with the test point's own
                    weight placed at +infinity. This is a heuristic
                    localisation, not covariate-shift conformal with a known
                    likelihood ratio, so it has no exact guarantee.

Protocols
    seen       N labelled domains (half reference, half calibration), N in {20, 64, 160}
    heldout    as in head_to_head.py
    partial    calibration and reference come from part A of the domain space plus
               15% of part B; test domains are the rest of part B
    zero       part A only (the stress tests of stress.py)
Per-group harm is reported with groups given by the true prior regime and batch size.
Usage: python strata_calib.py [reps]
"""
import json
import math
import os
import sys
import zlib
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
import blend as bl  # noqa: E402
import context_model as i2  # noqa: E402
import meta_eval as me  # noqa: E402
import head_to_head as hh  # noqa: E402
import stress as st  # noqa: E402
from cag import consensus_strata, patterns  # noqa: E402

ALPHA = 0.1
GRID = bl.GRID
VARIANTS = {  # name: (strata kind, kappa or None, uses blend)
    "consensus": ("consensus", None, False),
    "consensus EB10": ("consensus", 10.0, False),
    "prop3_confa": ("prop3_confa", None, False),
    "prop3_confa EB10": ("prop3_confa", 10.0, False),
    "prop3_conf0": ("prop3_conf0", None, False),
    "prop3_conf0 EB10": ("prop3_conf0", 10.0, False),
    "prop3_conf0 EB50": ("prop3_conf0", 50.0, False),
    "blend consensus": ("consensus", None, True),
    "blend prop3_conf0 EB10": ("prop3_conf0", 10.0, True),
}
BASES = ["consensus", "blend consensus", "blend prop3_conf0 EB10"]
CALIBS = ["marginal", "mondrian batch", "mondrian skew", "mondrian both", "weighted h=1", "weighted h=2"]


def strata(w, menu, a, kind):
    if kind == "consensus":
        return consensus_strata({b: w["pa"][b] for b in menu}, {b: w["ca"][b] for b in menu}, a)
    pa = w["pa"][a]
    others = [b for b in menu if b != a]
    frac = sum((w["pa"][b] == pa).astype(float) for b in others) / len(others)
    pb = np.digitize(frac, [1 / 3 - 1e-9, 2 / 3 - 1e-9])
    if kind == "prop3_confa":
        return pb * 2 + (w["ca"][a] > 0.9).astype(int)
    return pb * 4 + np.digitize(w["c0"], [0.5, 0.7, 0.9])


def tables(R, menu, kind, kappa):
    counts = {a: defaultdict(lambda: np.zeros(3)) for a in menu}
    for v in R:
        for a in menu:
            d = v["p0"] != v["pa"][a]
            h = patterns(v["y"], v["p0"], v["pa"][a])[d]
            s = strata(v, menu, a, kind)[d]
            for k in np.unique(s):
                hk = h[s == k]
                counts[a][int(k)] += [(hk == -1).sum(), (hk == 0).sum(), (hk == 1).sum()]
    keys = set().union(*[set(c) for c in counts.values()])
    q = {k: sum(counts[a][k] for a in menu if k in counts[a]) + 0.5 for k in keys}
    q = {k: v / v.sum() for k, v in q.items()}
    tab = {}
    for a in menu:
        pooled = sum(counts[a].values(), np.zeros(3)) + 0.5
        t = {"_default": pooled / pooled.sum()}
        for k, c in counts[a].items():
            t[k] = (c + 0.5) / (c.sum() + 1.5) if kappa is None else (c + kappa * q[k]) / (c.sum() + kappa)
        tab[a] = t
    return tab


def marg_entropy(p, k=10):
    f = np.bincount(p, minlength=k) / len(p)
    f = f[f > 0]
    return float(-(f * np.log(f)).sum())


def domain_feats(w, menu):
    return np.array([math.log2(w["b"]), marg_entropy(w["p0"]), float(w["c0"].mean()),
                     float(np.mean([(w["p0"] != w["pa"][a]).mean() for a in menu]))])


def true_group(w):
    skew = (w["regime"] == "skewed") if "regime" in w else (w["conc"] is not None)
    return f"{'skewed' if skew else 'uniform'}|b{'>=64' if w['b'] >= 64 else '<64'}"


def prep(w, menu, model, tabs, nr):
    m = w["y"].size
    out = {"m": m, "act": {}, "z": domain_feats(w, menu), "b": w["b"], "H0": marg_entropy(w["p0"]),
           "group": true_group(w)}
    lam = nr / (nr + 16)
    for a in menu:
        d = w["p0"] != w["pa"][a]
        h = patterns(w["y"], w["p0"], w["pa"][a])[d]
        D = {}
        if len(h):
            X, dd = i2.point_features(w, menu, a)
            Pm = model.predict_proba(X)
            Pm = Pm[:, [list(model.classes_).index(k) for k in (-1, 0, 1)]]
        sc = {}
        for name, (kind, kappa, use_blend) in VARIANTS.items():
            if not len(h):
                D[name] = np.zeros((0, len(GRID)))
                continue
            if kind not in sc:
                sc[kind] = strata(w, menu, a, kind)[d]
            t = tabs[(kind, kappa)][a]
            Ps = np.array([t.get(int(k), t["_default"]) for k in sc[kind]])
            P = lam * Pm + (1 - lam) * Ps if use_blend else Ps
            D[name] = np.stack([i2.dlo_vec(P, g) for g in GRID], 1)
        out["act"][a] = dict(D=D, gain=float(h.sum() / m))
    return out


def wquantile(scores, weights, w_test):
    o = np.argsort(scores)
    s, wt = np.asarray(scores)[o], np.asarray(weights)[o]
    cum = np.cumsum(wt) / (wt.sum() + w_test)
    idx = np.nonzero(cum >= 1 - ALPHA)[0]
    return float(s[idx[0]]) if idx.size else math.inf


def calibrate(pc, pt, name, thr, zs):
    sc = np.array([bl.sup_score(bl.decisions(c, name)) for c in pc])
    res = {}
    res["marginal"] = [me.conformal_tau(sc, ALPHA)] * len(pt)
    keyf = {"mondrian batch": lambda c: c["b"] >= 64,
            "mondrian skew": lambda c: c["H0"] < thr,
            "mondrian both": lambda c: (c["b"] >= 64, c["H0"] < thr)}
    for cal, f in keyf.items():
        kc = [f(c) for c in pc]
        taus = {}
        for c in pt:
            k = f(c)
            if k not in taus:
                taus[k] = me.conformal_tau(sc[[x == k for x in kc]], ALPHA) if any(x == k for x in kc) else math.inf
        res[cal] = [taus[f(c)] for c in pt]
    mu, sd = zs
    Zc = (np.array([c["z"] for c in pc]) - mu) / sd
    for h in [1, 2]:
        res[f"weighted h={h}"] = []
        for c in pt:
            wts = np.exp(-0.5 * ((Zc - (c["z"] - mu) / sd) ** 2).sum(1) / h ** 2)
            res[f"weighted h={h}"].append(wquantile(sc, wts, 1.0))
    return res


def run_split(R, C, T, menu):
    model = i2.fit_pattern_model(R, menu)
    tabs = {(k, kp): tables(R, menu, k, kp) for k, kp, _ in VARIANTS.values()}
    nr = len(R)
    pc = [prep(w, menu, model, tabs, nr) for w in C]
    pt = [prep(w, menu, model, tabs, nr) for w in T]
    thr = float(np.median([marg_entropy(w["p0"]) for w in R]))
    Zr = np.array([domain_feats(w, menu) for w in R])
    zs = (Zr.mean(0), Zr.std(0) + 1e-9)
    out = {"_groups": [c["group"] for c in pt]}
    for name in VARIANTS:
        g_hat = me.conformal_tau(np.array([bl.sup_score(bl.decisions(c, name)) for c in pc]), ALPHA)
        out[f"A|{name}"] = [bl.apply_rule(bl.decisions(c, name), g_hat) for c in pt]
    for base in BASES:
        taus = calibrate(pc, pt, base, thr, zs)
        for cal, tl in taus.items():
            out[f"B|{base}|{cal}"] = [bl.apply_rule(bl.decisions(c, base), t) for c, t in zip(pt, tl)]
    best = [max(v["gain"] for v in c["act"].values()) for c in pt]
    out["oracle"] = [(g > 0, max(0.0, g)) for g in best]
    return out


def split_source(W, is_src, is_tgt, frac, rng):
    S = [w for w in W if is_src(w)]
    B = [w for w in W if is_tgt(w)]
    p = rng.permutation(len(B))
    k = int(round(frac * len(B)))
    S = S + [B[j] for j in p[:k]]
    T = [B[j] for j in p[k:]]
    q = rng.permutation(len(S))
    return [S[j] for j in q[:len(S) // 2]], [S[j] for j in q[len(S) // 2:]], T


SHIFTS = {
    "cifar|prior uniform->skewed": st.SCENARIOS["cifar|prior uniform->skewed"],
    "cifar|batch 16->128": st.SCENARIOS["cifar|batch 16->128"],
    "digits_tta|photometric->geometric": st.SCENARIOS["digits_tta|photometric->geometric"],
    "digits_tta|batch >=64 -> <=16": st.SCENARIOS["digits_tta|batch >=64 -> <=16"],
    "digits_replace|photometric->geometric": st.SCENARIOS["digits_replace|photometric->geometric"],
    "digits_replace|one family->two": st.SCENARIOS["digits_replace|one family->two"],
}


def job(j):
    kind, args = j
    if kind == "seen":
        setting, n, i = args
        src, menu = hh.settings()[setting]
        W = hh.load()[src]
        p = np.random.default_rng([n, i, 17]).permutation(len(W))
        lab, T = [W[k] for k in p[:n]], [W[k] for k in p[n:]]
        return j, run_split(lab[:n // 2], lab[n // 2:], T, menu)
    if kind == "heldout":
        setting, gi, i = args
        src, menu = hh.settings()[setting]
        W = hh.load()[src]
        gname, is_test = hh.heldout_groups(setting)[gi]
        others = [w for w in W if not is_test(w)]
        T = [w for w in W if is_test(w)]
        p = np.random.default_rng([gi, i, 29]).permutation(len(others))
        R = [others[k] for k in p[:len(others) // 2]]
        C = [others[k] for k in p[len(others) // 2:]]
        r = run_split(R, C, T, menu)
        r["_hgroup"] = gname
        return j, r
    name, frac, i = args
    src, is_src, is_tgt = SHIFTS[name]
    W = hh.load()[src]
    menu = st.menu_of(name)
    rng = np.random.default_rng([zlib.crc32(name.encode()), int(frac * 100), i])
    R, C, T = split_source(W, is_src, is_tgt, frac, rng)
    return j, run_split(R, C, T, menu)


def summarise(runs, key):
    o = [x for r in runs for x in r[key]]
    g = [r["_groups"][k] for r in runs for k in range(len(r[key]))]
    per_run = np.array([[np.mean([d and v <= 0 for d, v in r[key]]), 100 * np.mean([v for _, v in r[key]])]
                        for r in runs])
    res = dict(harm=float(per_run[:, 0].mean()), gain=float(per_run[:, 1].mean()),
               se_gain=float(per_run[:, 1].std(ddof=1) / math.sqrt(len(runs))) if len(runs) > 1 else 0.0,
               deploy=float(np.mean([d for d, _ in o])))
    grp = defaultdict(list)
    for (d, v), gg in zip(o, g):
        grp[gg].append(d and v <= 0)
    res["group_harm"] = {k: float(np.mean(v)) for k, v in sorted(grp.items())}
    res["worst_group_harm"] = max(res["group_harm"].values())
    if "_hgroup" in runs[0]:
        hg = defaultdict(list)
        for r in runs:
            hg[r["_hgroup"]].append(np.mean([d and v <= 0 for d, v in r[key]]))
        res["heldout_groups_over_alpha"] = int(sum(np.mean(v) > ALPHA for v in hg.values()))
        res["heldout_n_groups"] = len(hg)
    return res


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    jobs = [("seen", (s, n, i)) for s in hh.settings() for n in [20, 64, 160] for i in range(reps)]
    jobs += [("heldout", (s, gi, i)) for s in hh.settings() for gi in range(len(hh.heldout_groups(s)))
             for i in range(2)]
    jobs += [("shift", (name, frac, i)) for name in SHIFTS for frac in [0.0, 0.15] for i in range(5)]
    with Pool(int(os.environ.get("WORKERS", os.cpu_count()))) as pool:
        res = pool.map(job, jobs, chunksize=1)
    buckets = defaultdict(list)
    for (kind, args), r in res:
        if kind == "seen":
            buckets[f"{args[0]}|seen|N={args[1]}"].append(r)
        elif kind == "heldout":
            buckets[f"{args[0]}|heldout"].append(r)
        else:
            buckets[f"shift|{args[0]}|support={args[1]}"].append(r)
    report = {"_reps": reps}
    for bk, runs in buckets.items():
        keys = [k for k in runs[0] if not k.startswith("_")]
        report[bk] = {k: summarise(runs, k) for k in keys}
        print(bk, json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2), round(100 * v["worst_group_harm"], 1))
                              for k, v in report[bk].items()}), flush=True)
    json.dump(report, open(ROOT / "results" / "strata_calib.json", "w"), indent=1)


if __name__ == "__main__":
    main()

"""Digits-C: compare flip-set strata by how well the reference transfers,
and report the Gamma each world would need.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cag import transductive_lcb, merge_counts, patterns  # noqa: E402

ALPHA, GAMMAS = 0.1, [1.0, 1.25, 1.5, 2.0]
worlds = pickle.load(open(ROOT / "results" / "digits_c_worlds.pkl", "rb"))
ACTIONS = list(worlds[0]["pa"])


def strata(w, a, kind):
    c0, ca, pa = w["c0"], w["ca"][a], w["pa"][a]
    if kind == "conf0":
        return np.digitize(c0, [0.5, 0.7, 0.9])
    if kind == "confa":
        return np.digitize(ca, [0.5, 0.7, 0.9])
    # consensus: how many OTHER actions predict the same label as f_a
    agree = sum((w["pa"][b] == pa).astype(int) for b in ACTIONS if b != a)
    if kind == "consensus":
        return agree
    if kind == "consensus_confa":
        return agree * 2 + (ca > 0.9)
    raise ValueError(kind)


def counts(w, a, kind):
    d = w["p0"] != w["pa"][a]
    h = patterns(w["y"], w["p0"], w["pa"][a])[d]
    s = strata(w, a, kind)[d]
    return {int(k): (int((h[s == k] == -1).sum()), int((h[s == k] == 0).sum()),
                     int((h[s == k] == 1).sum())) for k in np.unique(s)}


def true_gamma(tc, rc):
    """Smallest Gamma making the target flip-set pattern law (per stratum,
    empirical) Gamma-odds-close to the reference law. Strata with <10
    target flips are skipped (too noisy)."""
    worst = 1.0
    for k, t in tc.items():
        if sum(t) < 10 or k not in rc:
            continue
        r = np.array(rc[k], float) + 0.5
        q = np.array(t, float) + 0.5
        lr = (q / q.sum()) / (r / r.sum())
        worst = max(worst, np.sqrt(lr.max() / lr.min()))
    return worst


def run(kind):
    res = {g: dict(harm=0, dep=0, gain=[]) for g in GAMMAS}
    tg = []
    for w in worlds:
        cal = [v for v in worlds if v["corr"] != w["corr"]]
        m = w["y"].size
        lcb = {g: {} for g in GAMMAS}
        gains = {a: patterns(w["y"], w["p0"], w["pa"][a]).mean() for a in ACTIONS}
        for a in ACTIONS:
            ref = merge_counts(*[counts(v, a, kind) for v in cal])
            d = w["p0"] != w["pa"][a]
            s = strata(w, a, kind)[d]
            tg.append(true_gamma(counts(w, a, kind), ref))
            for g in GAMMAS:
                lcb[g][a] = transductive_lcb(s, m, ref, g, ALPHA / len(ACTIONS)).lcb
        for g in GAMMAS:
            a = max(lcb[g], key=lcb[g].get)
            if lcb[g][a] > 0:
                res[g]["dep"] += 1
                res[g]["harm"] += gains[a] < 0
                res[g]["gain"].append(gains[a])
            else:
                res[g]["gain"].append(0.0)
    n = len(worlds)
    out = {str(g): dict(harmful_rate=r["harm"] / n, deploy_rate=r["dep"] / n,
                        mean_gain_pp=100 * float(np.mean(r["gain"]))) for g, r in res.items()}
    out["true_gamma_q50_q90"] = [float(np.quantile(tg, 0.5)), float(np.quantile(tg, 0.9))]
    return out


if __name__ == "__main__":
    allres = {k: run(k) for k in ["conf0", "confa", "consensus", "consensus_confa"]}
    json.dump(allres, open(ROOT / "results" / "digits_strata.json", "w"), indent=1)
    for k, v in allres.items():
        print(k, json.dumps(v))

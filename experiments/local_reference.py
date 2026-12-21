"""Domain-adaptive reference laws for CAG. alpha = 0.1.

The stratified reference law is normally pooled over all reference domains, so
every test domain is compared with the same law. Two adaptive versions:

    local kNN     the law of each stratum is estimated from the k reference
                  domains nearest to the test domain in standardised label-free
                  features (log batch size, entropy of the f0 and mean f_a
                  prediction marginals, mean f0 confidence, mean flip rate), shrunk
                  towards the pooled law with weight kappa = 20
    label shift   the test class prior pi_t is estimated by black-box shift
                  estimation (Lipton et al., 2018) from the f0 confusion matrix
                  of the reference domains; reference flip points are reweighted
                  by pi_t(y) / pi_ref(y), clipped to [0, 10]
    both          label-shift weights inside the local kNN law

Each reference law is used alone (lambda = 0) and inside CAG-blend (K = 16).
Gamma is calibrated by the grid-sup conformal rule over calibration domains,
each of which gets its own adaptive law from the same reference domains, so
calibration and test domains remain exchangeable whenever they were before.
Usage: python local_reference.py [reps]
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
from scipy.optimize import nnls

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
import blend as bl  # noqa: E402
import context_model as i2  # noqa: E402
import meta_eval as me  # noqa: E402
import head_to_head as hh  # noqa: E402
import strata_calib as sc  # noqa: E402
from cag.pattern_model import pattern_probs  # noqa: E402
from cag import consensus_strata, patterns  # noqa: E402

ALPHA = 0.1
GRID = bl.GRID
KAPPA = 20.0
KNN = [10, 25]
LAWS = ["pooled", "knn10", "knn25", "labelshift", "knn25+labelshift"]


def feats(w, menu):
    return np.array([math.log2(w["b"]), sc.marg_entropy(w["p0"]),
                     float(np.mean([sc.marg_entropy(w["pa"][a]) for a in menu])), float(w["c0"].mean()),
                     float(np.mean([(w["p0"] != w["pa"][a]).mean() for a in menu]))])


class Reference:
    def __init__(self, R, menu):
        self.menu = menu
        self.ns = 2 * len(menu)
        self.nc = max(10, max(int(max(v["y"].max(), v["p0"].max())) for v in R) + 1)
        NC = self.nc
        self.C = {a: np.zeros((len(R), self.ns, NC, 3)) for a in menu}
        for i, v in enumerate(R):
            for a in menu:
                d = v["p0"] != v["pa"][a]
                h = patterns(v["y"], v["p0"], v["pa"][a])[d] + 1
                s = consensus_strata({b: v["pa"][b] for b in menu}, {b: v["ca"][b] for b in menu}, a)[d]
                np.add.at(self.C[a][i], (s, v["y"][d], h), 1)
        Z = np.array([feats(v, menu) for v in R])
        self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-9
        self.Z = (Z - self.mu) / self.sd
        y = np.concatenate([v["y"] for v in R])
        p0 = np.concatenate([v["p0"] for v in R])
        self.pi_ref = np.bincount(y, minlength=NC) / len(y)
        M = np.zeros((NC, NC))
        np.add.at(M, (p0, y), 1)
        self.M = M / np.maximum(M.sum(0, keepdims=True), 1)
        self.pooled = {a: self.C[a].sum((0, 2)) for a in menu}

    def class_weights(self, w):
        q = np.bincount(w["p0"], minlength=self.nc)[:self.nc] / len(w["p0"])
        pi, _ = nnls(self.M, q)
        pi = pi / pi.sum() if pi.sum() > 0 else self.pi_ref
        return np.clip(pi / np.maximum(self.pi_ref, 1e-6), 0, 10)

    def laws(self, w):
        """Per update: array (strata, 3) of probabilities for every law."""
        z = (feats(w, self.menu) - self.mu) / self.sd
        order = np.argsort(((self.Z - z) ** 2).sum(1))
        cw = self.class_weights(w)
        out = {}
        for a in self.menu:
            Ca = self.C[a]
            pooled = Ca.sum((0, 2))
            pooled_p = (pooled + 0.5) / (pooled.sum(1, keepdims=True) + 1.5)
            res = {"pooled": pooled_p}
            for k in KNN:
                loc = Ca[order[:k]].sum((0, 2))
                res[f"knn{k}"] = (loc + KAPPA * pooled_p) / (loc.sum(1, keepdims=True) + KAPPA)
            ls = (Ca.sum(0) * cw[None, :, None]).sum(1)
            res["labelshift"] = (ls + 0.5) / (ls.sum(1, keepdims=True) + 1.5)
            loc = (Ca[order[:25]].sum(0) * cw[None, :, None]).sum(1)
            res["knn25+labelshift"] = (loc + KAPPA * res["labelshift"]) / (loc.sum(1, keepdims=True) + KAPPA)
            out[a] = res
        return out


def prep(w, menu, model, ref, nr):
    m = w["y"].size
    lam = nr / (nr + 16)
    laws = ref.laws(w)
    out = {"m": m, "act": {}, "group": sc.true_group(w)}
    for a in menu:
        d = w["p0"] != w["pa"][a]
        h = patterns(w["y"], w["p0"], w["pa"][a])[d]
        D = {}
        if len(h):
            X, _ = i2.point_features(w, menu, a)
            Pm = pattern_probs(model, X)
            s = consensus_strata({b: w["pa"][b] for b in menu}, {b: w["ca"][b] for b in menu}, a)[d]
        for law in LAWS:
            for use_blend in [False, True]:
                name = f"{'blend ' if use_blend else ''}{law}"
                if not len(h):
                    D[name] = np.zeros((0, len(GRID)))
                    continue
                Ps = laws[a][law][s]
                P = lam * Pm + (1 - lam) * Ps if use_blend else Ps
                D[name] = np.stack([i2.dlo_vec(P, g) for g in GRID], 1)
        out["act"][a] = dict(D=D, gain=float(h.sum() / m))
    return out


def run_split(R, C, T, menu):
    model = i2.fit_pattern_model(R, menu)
    ref = Reference(R, menu)
    pc = [prep(w, menu, model, ref, len(R)) for w in C]
    pt = [prep(w, menu, model, ref, len(R)) for w in T]
    out = {"_groups": [c["group"] for c in pt]}
    for name in pc[0]["act"][menu[0]]["D"]:
        g_hat = me.conformal_tau(np.array([bl.sup_score(bl.decisions(c, name)) for c in pc]), ALPHA)
        out[name] = [bl.apply_rule(bl.decisions(c, name), g_hat) for c in pt]
    best = [max(v["gain"] for v in c["act"].values()) for c in pt]
    out["oracle"] = [(g > 0, max(0.0, g)) for g in best]
    return out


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
        r = run_split([others[k] for k in p[:len(others) // 2]], [others[k] for k in p[len(others) // 2:]], T, menu)
        r["_hgroup"] = gname
        return j, r
    name, frac, i = args
    src, is_src, is_tgt = sc.SHIFTS[name]
    W = hh.load()[src]
    rng = np.random.default_rng([zlib.crc32(name.encode()), int(frac * 100), i])
    R, C, T = sc.split_source(W, is_src, is_tgt, frac, rng)
    return j, run_split(R, C, T, sc.st.menu_of(name))


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    jobs = [("seen", (s, n, i)) for s in hh.settings() for n in [64, 160] for i in range(reps)]
    jobs += [("heldout", (s, gi, i)) for s in hh.settings() for gi in range(len(hh.heldout_groups(s)))
             for i in range(2)]
    jobs += [("shift", (name, frac, i)) for name in sc.SHIFTS for frac in [0.0, 0.15] for i in range(5)]
    with Pool(int(os.environ.get("WORKERS", os.cpu_count()))) as pool:
        res = pool.map(job, jobs, chunksize=1)
    buckets = defaultdict(list)
    for (kind, args), r in res:
        key = {"seen": lambda: f"{args[0]}|seen|N={args[1]}", "heldout": lambda: f"{args[0]}|heldout",
               "shift": lambda: f"shift|{args[0]}|support={args[1]}"}[kind]()
        buckets[key].append(r)
    report = {"_reps": reps}
    for bk, runs in buckets.items():
        keys = [k for k in runs[0] if not k.startswith("_")]
        report[bk] = {k: sc.summarise(runs, k) for k in keys}
        print(bk, json.dumps({k: (round(100 * v["harm"], 1), round(v["gain"], 2)) for k, v in report[bk].items()}),
              flush=True)
    json.dump(report, open(ROOT / "results" / "local_reference.json", "w"), indent=1)


if __name__ == "__main__":
    main()

"""Point model with label-transition rates ("v3 pair") for the cached splits of prep_cache.py.

The v2 deep point model sees agreement and frequency features but not the
labels themselves. Here, for every update a and every transition
(f0 label -> f_a label), the reference domains give the counts of harmful,
neutral and beneficial flips; their smoothed rates (shrunk towards the rates
of the update, strength M) and the log count are added to the v2 features.
Rows of the reference domains are encoded out of fold (FOLDS folds of
domains), so a flip never sees its own label. Scores are blended with the
consensus strata law as in rich_point.prep and turned into Delta^- bounds.
Output per split: $PREP_CACHE/<key>.v3 with the bound arrays of the whole
updates for C, T and the out-of-fold reference domains (same order as
prep_cache.py).
PAIR_M=<m> sets the shrinkage strength (default 10); for m != 10 the output
is <key>.v3m<m> and holds C and T only (used by rules_sens.py).
Usage: python pair_point.py            (all cached splits of the active settings)
"""
import os
import pickle
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blend as bl  # noqa: E402
import context_model as i2  # noqa: E402
import gridsup as im  # noqa: E402
import meta_eval as me  # noqa: E402
import prep_cache as pc  # noqa: E402
import rich_point as rp  # noqa: E402
from cag.pattern_model import pattern_probs  # noqa: E402
from cag import patterns  # noqa: E402

M = float(os.environ.get("PAIR_M", 10))
SUFFIX = ".v3" if M == 10 else f".v3m{M:g}"
FOLDS = 5
KEY = "CAG-blend v3 pair"


def pair_of(p0, pa):
    return p0.astype(np.int64) * 1_000_003 + pa.astype(np.int64)


def encode(R, menu):
    """Counts (harmful, neutral, beneficial) per update and transition, and per update."""
    enc = {}
    for a in menu:
        per, tot = defaultdict(lambda: np.zeros(3)), np.zeros(3)
        for w in R:
            d = w["p0"] != w["pa"][a]
            h = patterns(w["y"], w["p0"], w["pa"][a])[d]
            for k, v in zip(pair_of(w["p0"][d], w["pa"][a][d]), h):
                per[int(k)][int(v) + 1] += 1
            tot += np.bincount(h + 1, minlength=3)
        enc[a] = (dict(per), tot)
    return enc


def pair_cols(w, a, enc, d):
    per, tot = enc[a]
    prior = (tot + 1.0) / (tot.sum() + 3.0)
    keys = pair_of(w["p0"][d], w["pa"][a][d])
    cnt = np.array([per.get(int(k), np.zeros(3)) for k in keys]).reshape(-1, 3)
    n = cnt.sum(1, keepdims=True)
    rate = (cnt + M * prior) / (n + M)
    return np.column_stack([rate[:, 2], rate[:, 0], np.log1p(n[:, 0])])


def feats_v3(w, menu, a, enc):
    X, d = rp.feats_v2(w, menu, a)
    return np.hstack([X, pair_cols(w, a, enc, d)]), d


def fit(R, menu, seed):
    """Point model on R with out-of-fold transition encodings; returns the full encoding and the model."""
    fold = np.random.default_rng(list(seed) + [71]).permutation(len(R)) % FOLDS
    Xs, ys = [], []
    for f in range(FOLDS):
        enc = encode([w for w, k in zip(R, fold) if k != f], menu)
        for w, k in zip(R, fold):
            if k != f:
                continue
            for a in menu:
                X, d = feats_v3(w, menu, a, enc)
                Xs.append(X)
                ys.append(patterns(w["y"], w["p0"], w["pa"][a])[d])
    clf = HistGradientBoostingClassifier(max_iter=500, learning_rate=0.05, max_leaf_nodes=15,
                                         l2_regularization=1.0, random_state=0)
    return encode(R, menu), clf.fit(np.vstack(Xs), np.concatenate(ys))


def scored(R, D, menu, seed):
    refs = {a: me.ref_counts(R, menu, a, "consensus") for a in menu}
    pooled = im.pooled_of(refs)
    enc, clf = fit(R, menu, seed)
    lam = len(R) / (len(R) + 16)
    out = []
    for w in D:
        row = {}
        for a in menu:
            d = w["p0"] != w["pa"][a]
            if not d.any():
                row[a] = np.zeros((0, len(bl.GRID)), np.float32)
                continue
            s = me.strata_for(w, menu, a, "consensus")[d]
            Ps = np.array([bl.strata_probs(refs[a].get(int(k), pooled[a])) for k in s])
            X, _ = feats_v3(w, menu, a, enc)
            P = lam * pattern_probs(clf, X) + (1 - lam) * Ps
            row[a] = np.stack([i2.dlo_vec(P, g) for g in bl.GRID], 1).astype(np.float32)
        out.append(row)
    return out


def build(key):
    path = pc.CACHE / f"{key}{SUFFIX}"
    if path.exists():
        return
    kind, setting, x, i = key.split("__")
    R, C, T, menu, seed = pc.split_of(kind, (setting, int(x), int(i)))
    oof = []
    if M == 10:
        fold = np.random.default_rng(list(seed) + [53]).permutation(len(R)) % pc.FOLDS
        for f in range(pc.FOLDS):
            oof += scored([w for w, k in zip(R, fold) if k != f], [w for w, k in zip(R, fold) if k == f], menu,
                          list(seed) + [f])
    out = {"pc": scored(R, C, menu, seed), "pt": scored(R, T, menu, seed), "oof": oof}
    tmp = path.with_suffix(".tmp" + SUFFIX[1:])
    pickle.dump(out, open(tmp, "wb"))
    tmp.replace(path)


def load(key, suffix=".v3"):
    return pickle.load(open(pc.CACHE / f"{key}{suffix}", "rb"))


def main():
    known = set(pc.hh.settings())
    only = os.environ.get("KEYS", "")
    keys = [k for k in pc.keys() if k.split("__")[1] in known and (not only or any(s in k for s in only.split(",")))]
    with Pool(int(os.environ.get("WORKERS", 4))) as pool:
        pool.map(build, keys, chunksize=1)


if __name__ == "__main__":
    main()

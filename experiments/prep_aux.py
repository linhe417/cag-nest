"""Per-flip-point labels for the cached splits of prep_cache.py, so that any point-wise mask can be evaluated.

For every cached split and every scored domain (C, T and the out-of-fold
reference domains, in the order of prep_cache.py), stores for each update a
the flip-set gain h in {-1, 0, +1} of its flip points (rows of the cached D
arrays) and the number of other menu updates that predict the same new label
at that point. No model is refitted: the splits are rebuilt from the same
seeds. Output: $PREP_CACHE/<key>.aux (pickle).
KEYS=<substrings> restricts the run to cache keys containing one of them (comma-separated).
Usage: python prep_aux.py
"""
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prep_cache as pc  # noqa: E402
from point_postgate import patterns  # noqa: E402


def point_info(w, menu):
    out = {}
    P = {a: w["pa"][a] for a in menu}
    for a in menu:
        d = w["p0"] != P[a]
        h = patterns(w["y"], w["p0"], P[a])[d].astype(np.int8)
        agree = sum((P[b][d] == P[a][d]).astype(np.int8) for b in menu if b != a)
        out[a] = {"h": h, "agree": np.asarray(agree, np.int8)}
    return out


def parse(key):
    kind, setting, x, i = key.split("__")
    return kind, (setting, int(x), int(i))


def build(key):
    path = pc.CACHE / f"{key}.aux"
    if path.exists():
        return
    kind, args = parse(key)
    R, C, T, menu, seed = pc.split_of(kind, args)
    fold = np.random.default_rng(list(seed) + [53]).permutation(len(R)) % pc.FOLDS
    oof = []
    for f in range(pc.FOLDS):
        oof += [point_info(w, menu) for w, k in zip(R, fold) if k == f]
    out = {"pc": [point_info(w, menu) for w in C], "pt": [point_info(w, menu) for w in T], "oof": oof}
    tmp = path.with_suffix(".auxtmp")
    pickle.dump(out, open(tmp, "wb"))
    tmp.replace(path)


def load(key):
    return pickle.load(open(pc.CACHE / f"{key}.aux", "rb"))


def main():
    known = set(pc.hh.settings())
    only = os.environ.get("KEYS", "")
    keys = [k for k in pc.keys() if k.split("__")[1] in known and (not only or any(s in k for s in only.split(",")))]
    with Pool(int(os.environ.get("WORKERS", 4))) as pool:
        pool.map(build, keys, chunksize=1)


if __name__ == "__main__":
    main()

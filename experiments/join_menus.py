"""Merge two world caches built on the same images with different update menus.

Worlds are matched by (corruption families, severity, label regime, batch
size, mix); the labels and source predictions must agree. The output holds
the updates of both files.
Usage: python join_menus.py a.pkl b.pkl out.pkl   (paths relative to results/)
"""
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def key(w):
    return (tuple(w["fams"]), w["sev"], w["regime"], w["b"], w.get("mix"))


def main(a, b, out):
    A = pickle.load(open(ROOT / "results" / a, "rb"))
    B = {key(w): w for w in pickle.load(open(ROOT / "results" / b, "rb"))}
    merged = []
    for w in A:
        v = B.get(key(w))
        if v is None:
            continue
        assert np.array_equal(w["y"], v["y"]) and np.array_equal(w["p0"], v["p0"]), key(w)
        m = dict(w, pa={**w["pa"], **v["pa"]}, ca={**w["ca"], **v["ca"]})
        merged.append(m)
    pickle.dump(merged, open(ROOT / "results" / out, "wb"))
    print(f"{len(merged)} of {len(A)} worlds, menu {sorted(merged[0]['pa'])} -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:4])

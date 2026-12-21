"""Learned selector with CAG certificate features, calibrated per domain
(alpha = 0.1): Digits iid (both menus), CIFAR seen and held-out.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import meta_eval as me  # noqa: E402
import cifar10c as cf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(7)
KEEP = ["CAG conformal", "CAG+learned conformal", "learned selector conformal",
        "learned selector plug-in", "always best-on-cal", "oracle"]
out = {}


def iid(caches, n_cal, splits=100):
    runs = []
    for _ in range(splits):
        p = rng.permutation(len(caches))
        runs.append(me.evaluate([caches[i] for i in p[:n_cal]], [caches[i] for i in p[n_cal:]], 0.1))
    return me.average(runs)


W = pickle.load(open(ROOT / "results" / "meta_worlds.pkl", "rb"))
for name, menu in me.MENUS.items():
    refs = {a: me.ref_counts(W[:100], menu, a, "consensus") for a in menu}
    caches = [me.world_cache(w, menu, refs, "consensus") for w in W[100:]]
    out[f"digits_iid_{name}"] = {k: v for k, v in iid(caches, 200).items() if k in KEEP}
    print(name, json.dumps(out[f"digits_iid_{name}"]), flush=True)

C = pickle.load(open(ROOT / "results" / "cifar10c_worlds.pkl", "rb"))
p = np.random.default_rng(0).permutation(len(C))
R, pool = [C[i] for i in p[:100]], [C[i] for i in p[100:]]
refs = {a: me.ref_counts(R, cf.MENU, a, "consensus") for a in cf.MENU}
caches = [me.world_cache(w, cf.MENU, refs, "consensus") for w in pool]
out["cifar_seen"] = {k: v for k, v in iid(caches, 130).items() if k in KEEP}
print("cifar seen", json.dumps(out["cifar_seen"]), flush=True)

per = []
for c in cf.CORR:
    others = [w for w in C if w["fams"][0] != c]
    perm = rng.permutation(len(others))
    Rc = [others[i] for i in perm[:len(others) // 2]]
    Cc = [others[i] for i in perm[len(others) // 2:]]
    refs = {a: me.ref_counts(Rc, cf.MENU, a, "consensus") for a in cf.MENU}
    per.append(me.evaluate([me.world_cache(w, cf.MENU, refs, "consensus") for w in Cc],
                           [me.world_cache(w, cf.MENU, refs, "consensus") for w in C if w["fams"][0] == c], 0.1))
out["cifar_heldout"] = {k: v for k, v in me.average(per).items() if k in KEEP}
print("cifar heldout", json.dumps(out["cifar_heldout"]), flush=True)
json.dump(out, open(ROOT / "results" / "hybrid.json", "w"), indent=1, default=float)

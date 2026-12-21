"""Cache the scored domains of every split, so that decision rules can be compared quickly.

For every split of the standard protocol (seen N in {64, 160} x reps, and
2 splits per held-out group), fits the v1 and v2 deep point models and the
consensus reference law on R, scores C and T (CAG-blend bounds, gated and
combined candidates of point_gate_rich.py, gated gains of point_postgate.py),
and also scores R out of fold (FOLDS folds) for rules that choose a variant on
the reference domains. Each split is stored in $PREP_CACHE/<key>.pkl (default: ../../cache/prep_cache)
with only arrays and gains (no labels of T beyond the realised gains).
Environment: NS (labelled-domain counts, default 64,160), HELDOUT=0 skips the
held-out groups, SHIFT=1 adds the distribution-shift scenarios of stress.py
(SHIFT_REPS splits each; R and C from the source condition, T from the target),
SPLITS (comma-separated subset of seen,heldout,shift; default all three),
HELDOUT_REPS (splits per held-out group, default 2), HELDOUT_GROUPS (comma-separated
held-out group names to build; default all groups), SEEN_GROUP (a world field, e.g.
stream: seen splits then draw whole groups of worlds with that field equal, so that
dependent worlds never fall on both sides of a split; R and C get alternate groups
and the labelled set takes groups until it holds at least N worlds).
Usage: python prep_cache.py [reps]; then load with load(key) or iterate keys().
"""
import os
import pickle
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("PREP_CACHE", ROOT.parents[1] / "cache" / "prep_cache"))
import gridsup as im  # noqa: E402
import meta_eval as me  # noqa: E402
import head_to_head as hh  # noqa: E402
import strata_calib as sc  # noqa: E402
import rich_point as rp  # noqa: E402
import point_gate_rich as pgr  # noqa: E402
import point_postgate as ppg  # noqa: E402

FOLDS = int(os.environ.get("FOLDS", 5))
NS = [int(n) for n in os.environ.get("NS", "64,160").split(",")]
SHIFT_REPS = int(os.environ.get("SHIFT_REPS", 3))
SHIFT_NAMES = {"cifar": ["prior uniform->skewed", "batch 16->128", "batch 128->16", "severity low->high",
                         "prior skew-covered A->B", "prior skew-covered B->A"],
               "digits": ["photometric->geometric", "one family->two", "batch >=64 -> <=16"],
               "acs": ["year 2014,2016->2018", "batch 16->128", "batch 128->16", "income low->high states"]}


def shift_scenarios(setting):
    """Distribution-shift scenarios of stress.py that apply to a setting (calibrate on the source
    condition, test on the target condition)."""
    import stress as st
    src, _ = hh.settings()[setting]
    fam = "digits" if src == "digits" else "acs" if str(src).startswith("acs") else "cifar"
    out = []
    for name in SHIFT_NAMES[fam]:
        _, is_src, is_tgt = st.SCENARIOS[f"{setting if fam == 'digits' else fam}|{name}"]
        out.append((name, is_src, is_tgt))
    return out


def slim(c):
    act = {a: {"gain": v["gain"], "D": {k: x.astype(np.float32) for k, x in v["D"].items() if k.startswith("CAG-blend")}}
           for a, v in c["act"].items()}
    return {"m": c["m"], "act": act, "post": c["post"]}


def scored(R, D, menu):
    refs = {a: me.ref_counts(R, menu, a, "consensus") for a in menu}
    pooled = im.pooled_of(refs)
    models = {k: rp.fit(R, menu, fn, deep) for k, (fn, deep) in rp.MODELS.items()}
    lam = len(R) / (len(R) + 16)
    return [slim(ppg.add_post(w, pgr.extend(w, rp.prep(w, menu, models, refs, pooled, lam), menu), menu))
            for w in D]


def grouped_split(W, field, n, i):
    """Seen split by whole groups (worlds sharing W[field]): R and C take alternate groups
    until together they hold at least n worlds; T is every other group."""
    groups = {}
    for w in W:
        groups.setdefault(w[field], []).append(w)
    names = sorted(groups)
    order = np.random.default_rng([n, i, 19]).permutation(len(names))
    R, C, T, k = [], [], [], 0
    for j in order:
        g = groups[names[j]]
        if len(R) + len(C) < n:
            (R if k % 2 == 0 else C).extend(g)
            k += 1
        else:
            T.extend(g)
    return R, C, T


def split_of(kind, args):
    if kind == "seen":
        setting, n, i = args
        src, menu = hh.settings()[setting]
        W = hh.load()[src]
        p = np.random.default_rng([n, i, 17]).permutation(len(W))
        field = os.environ.get("SEEN_GROUP")
        if field:
            return grouped_split(W, field, n, i) + (menu, [n, i])
        lab, T = [W[k] for k in p[:n]], [W[k] for k in p[n:]]
        return lab[:n // 2], lab[n // 2:], T, menu, [n, i]
    if kind == "shift":
        setting, si, i = args
        src, menu = hh.settings()[setting]
        W = hh.load()[src]
        name, is_src, is_tgt = shift_scenarios(setting)[si]
        S = [w for w in W if is_src(w)]
        T = [w for w in W if is_tgt(w)]
        p = np.random.default_rng([zlib.crc32(name.encode()), i]).permutation(len(S))
        return [S[k] for k in p[:len(S) // 2]], [S[k] for k in p[len(S) // 2:]], T, menu, [si, i, 2]
    setting, gi, i = args
    src, menu = hh.settings()[setting]
    W = hh.load()[src]
    _, is_test = hh.heldout_groups(setting)[gi]
    others = [w for w in W if not is_test(w)]
    T = [w for w in W if is_test(w)]
    p = np.random.default_rng([gi, i, 29]).permutation(len(others))
    return ([others[k] for k in p[:len(others) // 2]], [others[k] for k in p[len(others) // 2:]], T, menu,
            [gi, i, 1])


def key_of(kind, args):
    return f"{kind}__{args[0]}__{args[1]}__{args[2]}"


def build(j):
    kind, args = j
    path = CACHE / f"{key_of(kind, args)}.pkl"
    if path.exists() or path.with_suffix(".lock").exists():
        return
    path.with_suffix(".lock").touch()
    R, C, T, menu, seed = split_of(kind, args)
    fold = np.random.default_rng(list(seed) + [53]).permutation(len(R)) % FOLDS
    oof = []
    for f in range(FOLDS):
        oof += scored([w for w, k in zip(R, fold) if k != f], [w for w, k in zip(R, fold) if k == f], menu)
    out = {"menu": menu, "pc": scored(R, C, menu), "pt": scored(R, T, menu), "oof": oof,
           "groups": [sc.true_group(w) for w in T]}
    tmp = path.with_suffix(".tmp")
    pickle.dump(out, open(tmp, "wb"))
    tmp.replace(path)
    path.with_suffix(".lock").unlink(missing_ok=True)


def jobs(reps):
    kinds = os.environ.get("SPLITS", "seen,heldout,shift").split(",")
    J = [("seen", (s, n, i)) for s in hh.settings() for n in NS for i in range(reps)] if "seen" in kinds else []
    if os.environ.get("HELDOUT", "1") == "1" and "heldout" in kinds:
        only = [g for g in os.environ.get("HELDOUT_GROUPS", "").split(",") if g]
        J += [("heldout", (s, gi, i)) for s in hh.settings() for gi, (g, _) in enumerate(hh.heldout_groups(s))
              if not only or g in only for i in range(int(os.environ.get("HELDOUT_REPS", 2)))]
    if os.environ.get("SHIFT") == "1" and "shift" in kinds:
        J += [("shift", (s, si, i)) for s in hh.settings() for si in range(len(shift_scenarios(s)))
              for i in range(SHIFT_REPS)]
    return J


def keys():
    return sorted(p.stem for p in CACHE.glob("*.pkl"))  # finished splits only (written atomically)


def load(key):
    return pickle.load(open(CACHE / f"{key}.pkl", "rb"))


def bucket(key):
    kind, setting, a, _ = key.split("__")
    if kind == "shift":
        return f"{setting}|shift|{shift_scenarios(setting)[int(a)][0]}"
    return f"{setting}|seen|N={a}" if kind == "seen" else f"{setting}|heldout"


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    CACHE.mkdir(parents=True, exist_ok=True)
    with Pool(int(os.environ.get("WORKERS", os.cpu_count()))) as pool:
        J = jobs(reps)
        pool.map(build, J[::-1] if os.environ.get("REVERSE") == "1" else J, chunksize=1)


if __name__ == "__main__":
    main()

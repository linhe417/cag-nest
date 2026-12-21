"""Summary of the point-wise baselines against CAG-Nest on the same splits (protocol_pointwise_baselines.md).

Usage: python pointwise_summary.py <tag> [<tag> ...]
Reads results/pointwise_baselines_<tag>.json and results/rules_review_<tag>.json;
writes results/pointwise_summary.json and prints one table per tag.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RULES = ["CAG-Nest", "gate, no Gamma", "GBR", "GBR, uncalibrated", "CDG", "CDG, uncalibrated", "oracle single"]
B = 2000


def pooled(lists):
    d = np.array([x for L in lists for x, _ in L], bool)
    g = np.array([y for L in lists for _, y in L], float)
    return dict(harm=100 * float(np.mean(d & (g <= 0))), gain=100 * float(np.mean(g)), deploy=100 * float(np.mean(d)))


def summary(tag):
    pw = json.load(open(ROOT / "results" / f"pointwise_baselines_{tag}.json"))
    rv = json.load(open(ROOT / "results" / f"rules_review_{tag}.json"))
    keys = sorted(pw)
    for k in keys:  # same split: the oracle of both files must agree domain by domain
        assert np.allclose([g for _, g in rv[k]["oracle single"]], pw[k]["_oracle"], atol=1e-9), k
    get = {r: [rv[k][r] if r in rv[k] else pw[k][r] for k in keys] for r in RULES}
    out = {"splits": len(keys), "rules": {r: pooled(get[r]) for r in RULES}, "diff_ci": {}}
    rng = np.random.default_rng(0)
    for r in ["gate, no Gamma", "GBR", "GBR, uncalibrated", "CDG", "CDG, uncalibrated"]:
        boots = []
        for _ in range(B):
            idx = rng.integers(0, len(keys), len(keys))
            boots.append(pooled([get["CAG-Nest"][i] for i in idx])["gain"] - pooled([get[r][i] for i in idx])["gain"])
        d = out["rules"]["CAG-Nest"]["gain"] - out["rules"][r]["gain"]
        out["diff_ci"][r] = [d, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    return out


def main():
    path = ROOT / "results" / "pointwise_summary.json"
    allres = json.load(open(path)) if path.exists() else {}
    for tag in sys.argv[1:]:
        s = summary(tag)
        allres[tag] = s
        print(f"\n{tag} ({s['splits']} splits)")
        for r, v in s["rules"].items():
            ci = s["diff_ci"].get(r)
            extra = f"   CAG-Nest - this: {ci[0]:+.2f} [{ci[1]:+.2f}, {ci[2]:+.2f}]" if ci else ""
            print(f"  {r:20s} harm {v['harm']:5.1f}  gain {v['gain']:6.2f}  deploy {v['deploy']:5.1f}{extra}")
    json.dump(allres, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()

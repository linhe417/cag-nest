"""Split-level statistics from rules_review.py outputs.

For each bucket and rule: mean harm rate with a 95% bootstrap interval over
splits, the share of splits whose harm rate exceeds alpha, the deployment
rate, mean gain (points) with a 95% bootstrap interval, the mean gain of the
worst 5% of test domains (pooled over splits; CVaR), and the worst domain.

Usage: python rules_review_stats.py results/rules_review_<tag>.json [...]
"""
import json
import sys
from collections import defaultdict

import numpy as np

ALPHA = 0.1
B = 10000


def boot(v, rng):
    v = np.asarray(v, float)
    idx = rng.integers(0, len(v), size=(B, len(v)))
    m = v[idx].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def stats(files):
    rng = np.random.default_rng(0)
    runs = defaultdict(list)
    for f in files:
        for key, o in json.load(open(f)).items():
            runs[o["bucket"]].append(o)
    out = {}
    for bk, rs in sorted(runs.items()):
        names = [n for n in rs[0] if not n.startswith("_") and n != "bucket"]
        out[bk] = {"_n": len(rs)}
        for n in names:
            harm = np.array([np.mean([d and g <= 0 for d, g in r[n]]) for r in rs])
            gain = np.array([100 * np.mean([g for _, g in r[n]]) for r in rs])
            dep = float(np.mean([np.mean([d for d, _ in r[n]]) for r in rs]))
            dom = np.sort(np.concatenate([[100 * g for _, g in r[n]] for r in rs]))
            k = max(1, int(round(0.05 * len(dom))))
            out[bk][n] = {"harm": float(harm.mean()), "harm_ci": boot(harm, rng),
                          "splits_over_alpha": float((harm > ALPHA).mean()), "deploy": dep,
                          "gain": float(gain.mean()), "gain_ci": boot(gain, rng),
                          "cvar5": float(dom[:k].mean()), "worst": float(dom[0])}
    return out


def main():
    out = stats(sys.argv[1:])
    for bk, d in out.items():
        print(f"\n{bk} (n={d['_n']})")
        for n, s in d.items():
            if n.startswith("_"):
                continue
            print(f"  {n:24s} harm {100 * s['harm']:5.1f} [{100 * s['harm_ci'][0]:4.1f},{100 * s['harm_ci'][1]:4.1f}]"
                  f"  >alpha {100 * s['splits_over_alpha']:5.1f}%  deploy {100 * s['deploy']:5.1f}"
                  f"  gain {s['gain']:6.2f} [{s['gain_ci'][0]:6.2f},{s['gain_ci'][1]:6.2f}]"
                  f"  cvar5 {s['cvar5']:6.2f}  worst {s['worst']:6.2f}")
    json.dump(out, open(sys.argv[1].replace(".json", "_stats.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

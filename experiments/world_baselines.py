"""World-level reference rules that need no calibration: point-wise oracles, label-free ensembles and labelled A/B tests.

For every domain (world) of a cache, with gains in accuracy points over f0:
  best_single     best whole update chosen with the test labels (0 if none helps)
  point_single    best single update restricted to its corrections (an oracle gate on one update):
                  the ceiling for gated candidates f_{a|t}
  point_menu      a point is correct if f0 or any update is correct (unreachable by any selector)
  vote            majority vote of f0 and the menu, ties to f0's label, always deployed
  maxconf         per point, the prediction of the most confident model among f0 and the menu
  ab<k>_plug      label k random points of the domain, deploy the update with the best estimated gain if positive
  ab<k>_test      the same, but deploy only if a one-sided exact sign test on the labelled discordant points
                  rejects at level alpha / |menu|
Harm is the share of domains where the deployed predictor has gain <= 0.

Usage: python world_baselines.py <worlds dir> <output.json> name=file.pkl [name=file.pkl ...]
"""
import json, pickle, sys
import numpy as np
from scipy.stats import binom

ALPHA = 0.1
KS = [10, 30, 100, 300]
DRAWS = 20

def analyse(path, name):
    W = pickle.load(open(path, 'rb'))
    menu = list(W[0]['pa'])
    rng = np.random.default_rng(0)
    rows = []
    ab = {k: {'plug': [], 'test': []} for k in KS}
    for w in W:
        y, p0, c0 = w['y'].astype(np.int64), w['p0'], w['c0']
        m = len(y)
        r0 = (p0 == y)
        R = np.stack([(w['pa'][a] == y) for a in menu])          # |A| x m
        P = np.stack([w['pa'][a] for a in menu])
        C = np.stack([w['ca'][a] for a in menu])
        g = (R.mean(1) - r0.mean()) * 100                         # gain of each update, points
        fix = ((R & ~r0).sum(1)) / m * 100                        # corrections only
        anyc = (R.any(0) | r0).mean() * 100 - r0.mean() * 100
        # majority vote over f0 and the menu; ties broken towards f0's label
        allp = np.vstack([p0[None], P])
        cnt = (allp[:, None, :] == allp[None, :, :]).sum(0).astype(float)
        cnt[0] += 0.5                                              # ties go to f0's label
        vote = allp[cnt.argmax(0), np.arange(m)]
        g_vote = ((vote == y).mean() - r0.mean()) * 100
        # per-point maximum confidence over f0 and the menu
        allc = np.vstack([c0[None], C])
        pick = allp[allc.argmax(0), np.arange(m)]
        g_conf = ((pick == y).mean() - r0.mean()) * 100
        rows.append(dict(best_single=float(max(0.0, g.max())), best_single_raw=float(g.max()),
                         point_single=float(fix.max()), point_menu=float(anyc),
                         vote=float(g_vote), maxconf=float(g_conf)))
        # A/B test with k labelled points from the test domain
        for k in KS:
            for _ in range(DRAWS):
                idx = rng.choice(m, size=min(k, m), replace=False)
                est = R[:, idx].mean(1) - r0[idx].mean()
                a = int(est.argmax())
                plug = (est[a] > 0, g[a] if est[a] > 0 else 0.0)
                npos = int((R[a, idx] & ~r0[idx]).sum()); nneg = int((~R[a, idx] & r0[idx]).sum())
                n = npos + nneg
                pval = binom.sf(npos - 1, n, 0.5) if n > 0 else 1.0   # one-sided exact sign test
                ok = n > 0 and pval <= ALPHA / len(menu)
                test = (ok, g[a] if ok else 0.0)
                ab[k]['plug'].append(plug); ab[k]['test'].append(test)
    out = {'menu': menu, 'n_domains': len(W), 'm': int(len(W[0]['y']))}
    for f in rows[0]:
        v = np.array([r[f] for r in rows])
        out[f] = {'gain': float(v.mean()), 'harm': float((v <= 0).mean()) if f in ('vote', 'maxconf') else None}
    for k in KS:
        for kind in ('plug', 'test'):
            dep = np.array([d for d, _ in ab[k][kind]]); v = np.array([x for _, x in ab[k][kind]])
            out[f'ab{k}_{kind}'] = {'gain': float(v.mean()), 'harm': float(((v <= 0) & dep).mean() + 0.0),
                                   'deploy': float(dep.mean())}
    return out

if __name__ == '__main__':
    res = {}
    base = sys.argv[1]
    for name, f in [a.split('=') for a in sys.argv[3:]]:
        res[name] = analyse(f'{base}/{f}', name)
        print(name, json.dumps({k: v for k, v in res[name].items() if k != 'menu'}), flush=True)
    json.dump(res, open(sys.argv[2], 'w'), indent=1)

"""Learn then Test (Angelopoulos et al., 2021) at the level of domains.

A deploy-or-keep rule with a tuning parameter (a threshold on a label-free
score, or the Gamma of a CAG-type rule) is calibrated on the labelled
calibration domains C. The loss of a domain is the harm indicator
(deployed and gain <= 0). For each parameter value the null hypothesis
"harm rate > alpha" is tested with the exact binomial p-value
P(Binom(n, alpha) <= k), k = number of harmful deployments among the n
calibration domains. The values are tested in a fixed sequence from the
most to the least conservative; the sequence stops at the first p-value
above delta and the last value before it is used, so that
P(harm rate of the chosen rule <= alpha) >= 1 - delta over the draw of C (domains exchangeable). This differs from
the conformal rules elsewhere in the code, which bound the expected harm
rate (marginal over C and the test domain). With fewer than
log(delta) / log(1 - alpha) calibration domains (22 for alpha = delta = 0.1)
no value can be accepted and the rule never deploys.
"""
import math

import numpy as np
from scipy.stats import binom
from sklearn.ensemble import RandomForestRegressor

DELTA = 0.1


def fixed_sequence(H, alpha, delta=DELTA):
    """H: bool array (n domains, L rules), columns from most to least conservative.

    Returns the index of the last column accepted in the fixed sequence, or -1.
    """
    H = np.asarray(H, bool)
    n, j_hat = H.shape[0], -1
    for j in range(H.shape[1]):
        if binom.cdf(int(H[:, j].sum()), n, alpha) <= delta:
            j_hat = j
        else:
            break
    return j_hat


def score_tau(best, alpha, delta=DELTA):
    """best: list of (score of the chosen update, chosen update harmful) per calibration domain.

    The rule deploys the chosen update when its score exceeds tau. Returns the
    smallest tau accepted by the fixed sequence (math.inf: never deploy).
    """
    s = np.array([b[0] for b in best], float)
    h = np.array([b[1] for b in best], bool)
    taus = np.r_[math.inf, np.unique(s[np.isfinite(s)])[::-1], -math.inf]
    H = np.stack([h & (s > t) for t in taus], axis=1)
    j = fixed_sequence(H, alpha, delta)
    return float(taus[j]) if j >= 0 else math.inf


def heur_tau(cal, key, alpha, delta=DELTA):
    """Threshold for the rule 'deploy the update with the largest c[key] if it exceeds tau'."""
    best = []
    for c in cal:
        a = max(c[key], key=c[key].get)
        best.append((c[key][a], c["gains"][a] <= 0))
    return score_tau(best, alpha, delta)


def decide(est, tau):
    a = max(est, key=est.get)
    return a if est[a] > tau else "keep"


def learned_selector(cal, alpha, delta=DELTA):
    """Random-forest gain regressor (as in meta_eval.evaluate), fitted on the first
    half of C and calibrated by LTT on the second half. Returns a decision function."""
    menu = list(cal[0]["gains"])
    half = len(cal) // 2
    X = np.array([c["feats"][a] for c in cal[:half] for a in menu])
    y = np.array([c["gains"][a] for c in cal[:half] for a in menu])
    model = RandomForestRegressor(100, min_samples_leaf=3, random_state=0, n_jobs=1).fit(X, y)

    def preds(c):
        return dict(zip(menu, model.predict(np.array([c["feats"][a] for a in menu]))))
    best = []
    for c in cal[half:]:
        p = preds(c)
        a = max(p, key=p.get)
        best.append((p[a], c["gains"][a] <= 0))
    tau = score_tau(best, alpha, delta)
    return lambda c: decide(preds(c), tau)


def grid_rule(decs_cal, alpha, delta=DELTA):
    """decs_cal: per calibration domain, the list over the Gamma grid (ascending)
    of (deployed, gain). Larger Gamma is more conservative, so the sequence runs
    from the last grid point down. Returns the grid index to use, or -1 (never deploy)."""
    G = len(decs_cal[0])
    H = np.array([[d[gi][0] and d[gi][1] <= 0 for gi in reversed(range(G))] for d in decs_cal], bool)
    j = fixed_sequence(H, alpha, delta)
    return G - 1 - j if j >= 0 else -1


def apply_grid(dec, gi):
    return dec[gi] if gi >= 0 else (False, 0.0)

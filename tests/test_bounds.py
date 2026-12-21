"""Tests for the closed-form bounds, finite-sample validity and calibration."""
import itertools
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cag import delta_bounds, stratum_lower_bound, transductive_lcb  # noqa: E402

H = np.array([-1.0, 0.0, 1.0])


def brute(p, g):
    """Fractional-linear program over rho in [1/g, g]^3: optimum at a vertex."""
    vals = []
    for rho in itertools.product([1 / g, g], repeat=3):
        w = np.array(p) * np.array(rho)
        if w.sum() > 0:
            vals.append(float(w @ H / w.sum()))
    return min(vals), max(vals)


def test_closed_form_matches_vertex_enumeration():
    rng = np.random.default_rng(0)
    for _ in range(2000):
        p = rng.dirichlet([0.5, 0.5, 0.5])
        g = float(np.exp(rng.uniform(0, 2)))
        lo, hi = delta_bounds(*p, g)
        blo, bhi = brute(p, g)
        assert abs(lo - blo) < 1e-9 and abs(hi - bhi) < 1e-9


def test_sharpness_by_dense_search():
    """Vertex claim checked against random interior rho."""
    rng = np.random.default_rng(1)
    for _ in range(200):
        p = rng.dirichlet([1, 1, 1])
        g = 2.0
        lo, hi = delta_bounds(*p, g)
        rho = rng.uniform(1 / g, g, size=(5000, 3))
        w = p * rho
        v = (w @ H) / w.sum(1)
        assert v.min() >= lo - 1e-12 and v.max() <= hi + 1e-12


def test_gamma_one_is_point_and_odds_criterion():
    p = (0.2, 0.3, 0.5)
    lo, hi = delta_bounds(*p, 1.0)
    assert abs(lo - 0.3) < 1e-12 and abs(hi - 0.3) < 1e-12
    # certified iff p+/p- > Gamma^2, independent of p0
    for p0 in (0.0, 0.4, 0.9):
        pm, pp = (1 - p0) * 0.25, (1 - p0) * 0.75  # ratio 3
        assert delta_bounds(pm, p0, pp, math.sqrt(3) * 0.99)[0] > 0
        assert delta_bounds(pm, p0, pp, math.sqrt(3) * 1.01)[0] < 0


def test_width_bound_tanh():
    rng = np.random.default_rng(2)
    for _ in range(2000):
        p = rng.dirichlet([1, 1, 1])
        g = float(np.exp(rng.uniform(0, 2)))
        lo, hi = delta_bounds(*p, g)
        assert hi - lo <= 2 * math.tanh(math.log(g)) + 1e-12


def test_signed_tilt_monotone_and_mirrors_upper():
    rng = np.random.default_rng(5)
    gs = np.exp(np.linspace(np.log(0.1), np.log(20), 200))
    for _ in range(500):
        p = rng.dirichlet([1, 1, 1])
        lo = [delta_bounds(*p, g)[0] for g in gs]
        assert all(a >= b - 1e-12 for a, b in zip(lo, lo[1:]))
        g = float(np.exp(rng.uniform(0, 2)))
        assert abs(delta_bounds(*p, 1 / g)[0] - delta_bounds(*p, g)[1]) < 1e-12
    c = (3, 5, 12)
    sl = [stratum_lower_bound(c, g, 0.1) for g in gs]
    assert all(a >= b - 1e-12 for a, b in zip(sl, sl[1:]))


def test_pointwise_lower_matches_scalar():
    from cag import pointwise_lower
    rng = np.random.default_rng(6)
    P = rng.dirichlet([1, 1, 1], size=300)
    for g in (0.3, 1.0, 1.7, 4.0):
        v = pointwise_lower(P, g)
        ref = np.array([delta_bounds(*p, g)[0] for p in P])
        assert np.allclose(v, ref, atol=1e-12)


def test_grid_sup_conformal_validity_nonmonotone():
    """Random non-monotone rules on exchangeable domains: harmful rate <= alpha."""
    from cag import grid_sup_score, grid_gamma
    from cag.conformal import calibrate_gamma
    rng = np.random.default_rng(7)
    grid = np.exp(np.linspace(np.log(0.1), np.log(10), 30))
    alpha, harms = 0.1, []
    for _ in range(400):
        doms = rng.random((61, 30)) < rng.beta(1, 8)          # harmful-deploy pattern per grid point
        sc = [grid_sup_score(grid, d) for d in doms[:60]]
        g = grid_gamma(grid, calibrate_gamma(sc, alpha))
        harms.append(False if g is None else bool(doms[60][list(grid).index(g)]))
    assert np.mean(harms) <= alpha + 0.03


def test_finite_sample_validity():
    rng = np.random.default_rng(3)
    fails, trials = 0, 2000
    p = np.array([0.15, 0.25, 0.6])
    g = 1.5
    target = delta_bounds(*p, g)[0]
    for _ in range(trials):
        c = rng.multinomial(60, p)
        if stratum_lower_bound(c, g, 0.1) > target:
            fails += 1
    assert fails / trials <= 0.1


def test_transductive_coverage_worst_case_world():
    """Target labels drawn from the adversarial (lower-bound-attaining) law."""
    rng = np.random.default_rng(4)
    g, delta, m = 1.5, 0.1, 2000
    p_ref = np.array([0.2, 0.2, 0.6])
    # worst-case target law at gamma
    rho = np.array([g, 1 / g, 1 / g])
    q = p_ref * rho / (p_ref * rho).sum()
    miss = 0
    for _ in range(500):
        ref = {0: tuple(rng.multinomial(300, p_ref))}
        n_d = 400
        h = rng.choice([-1, 0, 1], size=n_d, p=q)
        g_t = h.sum() / m
        cert = transductive_lcb(np.zeros(n_d, int), m, ref, g, delta)
        miss += g_t < cert.lcb
    assert miss / 500 <= delta

"""Synthetic checks.

E1: false-certification rate P(LCB > 0, G_T <= 0) against the true deviation
    Gamma_true, for several assumed Gamma.
E2: labels needed to certify a positive gain when labelling only flips
    versus labelling the whole batch.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cag import transductive_lcb, targeted_label_lcb, random_label_lcb  # noqa: E402
from plotstyle import setup, SERIES, INK2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(0)
ALPHA = 0.1


def worst_case_target(p_ref, g_true):
    rho = np.array([g_true, 1 / g_true, 1 / g_true])  # up-weight hurts
    q = p_ref * rho
    return q / q.sum()


def e1(trials=1000, m=5000, flip=0.1, n_ref=400):
    """Reference help/hurt odds chosen so that the worst-case world at
    Gamma_true has gain ~ 0 or below (the hardest regime for error control)."""
    gammas_true = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
    gammas_assumed = [1.0, 1.5, 2.0]
    res = {str(ga): [] for ga in gammas_assumed}
    for gt in gammas_true:
        # reference odds p+/p- = gt^2 * 1.0 -> worst-case target exactly gain 0;
        # pick slightly below so true gain is negative.
        p0 = 0.2
        ratio = gt ** 2 * 0.9
        pm = (1 - p0) / (1 + ratio)
        p_ref = np.array([pm, p0, 1 - p0 - pm])
        q = worst_case_target(p_ref, gt)
        n_d = int(flip * m)
        for ga in gammas_assumed:
            bad = 0
            for _ in range(trials):
                ref = {0: tuple(rng.multinomial(n_ref, p_ref))}
                h = rng.choice([-1, 0, 1], size=n_d, p=q)
                g_t = h.sum() / m
                lcb = transductive_lcb(np.zeros(n_d, int), m, ref, ga, ALPHA).lcb
                bad += (lcb > 0) and (g_t <= 0)
            res[str(ga)].append(bad / trials)
    return gammas_true, res


def e2(m=10000, delta_true=0.3, trials=300):
    """Smallest k (on a grid) with P(LCB > 0) >= 0.8."""
    flips = [0.02, 0.05, 0.1, 0.2, 0.4]
    ks = np.unique(np.round(np.logspace(1, 4, 40)).astype(int))
    # pattern law on D with mean delta_true and 20% both-wrong
    p0 = 0.2
    pp = (1 - p0 + delta_true) / 2
    q = np.array([1 - p0 - pp, p0, pp])
    out = {"targeted": [], "random": []}
    for fr in flips:
        n_d = int(fr * m)
        for mode in out:
            need = None
            for k in ks:
                if mode == "targeted" and k > n_d:
                    break
                ok = 0
                for _ in range(trials):
                    if mode == "targeted":
                        h = rng.choice([-1, 0, 1], size=k, p=q)
                        lcb = targeted_label_lcb(h, n_d, m, ALPHA)
                    else:
                        in_d = rng.random(k) < fr
                        h = np.where(in_d, rng.choice([-1, 0, 1], size=k, p=q), 0)
                        lcb = random_label_lcb(h, ALPHA)
                    ok += lcb > 0
                if ok / trials >= 0.8:
                    need = int(k)
                    break
            out[mode].append(need)
    return flips, out


def main():
    setup()
    gt, r1 = e1()
    fl, r2 = e2()
    json.dump({"e1": {"gamma_true": gt, "false_cert_rate": r1},
               "e2": {"flip_rate": fl, "labels_needed": r2}},
              open(OUT / "synthetic.json", "w"), indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for i, (ga, ys) in enumerate(r1.items()):
        ax[0].plot(gt, ys, marker="o", color=SERIES[i], label=f"assumed Γ = {ga}")
    ax[0].axhline(ALPHA, color=INK2, ls="--", lw=1)
    ax[0].text(gt[-1], ALPHA + 0.02, "α = 0.1", ha="right", color=INK2)
    ax[0].set_xlabel("true deviation Γ_true")
    ax[0].set_ylabel("false certification rate")
    ax[0].set_title("E1  error is controlled iff Γ ≥ Γ_true", loc="left")
    ax[0].legend()
    for i, (mode, ys) in enumerate(r2.items()):
        xs = [f for f, y in zip(fl, ys) if y is not None]
        yv = [y for y in ys if y is not None]
        ax[1].plot(xs, yv, marker="o", color=SERIES[i],
                   label="labels from flip set" if mode == "targeted" else "labels uniform on batch")
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].set_xticks(fl, [f"{f:g}" for f in fl])
    ax[1].xaxis.set_minor_locator(plt.NullLocator())
    ax[0].legend(loc="center right")
    ax[1].set_xlabel("flip rate |D|/m")
    ax[1].set_ylabel("labels to certify (80% power)")
    ax[1].set_title("E2  flip-targeted labelling", loc="left")
    ax[1].legend()
    fig.savefig(OUT / "synthetic.png")
    print(json.dumps({"e1": r1, "e2": r2}, indent=1))


if __name__ == "__main__":
    main()

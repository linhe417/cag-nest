"""Figure: gain against harmful deployments on Digits-C."""
import json
from pathlib import Path

from plotstyle import setup, SERIES, INK2
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
s = json.load(open(ROOT / "results" / "digits_c.json"))["summary"]
st = json.load(open(ROOT / "results" / "digits_strata.json"))
setup()
fig, ax = plt.subplots(figsize=(6.4, 4))
base = [("always_bn", "always BN-Adapt"), ("always_tent", "always Tent"),
        ("atc_diff", "ATC difference"), ("conf_diff", "confidence difference")]
for k, lab in base:
    ax.scatter(100 * s[k]["harmful_rate"], s[k]["mean_gain_pp"], s=60, color=INK2, zorder=3)
ax.annotate("always-adapt (BN, Tent) and\nATC / confidence difference",
            (20.8, 7.5), xytext=(21.5, 5.6), ha="center", fontsize=8.5,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
for i, (kind, lab) in enumerate([("conf0", "CAG, f0-confidence strata"),
                                 ("consensus_confa", "CAG, consensus strata")]):
    xs = [100 * st[kind][g]["harmful_rate"] for g in ["1.0", "1.25", "1.5", "2.0"]]
    ys = [st[kind][g]["mean_gain_pp"] for g in ["1.0", "1.25", "1.5", "2.0"]]
    ax.plot(xs, ys, marker="o", color=SERIES[i], label=lab, zorder=4)
    ax.annotate("Γ=1", (xs[0], ys[0]), xytext=(6, 4), textcoords="offset points", fontsize=8.5)
    ax.annotate("Γ=2", (xs[-1], ys[-1]), xytext=(6, -10), textcoords="offset points", fontsize=8.5)
ax.axvline(10, color=INK2, ls="--", lw=1)
ax.text(10.4, 9.6, "α = 10%", color=INK2, fontsize=8.5)
ax.axhline(s["oracle"]["mean_gain_pp"], color=INK2, ls=":", lw=1)
ax.text(24, s["oracle"]["mean_gain_pp"] + 0.2, "oracle", color=INK2, ha="right", fontsize=8.5)
ax.set_xlim(-1.5, 24.5)
ax.set_xlabel("harmful deployments (% of 168 worlds)")
ax.set_ylabel("mean realised gain (accuracy pp)")
ax.set_title("Digits-C: gain kept vs. harm avoided", loc="left")
ax.legend(loc="lower right")
fig.savefig(ROOT / "results" / "digits_c.png")

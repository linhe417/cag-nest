"""Figure: meta-shift results at several alpha."""
import json
from pathlib import Path

from plotstyle import setup, SERIES, INK2
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
r = json.load(open(ROOT / "results" / "meta_eval.json"))
setup()
fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=False)
titles = {"tta": "Test-time adaptation menu", "replace": "Model-replacement menu"}
methods = [("CAG conformal", "CAG (conformal Γ)"), ("atc conformal", "conformal ATC difference"),
           ("conf conformal", "conformal confidence difference")]
alphas = [0.05, 0.1, 0.2]
for ax, menu in zip(axes, ["tta", "replace"]):
    res = [r[f"iid|{menu}|consensus|alpha={a}"] for a in alphas]
    for i, (k, lab) in enumerate(methods):
        xs = [100 * x[k]["harm"] for x in res]
        ys = [x[k]["gain"] for x in res]
        ax.plot(xs, ys, marker="o", color=SERIES[i], label=lab, zorder=3)
        if i == 0:
            offs = {0.05: (-4, -15), 0.1: (2, 8), 0.2: (-4, -15)}
            for a, x, y in zip(alphas, xs, ys):
                ax.annotate(f"α={a:g}", (x, y), xytext=offs[a], textcoords="offset points", fontsize=8.5)
    al = res[1]["always best-on-cal"]
    ax.scatter(100 * al["harm"], al["gain"], color=INK2, s=50, zorder=3)
    ax.annotate("always adapt", (100 * al["harm"], al["gain"]), xytext=(0, 9),
                textcoords="offset points", ha="center", fontsize=8.5)
    orc = res[1]["oracle"]["gain"]
    ax.axhline(orc, color=INK2, ls=":", lw=1)
    ax.text(1, orc + 0.15, "oracle", color=INK2, fontsize=8.5)
    ax.plot([0, 20], [0, 0], alpha=0)
    for a in alphas:
        ax.axvline(100 * a, color=INK2, ls="--", lw=0.6, alpha=0.5)
    ax.set_xlim(-0.5, 27)
    ax.set_ylim(0, 9.3)
    ax.set_title(titles[menu], loc="left")
    ax.set_xlabel("harmful deployments (% of test domains)")
axes[0].set_ylabel("mean realised gain (accuracy pp)")
axes[0].legend(loc="lower right", fontsize=8.5)
fig.suptitle("Same α, more gain: 300 i.i.d. shift domains, 500 calibration/test splits",
             x=0.01, ha="left", fontsize=11)
fig.savefig(ROOT / "results" / "meta_iid.png")

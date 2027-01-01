"""README chart: CV, public and private AUC of every distinct submission (light + dark SVG).

    uv run python scripts/analysis/readme_figure.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

d = pd.read_csv("experiments/final_scores.csv")
x = range(len(d))
THEMES = {
    "light": dict(bg="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", base="#c2c2c2", c=("#257de0", "#f47230", "#00b894")),
    "dark": dict(bg="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", base="#474747", c=("#338ced", "#e76624", "#00a888")),
}
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "svg.fonttype": "path", "svg.hashsalt": "s6e12"})
for name, t in THEMES.items():
    fig, ax = plt.subplots(figsize=(10, 5.2), facecolor=t["bg"])
    ax.set_facecolor(t["bg"])
    ax.grid(axis="y", color=t["grid"], lw=1)
    ax.set_axisbelow(True)
    for s, c, lab in zip(("private_auc", "public_auc", "cv_auc"), t["c"], ("Private leaderboard", "Public leaderboard", "Cross-validation"), strict=True):
        ax.plot(x, d[s], color=c, lw=2, marker="o", ms=8, mec=t["bg"], mew=1.5, label=lab, solid_capstyle="round", zorder=3)
    i, e = d.index[d.run_id == "B0018"][0], len(d) - 1
    for s, dy in (("public_auc", 6), ("private_auc", -7), ("cv_auc", 0)):
        ax.annotate(f"{d[s][e]:.5f}", (e, d[s][e]), xytext=(11, dy), textcoords="offset points", va="center", color=t["ink"], fontsize=10)
    ax.annotate("B0018: CV goes up,\nboth leaderboards go down\n(suspected label leak)", (i, d.cv_auc[i]), xytext=(i, 0.83695), ha="center", va="top",
                color=t["ink"], fontsize=10, arrowprops=dict(arrowstyle="-", color=t["ink2"], lw=1, shrinkB=7))
    ax.set_xticks(list(x), d.run_id, color=t["ink2"], fontsize=9.5)
    ax.set_ylim(0.836, 0.8395)
    ax.set_xlim(-0.4, len(d) - 0.25)
    ax.yaxis.set_major_formatter("{x:.4f}")
    ax.tick_params(length=0, colors=t["ink2"])
    for k, sp in ax.spines.items():
        sp.set_visible(k == "bottom")
        sp.set_color(t["base"])
    fig.text(0.07, 0.955, "Cross-validation tracked the leaderboard, with one telling exception", color=t["ink"], fontsize=14, weight="bold", va="center")
    fig.text(0.07, 0.905, "ROC AUC of each submission, in the order they were submitted (Dec 8 to Dec 31)", color=t["ink2"], fontsize=10.5, va="center")
    ax.legend(loc="lower right", frameon=False, labelcolor=t["ink"], fontsize=10)
    fig.subplots_adjust(left=0.07, right=0.945, top=0.87, bottom=0.07)
    fig.savefig(f"docs/assets/scores-{name}.svg", facecolor=t["bg"], metadata={"Date": None})
    fig.savefig(f"artifacts/logs/scores-{name}.png", facecolor=t["bg"], dpi=110)
    plt.close(fig)

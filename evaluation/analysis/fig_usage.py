"""Figure: deployment usage (monthly sessions; Auto-router source selection). Data: Experiment/analysis/library_stats_2026-11-24.md."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
BLUE, ORANGE = "#2a78d6", "#eb6834"  # categorical slots 1-2 (validated: scripts/validate_palette.js, light)
months = ["Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov*"]
total = [1, 22, 24, 50, 38, 44, 25, 35, 25]
completed = [0, 4, 7, 41, 33, 35, 22, 28, 20]
other = [t - c for t, c in zip(total, completed)]
sources = ["Semantic Scholar", "OpenAlex", "Google web", "Google Patents", "Internal reports"]
share = [63.8, 62.6, 38.9, 12.9, 2.0]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.facecolor": SURFACE, "figure.facecolor": "white"})
fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 1.9), gridspec_kw={"width_ratios": [1.25, 1]})
x = range(len(months))
a.bar(x, completed, width=0.62, color=BLUE, edgecolor=SURFACE, linewidth=1.0, label="Completed")
a.bar(x, other, width=0.62, bottom=completed, color=ORANGE, edgecolor=SURFACE, linewidth=1.0, label="Failed / unfinished")
a.set_xticks(list(x), months); a.set_ylabel("Sessions per month")
a.yaxis.grid(True, color=GRID, linewidth=0.6); a.set_axisbelow(True)
for s in ("top", "right", "left"): a.spines[s].set_visible(False)
a.tick_params(length=0)
a.set_ylim(0, 64); a.set_yticks([0, 10, 20, 30, 40, 50]); a.legend(frameon=False, loc="upper center", ncol=2, fontsize=6.5, labelcolor=INK, handlelength=1.2, columnspacing=1.0)
a.set_title("(a) Library sessions, 2026 (*to Nov 24)", fontsize=7, color=INK, loc="left")
y = range(len(sources))[::-1]
b.barh(list(y), share, height=0.58, color=BLUE, edgecolor=SURFACE, linewidth=1.0)
b.set_yticks(list(y), sources); b.set_xlim(0, 75); b.set_xlabel("% of 5,190 routed queries")
for yy, v in zip(y, share):
    b.text(v + 1.2, yy, f"{v:.1f}%", va="center", fontsize=6.5, color=INK)
b.xaxis.grid(True, color=GRID, linewidth=0.6); b.set_axisbelow(True)
for s in ("top", "right", "bottom"): b.spines[s].set_visible(False)
b.tick_params(length=0)
b.set_title("(b) Auto router: sources selected per query", fontsize=7, color=INK, loc="left")
fig.tight_layout(w_pad=1.5)
fig.savefig("Publication/paper/latex/figures/usage.pdf", bbox_inches="tight")
fig.savefig("Publication/paper/latex/figures/usage.png", dpi=200, bbox_inches="tight")
print("saved")

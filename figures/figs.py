from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "lines.linewidth": 1.3, "lines.markersize": 3,
    "figure.dpi": 200,
})
RED, AMB, GRN, GRY = "#C0392B", "#D08C34", "#3E7D5A", "#8A8F9C"
R = [0, 1, 2, 3, 4, 5]
HERE = Path(__file__).resolve().parent
DATA = HERE / "figure_data"

def read_rows(name):
    with (DATA / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

summary = read_rows("main_summary.csv")
alce = read_rows("main_alce_summary.csv")

def series(rows, condition, key):
    selected = sorted((r for r in rows if r["condition"] == condition),
                      key=lambda r: int(r["generation"]))
    assert [int(r["generation"]) for r in selected] == R
    return [float(r[key]) for r in selected]

# ---- Figure 1: laundering ratio by round (runs/main/summary.csv) -------------
L = {
    title: (series(summary, cond, "laundering_ratio"),
            series(summary, cond, "laundering_ratio_lo"),
            series(summary, cond, "laundering_ratio_hi"), color)
    for cond, title, color in [
        ("bm25", "Normal search (BM25)", RED),
        ("prov_oracle", "Provenance-aware (mine)", AMB),
        ("mmr", "MMR", GRN),
        ("no_feedback", "Control (no feedback)", GRY)
    ]
}
fig, ax = plt.subplots(figsize=(3.25, 2.3))
for name, (m, lo, hi, c) in L.items():
    ax.plot(R, m, color=c, marker="o", label=name, zorder=3)
    ax.fill_between(R, lo, hi, color=c, alpha=0.13, linewidth=0)
ax.axhline(1.0, color="#444", ls=(0, (3, 3)), lw=0.6, zorder=1)
ax.set_xlabel("Round"); ax.set_ylabel("Evidence multiplication $M$")
ax.set_ylim(0.9, 4.1); ax.set_xlim(-0.15, 5.15); ax.set_xticks(R)
ax.legend(frameon=False, loc="upper left", handlelength=1.4, borderpad=0.1)
fig.tight_layout(pad=0.3); fig.savefig(HERE / "fig_rounds.pdf")
plt.close(fig)

# ---- Figure 2: lexical claim-level support against grounding ---------------
lexical = [r for r in alce if r["scorer"] == "lexical"]
A = {cond: (series(lexical, cond, "alce_precision"),
            series(lexical, cond, "grounded"))
     for cond in ("bm25", "no_feedback")}
fig, ax = plt.subplots(figsize=(3.25, 2.5))
ax.plot(R, A["bm25"][0], color=RED, marker="o", label="BM25: lexical")
ax.plot(R, A["bm25"][1], color=RED, marker="s", ls="--", label="BM25: grounded")
ax.plot(R, A["no_feedback"][0], color=GRY, marker="o", label="Control: lexical")
ax.plot(R, A["no_feedback"][1], color=GRY, marker="s", ls="--", label="Control: grounded")
ax.annotate("", xy=(5, 0.985), xytext=(5, 0.760),
            arrowprops=dict(arrowstyle="<->", color="#333", lw=0.7))
ax.text(4.86, 0.872, "0.24", ha="right", va="center", fontsize=7, color="#333")
ax.set_xlabel("Round"); ax.set_ylabel("Score")
ax.set_ylim(0.60, 1.03); ax.set_xlim(-0.15, 5.3); ax.set_xticks(R)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.27),
          handlelength=1.6, borderpad=0.1, ncol=2, columnspacing=0.8, fontsize=6.5)
fig.tight_layout(pad=0.3); fig.savefig(HERE / "fig_alce.pdf")
plt.close(fig)

# ---- Figure 3 (appendix): all ten conditions at round 5 ---------------------
round5 = {r["condition"]: float(r["laundering_ratio"])
          for r in summary if int(r["generation"]) == 5}
C = [(title, round5[condition], color) for condition, title, color in [
    ("no_feedback", "Control (no feedback)", GRY),
    ("source_filter", "Block AI sources", GRY),
    ("mmr", "MMR", GRN),
    ("minhash", "Near-duplicate removal", GRN),
    ("prov_oracle", "Provenance, oracle", AMB),
    ("prov_unnormalized", "Provenance, raw bonus", AMB),
    ("prov_realistic", "Provenance, realistic", AMB),
    ("no_citations", "Citations stripped", RED),
    ("bm25", "Normal search (BM25)", RED),
    ("dense", "Embedding search", RED)
]]
fig, ax = plt.subplots(figsize=(3.25, 2.5))
ax.barh([c[0] for c in C], [c[1] for c in C], color=[c[2] for c in C], height=0.68)
for i, c in enumerate(C):
    ax.text(c[1] + 0.06, i, f"{c[1]:.2f}", va="center", fontsize=6.5, color="#333")
ax.axvline(1.0, color="#444", ls=(0, (3, 3)), lw=0.6)
ax.set_xlabel("Evidence multiplication $M$ at round 5")
ax.set_xlim(0, 4.3); ax.invert_yaxis()
ax.tick_params(axis="y", length=0)
fig.tight_layout(pad=0.3); fig.savefig(HERE / "fig_conditions.pdf")
plt.close(fig)
print("3 figures written")

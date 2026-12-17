from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 7.5, "figure.dpi": 200})
NAVY, RED, CARD = "#23305B", "#C0392B", "#EEF1F7"

fig, ax = plt.subplots(figsize=(6.6, 1.8))
ax.set_xlim(-2, 102); ax.set_ylim(0, 30); ax.axis("off")

def box(x, title, sub):
    w, h, y = 21, 11, 15
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.2",
                                linewidth=0.9, edgecolor=NAVY, facecolor=CARD))
    ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
            fontsize=7.8, weight="bold", color="#141A2A")
    ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center",
            fontsize=6.5, color="#4A5168", linespacing=1.4)

box(1,  "Corpus at round $g$", "abstracts, canaries,\nreports from rounds $<g$")
box(27, "Retriever",           "selects $k=5$\n(ten conditions)")
box(53, "Agent",               "Qwen2.5-7B\nverdict + citations")
box(79, "Report",              "joins the corpus,\nvisible from $g{+}1$")

for x1, x2 in [(22, 27), (48, 53), (74, 79)]:
    ax.add_patch(FancyArrowPatch((x1, 20.5), (x2, 20.5), arrowstyle="-|>",
                                 mutation_scale=7, linewidth=0.9, color=NAVY))

# feedback edge, routed below the row
ax.add_patch(FancyArrowPatch((89.5, 15), (11.5, 15), arrowstyle="-|>", mutation_scale=8,
                             linewidth=1.2, color=RED,
                             connectionstyle="arc3,rad=-0.22"))
ax.text(50.5, 1.9, "the loop: a report becomes retrievable evidence for later agents."
                   "  The control removes this edge and nothing else.",
        ha="center", va="center", fontsize=6.8, color=RED, style="italic")

fig.tight_layout(pad=0.15)
fig.savefig(Path(__file__).resolve().parent / "fig_loop.pdf")
print("loop figure redrawn")

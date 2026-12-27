"""Draw the two diagrams used in the report (run from the repo root)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams["font.family"] = ["Calibri", "DejaVu Sans"]


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set(xlim=(0, w), ylim=(0, h))
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor="white", edgecolor="black", linewidth=1))
    ax.text(x, y, text, ha="center", va="center", fontsize=11, linespacing=1.25)


def arrow(ax, start, end):
    ax.annotate("", end, start, arrowprops=dict(arrowstyle="->", color="black", lw=1, shrinkA=0, shrinkB=0))


def save(fig, name):
    fig.savefig(f"report_figures/{name}", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# 1. the whole project
fig, ax = canvas(6, 4.7)
box(ax, 3, 4.45, 2.0, 0.36, "LABR reviews")
box(ax, 3, 3.8, 2.0, 0.36, "Text cleaning")
box(ax, 3, 3.15, 2.6, 0.36, "Train / validation / test split")
box(ax, 1.4, 2.35, 2.0, 0.36, "TF-IDF / Bag of Words")
box(ax, 4.6, 2.35, 2.0, 0.36, "BERT tokenizer")
box(ax, 1.4, 1.45, 2.5, 0.72, "NB, CNB, LR, Ordinal LR,\nSVM, Decision Tree, XGBoost")
box(ax, 4.6, 1.45, 2.0, 0.72, "AraBERT, MARBERT\n(fine-tuning)")
box(ax, 3, 0.25, 3.4, 0.5, "Evaluation on the test set\n(F1, accuracy, confusion matrix)")
arrow(ax, (3, 4.27), (3, 3.98))
arrow(ax, (3, 3.62), (3, 3.33))
arrow(ax, (2.6, 2.97), (1.6, 2.53))
arrow(ax, (3.4, 2.97), (4.4, 2.53))
arrow(ax, (1.4, 2.17), (1.4, 1.81))
arrow(ax, (4.6, 2.17), (4.6, 1.81))
arrow(ax, (1.6, 1.09), (2.5, 0.5))
arrow(ax, (4.4, 1.09), (3.5, 0.5))
ax.set_ylim(-0.05, 4.7)
save(fig, "diagram_pipeline.png")

# 2. the Phase 2 data split
fig, ax = canvas(6.4, 3.0)
box(ax, 1.9, 2.7, 1.9, 0.5, "Official training set\n50,606")
box(ax, 5.1, 2.7, 1.9, 0.5, "Official test set\n12,651")
box(ax, 1.9, 1.55, 1.9, 0.5, "After cleaning\n49,031")
box(ax, 5.1, 1.55, 1.9, 0.5, "Test without overlaps\n11,363")
box(ax, 0.9, 0.35, 1.5, 0.5, "Training\n39,224")
box(ax, 2.9, 0.35, 1.5, 0.5, "Validation\n9,807")
arrow(ax, (1.9, 2.45), (1.9, 1.8))
arrow(ax, (5.1, 2.45), (5.1, 1.8))
arrow(ax, (1.6, 1.3), (1.0, 0.6))
arrow(ax, (2.2, 1.3), (2.8, 0.6))
ax.text(1.98, 2.12, "duplicates removed", fontsize=9.5, va="center")
ax.text(5.18, 2.12, "1,288 left out", fontsize=9.5, va="center")
save(fig, "diagram_split.png")

"""Draw the report figures from the team's saved results (run from the repo root).

Reads the committed files of the current branch. Nothing is retrained: every
Phase 2 test score is recomputed from the saved predictions.
"""
import io
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

OUT, BRANCH, R = Path("report_figures"), "HEAD", [1, 2, 3, 4, 5]
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
CMAP = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.edgecolor": "#c2c2c2", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11, "axes.titlelocation": "left"})


def read(path, **kw):
    raw = subprocess.run(["git", "show", f"{BRANCH}:{path}"], capture_output=True, check=True).stdout
    return pd.read_csv(io.BytesIO(raw), **kw)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def hbars(ax, names, values, title, xmax):
    bars = ax.barh(names, values, height=0.6, color=BLUE)
    ax.bar_label(bars, fmt="%.1f", padding=3, color=INK, fontsize=9)
    ax.set(xlim=(0, xmax), title=title)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(length=0)


# ---- Phase 2 scores, recomputed from predictions
P2 = "phase2/"
lr = read(P2 + "member2_results/logistic_regression_predictions.csv")
olr = read(P2 + "member2_advanced_results/advanced_logistic_regression_predictions.csv")
svm = read(P2 + "member3_results/linear_svm_predictions.csv")
m4 = read(P2 + "member4_results/member4_predictions.csv")
mar = read(P2 + "member1_marbert_results/marbert_weighted_predictions.csv")
nb = read(P2 + "member1_results/naive_bayes_predictions.csv")
ara = read(P2 + "member5_results/test_predictions.csv").rename(columns={"arabert_prediction": "prediction"})
cnb = read(P2 + "member5_results/cnb_predictions.csv")
preds = {
    "AraBERT": ara.assign(split="test"),
    "Complement Naive Bayes": cnb,
    "MARBERT": mar,
    "Naive Bayes": nb[nb.variant == "uniform"],
    "Ordinal Logistic Regression": olr,
    "Linear SVM (TF-IDF)": svm[(svm.representation == "tfidf") & (svm.variant == "balanced")],
    "Logistic Regression": lr[lr.variant == "balanced"],
    "Linear SVM (BoW)": svm[(svm.representation == "bow") & (svm.variant == "balanced")],
    "XGBoost": m4[m4.model == "XGBoost"],
    "Decision Tree": m4[m4.model == "Decision Tree"],
}
preds = {k: v[v.split == "test"] for k, v in preds.items()}
rows = []
for name, d in preds.items():
    assert len(d) == 12651
    f = f1_score(d.rating, d.prediction, labels=R, average=None)
    rows.append({"model": name, "accuracy": accuracy_score(d.rating, d.prediction), "macro_f1": f.mean(),
                 "weighted_f1": f1_score(d.rating, d.prediction, average="weighted"),
                 **{f"f1_rating_{r}": v for r, v in zip(R, f)}})
p2 = pd.DataFrame(rows).sort_values("macro_f1", ascending=False, ignore_index=True)
scores = p2
scores.to_csv(OUT / "phase2_test_scores.csv", index=False)

# precision, recall and F1 of every rating
per_class = []
for name in p2.model:
    parts = precision_recall_fscore_support(preds[name].rating, preds[name].prediction, labels=R)
    per_class += [{"model": name, "rating": r, "precision": a, "recall": b, "f1": c, "reviews": n} for r, a, b, c, n in zip(R, *parts)]
pd.DataFrame(per_class).to_csv(OUT / "phase2_per_class.csv", index=False)

# paired bootstrap over the test reviews: 95% interval of the Macro-F1 difference
rng, truth = np.random.default_rng(42), ara.rating.to_numpy()
aligned = {k: d.set_index("row_index").prediction.loc[ara.row_index].to_numpy() for k, d in preds.items()}


def macro(p, i):
    cm = np.bincount((truth[i] - 1) * 5 + p[i] - 1, minlength=25).reshape(5, 5)
    return (2 * np.diag(cm) / (cm.sum(0) + cm.sum(1))).mean()


draws, everything, boot = [rng.integers(0, len(truth), len(truth)) for _ in range(2000)], np.arange(len(truth)), []
for a, b in (("AraBERT", "MARBERT"), ("AraBERT", "Ordinal Logistic Regression"), ("MARBERT", "Ordinal Logistic Regression")):
    lo, hi = np.percentile([macro(aligned[a], i) - macro(aligned[b], i) for i in draws], [2.5, 97.5])
    boot.append({"model_a": a, "model_b": b, "macro_f1_difference": macro(aligned[a], everything) - macro(aligned[b], everything),
                 "ci_low": lo, "ci_high": hi, "resamples": 2000, "seed": 42})
pd.DataFrame(boot).to_csv(OUT / "phase2_bootstrap.csv", index=False)

# 1. rating distribution
train = read(P2 + "shared_data/train.tsv.gz", sep="\t", compression="gzip", keep_default_na=False, usecols=["rating"])
n = train.rating.value_counts().sort_index()
fig, ax = plt.subplots(figsize=(6, 3.5))
bars = ax.bar(n.index, n.values, width=0.6, color=BLUE)
ax.bar_label(bars, [f"{v:,}\n({v / n.sum():.1%})" for v in n], padding=3, color=INK, fontsize=9)
ax.set(xlabel="Star rating", title=f"Training reviews per rating (n = {n.sum():,})", ylim=(0, n.max() * 1.2))
ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.tick_params(length=0)
save(fig, "fig1_rating_distribution.png")

# 2. Phase 1 models
p1 = read("team_results/all_model_results.csv")
p1 = p1[p1.split == "test"].copy()
p1["name"] = [f"{m} ({f})" if "SVM" in m else m for m, f in zip(p1.model, p1.features)]
p1 = p1.sort_values("macro_f1")
fig, ax = plt.subplots(figsize=(7, 3.6))
hbars(ax, p1.name, p1.macro_f1 * 100, "Phase 1 (two classes): Macro-F1 on the official test, %", 95)
save(fig, "fig2_phase1_models.png")

# 3. Phase 2 models
fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.3), sharey=True)
q = scores.iloc[::-1]
for ax, col, title in zip(axes, ("accuracy", "macro_f1", "weighted_f1"), ("Accuracy, %", "Macro-F1, %", "Weighted-F1, %")):
    hbars(ax, q.model, q[col] * 100, title, 60)
save(fig, "fig3_phase2_models.png")

# 4. F1 per rating
M = p2[[f"f1_rating_{r}" for r in R]].to_numpy() * 100
fig, ax = plt.subplots(figsize=(7, 4.8))
ax.imshow(M, cmap=CMAP, vmin=0, vmax=80, aspect="auto")
for i in range(M.shape[0]):
    for j in range(5):
        ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", color="white" if M[i, j] > 55 else INK)
ax.set_xticks(range(5), [f"{r} star" + "s" * (r > 1) for r in R]); ax.set_yticks(range(len(p2)), p2.model)
ax.set_title("Phase 2: F1 per rating on the official test, %")
ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
save(fig, "fig4_f1_per_rating.png")

# 5. confusion matrices: four models in the text, the other six in the appendix
def confusion_grid(names, rows, size, file):
    fig, axes = plt.subplots(rows, 2, figsize=size)
    for ax, name in zip(axes.ravel(), names):
        cm = confusion_matrix(preds[name].rating, preds[name].prediction, labels=R)
        pct = cm / cm.sum(1, keepdims=True) * 100
        ax.imshow(pct, cmap=CMAP, vmin=0, vmax=100)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{pct[i, j]:.0f}%\n{cm[i, j]:,}", ha="center", va="center", fontsize=8.5,
                        color="white" if pct[i, j] > 60 else INK)
        ax.set_xticks(range(5), R); ax.set_yticks(range(5), R)
        ax.set(title=name, xlabel="Predicted rating", ylabel="True rating")
        ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
    save(fig, file)


show = ["AraBERT", "MARBERT", "Ordinal Logistic Regression", "XGBoost"]
confusion_grid(show, 2, (9, 8.6), "fig5_confusion_matrices.png")
confusion_grid([m for m in p2.model if m not in show], 3, (9, 12.9), "fig7_confusion_other_models.png")

# Phase 1 confusion matrices
fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.6))
for ax, (_, q) in zip(axes.ravel(), p1.iloc[::-1].iterrows()):
    cm = np.array([[q.tn, q.fp], [q.fn, q.tp]]).astype(int) if q.tn + q.fp == q.support_negative else np.array([[q.tp, q.fn], [q.fp, q.tn]]).astype(int)
    assert cm[0].sum() == q.support_negative and cm[1].sum() == q.support_positive
    pct = cm / cm.sum(1, keepdims=True) * 100
    ax.imshow(pct, cmap=CMAP, vmin=0, vmax=100)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{pct[i, j]:.0f}%\n{cm[i, j]:,}", ha="center", va="center", fontsize=9.5,
                    color="white" if pct[i, j] > 60 else INK)
    ax.set_xticks([0, 1], ["Neg.", "Pos."]); ax.set_yticks([0, 1], ["Neg.", "Pos."])
    ax.set_title(q["name"].replace("Multinomial Naive", "Naive"), fontsize=10); ax.set(xlabel="Predicted", ylabel="True")
    ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
save(fig, "fig8_phase1_confusion.png")

# 6. comparison with Aly & Atiya (2013), Tables 3 and 4, best unbalanced SVM
s = p1[p1.name == "Linear SVM (TF-IDF)"].iloc[0]
w1 = (s.f1_negative * s.support_negative + s.f1_positive * s.support_positive) / s.n
best = p2[p2.model == "MARBERT"].iloc[0]  # best Macro-F1 on validation
panels = [("Phase 1: two classes", (91.0, 90.1), (s.accuracy * 100, w1 * 100), "Linear SVM (TF-IDF)"),
          ("Phase 2: five classes", (50.3, 49.1), (best.accuracy * 100, best.weighted_f1 * 100), best.model)]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
for ax, (title, paper, ours, model) in zip(axes, panels):
    x = np.arange(2)
    for off, vals, c, lab in ((-0.18, paper, BLUE, "Aly & Atiya (2013), SVM"), (0.18, ours, ORANGE, "Our best model")):
        b = ax.bar(x + off, vals, width=0.33, color=c, label=lab)
        ax.bar_label(b, fmt="%.1f", padding=3, color=INK, fontsize=9)
    ax.set_xticks(x, ["Accuracy", "Weighted-F1"]); ax.set_yticks([]); ax.set_ylim(0, 105)
    ax.set_title(f"{title}, %\nOurs: {model}"); ax.spines["left"].set_visible(False); ax.tick_params(length=0)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.07))
save(fig, "fig6_paper_comparison.png")
print(p2.round(4).to_string()); print("phase 1 SVM", round(s.accuracy, 4), "weighted F1", round(w1, 4))

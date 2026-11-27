"""Shared evaluation code for the LABR sentiment comparison (Member 4).

Every member scores their model with the same functions so the numbers in the
final comparison table are computed identically.

Labels: 0 = negative (1-2 stars, minority class), 1 = positive (4-5 stars).

Quick use
---------
    from labr_evaluation import evaluate, print_report, plot_confusion_matrix

    result = evaluate(y_test, y_pred, model="Linear SVM", split="test")
    print_report(result)
    plot_confusion_matrix(y_test, y_pred, title="Linear SVM - official test")

Metrics returned by ``evaluate``
--------------------------------
- accuracy
- macro_f1, macro_precision, macro_recall   (unweighted mean over both classes;
  macro_f1 is the main selection metric because the data is imbalanced)
- f1_negative, precision_negative, recall_negative, support_negative
- f1_positive, precision_positive, recall_positive, support_positive
- tn, fp, fn, tp   (confusion-matrix counts, with "positive" = label 1)
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

LABELS = (0, 1)
CLASS_NAMES = ("negative", "positive")

METRIC_COLUMNS = [
    "accuracy",
    "macro_f1",
    "macro_precision",
    "macro_recall",
    "f1_negative",
    "precision_negative",
    "recall_negative",
    "f1_positive",
    "precision_positive",
    "recall_positive",
]


def _as_label_array(values, name: str) -> np.ndarray:
    arr = np.asarray(values).ravel()
    unexpected = set(np.unique(arr).tolist()) - set(LABELS)
    if unexpected:
        raise ValueError(
            f"{name} contains labels {sorted(unexpected)}; expected only {list(LABELS)} "
            "(0 = negative, 1 = positive)."
        )
    return arr.astype(int)


def evaluate(
    y_true,
    y_pred,
    model: str = "model",
    split: str = "test",
    features: str | None = None,
) -> dict:
    """Compute every shared metric for one model on one split.

    Parameters
    ----------
    y_true, y_pred : array-like of 0/1 labels, same length and row order.
    model : name shown in the comparison table, e.g. "Decision Tree".
    split : "validation", "test", or "test_no_overlap".
    features : optional feature-set name, e.g. "TF-IDF" or "BoW".
    """
    y_true = _as_label_array(y_true, "y_true")
    y_pred = _as_label_array(y_pred, "y_pred")
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true has {len(y_true)} rows but y_pred has {len(y_pred)}.")

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(LABELS), zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=list(LABELS)).ravel()

    result = {
        "model": model,
        "features": features,
        "split": split,
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1.mean()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
    }
    for i, name in enumerate(CLASS_NAMES):
        result[f"f1_{name}"] = float(f1[i])
        result[f"precision_{name}"] = float(precision[i])
        result[f"recall_{name}"] = float(recall[i])
        result[f"support_{name}"] = int(support[i])
    result.update(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
    return result


def print_report(result: dict, y_true=None, y_pred=None) -> None:
    """Print one result as a readable summary.

    Pass y_true and y_pred as well to also print sklearn's classification report.
    """
    header = f"{result['model']}"
    if result.get("features"):
        header += f" [{result['features']}]"
    header += f" - {result['split']} (n={result['n']:,})"
    print(header)
    print("-" * len(header))
    print(f"Accuracy         {result['accuracy']:.4f}")
    print(f"Macro F1         {result['macro_f1']:.4f}")
    print(f"Macro precision  {result['macro_precision']:.4f}")
    print(f"Macro recall     {result['macro_recall']:.4f}")
    print()
    print(f"{'class':<10}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>10}")
    for name in CLASS_NAMES:
        print(
            f"{name:<10}{result[f'precision_{name}']:>10.4f}"
            f"{result[f'recall_{name}']:>10.4f}{result[f'f1_{name}']:>10.4f}"
            f"{result[f'support_{name}']:>10,}"
        )
    if y_true is not None and y_pred is not None:
        print()
        print(
            classification_report(
                y_true, y_pred, labels=list(LABELS), target_names=list(CLASS_NAMES),
                digits=4, zero_division=0,
            )
        )


def plot_confusion_matrix(
    y_true,
    y_pred,
    title: str = "Confusion matrix",
    normalize: bool = False,
    save_path: str | Path | None = None,
    ax=None,
):
    """Plot a 2x2 confusion matrix (rows = true class, columns = predicted).

    normalize=True shows each row as a fraction of that true class, which makes
    errors on the small negative class easier to see. Cells always show counts;
    when normalized they also show the row percentage.
    """
    import matplotlib.pyplot as plt

    y_true = _as_label_array(y_true, "y_true")
    y_pred = _as_label_array(y_pred, "y_pred")
    counts = confusion_matrix(y_true, y_pred, labels=list(LABELS))
    row_totals = counts.sum(axis=1, keepdims=True)
    rates = np.divide(counts, row_totals, out=np.zeros_like(counts, dtype=float), where=row_totals > 0)
    shown = rates if normalize else counts

    if ax is None:
        fig, ax = plt.subplots(figsize=(4.5, 4))
    else:
        fig = ax.figure

    im = ax.imshow(shown, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(LABELS)), labels=CLASS_NAMES)
    ax.set_yticks(range(len(LABELS)), labels=CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)

    threshold = shown.max() / 2 if shown.max() > 0 else 0.5
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            text = f"{counts[i, j]:,}"
            if normalize:
                text += f"\n{rates[i, j]:.1%}"
            ax.text(
                j, i, text, ha="center", va="center",
                color="white" if shown[i, j] > threshold else "black",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig, ax


def subset_by_row_index(row_index, y_true, y_pred, keep_row_index: Iterable[int]):
    """Keep only the rows whose source row_index is in keep_row_index.

    Use it to score official-test predictions on the no-overlap test subset
    (shared_splits/test_no_text_overlap.csv) without re-running the model.
    """
    row_index = np.asarray(row_index).ravel()
    mask = np.isin(row_index, np.asarray(list(keep_row_index)))
    return np.asarray(y_true).ravel()[mask], np.asarray(y_pred).ravel()[mask]


def results_table(results: Sequence[dict], sort_by: str = "macro_f1") -> pd.DataFrame:
    """Combine evaluate() results into one table (for Member 5's comparison)."""
    df = pd.DataFrame(list(results))
    front = ["model", "features", "split", "n"]
    rest = [c for c in df.columns if c not in front]
    df = df[[c for c in front if c in df.columns] + rest]
    if sort_by in df.columns:
        df = df.sort_values(["split", sort_by], ascending=[True, False], ignore_index=True)
    return df


def save_results(results: Sequence[dict] | dict, path: str | Path) -> pd.DataFrame:
    """Append results to a CSV so each member's notebook adds its own rows.

    Rows with the same model, features and split are replaced, so rerunning a
    notebook doesn't create duplicates.
    """
    if isinstance(results, dict):
        results = [results]
    path = Path(path)
    new = pd.DataFrame(list(results))
    if path.exists():
        old = pd.read_csv(path)
        key = ["model", "features", "split"]
        merged = pd.concat([old, new], ignore_index=True)
        merged["features"] = merged["features"].fillna("")
        merged = merged.drop_duplicates(subset=key, keep="last")
        merged["features"] = merged["features"].replace("", None)
    else:
        merged = new
    path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(path, index=False)
    return merged

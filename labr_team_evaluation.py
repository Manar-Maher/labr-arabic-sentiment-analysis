"""Strict, prediction-only integration of the five members' saved results.

No estimators or vectorizers are loaded or fitted here. Metric definitions remain
in Member 4's labr_evaluation.py; this module validates the comparison contract.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from labr_evaluation import evaluate, plot_confusion_matrix, results_table

SPLITS = ("validation", "test", "test_no_text_overlap")
ALL_SPLITS = ("train", *SPLITS)
CONFIGURATIONS = (
    dict(member=1, model="Multinomial Naive Bayes", features="TF-IDF",
         configuration="Multinomial NB", path="member1_results/naive_bayes_predictions.csv", pred_col="pred_tfidf"),
    dict(member=2, model="Logistic Regression", features="TF-IDF",
         configuration="Logistic Regression", path="member2_results/logistic_regression_predictions.csv", pred_col="pred_tfidf"),
    dict(member=3, model="Linear SVM", features="TF-IDF",
         configuration="Linear SVM (TF-IDF)", path="member3_results/linear_svm_predictions.csv", pred_col="pred_tfidf"),
    dict(member=3, model="Linear SVM", features="BoW",
         configuration="Linear SVM (BoW)", path="member3_results/linear_svm_predictions.csv", pred_col="pred_bow"),
    dict(member=4, model="Decision Tree", features="TF-IDF",
         configuration="Decision Tree", path="member4_results/member4_predictions.csv", pred_col="pred_dt"),
    dict(member=4, model="XGBoost", features="TF-IDF",
         configuration="XGBoost", path="member4_results/member4_predictions.csv", pred_col="pred_xgb"),
    dict(member=5, model="Random Forest", features="TF-IDF",
         configuration="Random Forest", path="Abdulla khaled results/random_forest_predictions.csv", pred_col="pred_tfidf"),
    dict(member=5, model="Complement Naive Bayes", features="TF-IDF",
         configuration="Complement NB", path="Abdulla khaled results/complement_nb_predictions.csv", pred_col="pred_tfidf"),
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def integer_values(series: pd.Series, name: str, *, binary: bool = False) -> np.ndarray:
    """Reject missing, fractional, infinite, negative or nonnumeric IDs/labels."""
    try:
        numeric = pd.to_numeric(series, errors="raise")
        values = numeric.to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}: numeric integer values required") from exc
    if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
        raise ValueError(f"{name}: finite integer values required")
    if (values < 0).any() or (values >= 2**63).any():
        raise ValueError(f"{name}: nonnegative int64 values required")
    if binary and not np.isin(values, (0, 1)).all():
        raise ValueError(f"{name}: binary labels 0/1 required")
    return numeric.to_numpy(dtype=np.int64)


def load_truth_and_splits(root: Path):
    """Use frozen membership, never regenerate folds or feature matrices."""
    sources = {}
    for source in ("preprocessed/labr_train.tsv.gz", "preprocessed/labr_test.tsv.gz"):
        frame = pd.read_csv(root / source, sep="\t", keep_default_na=False)
        if frame.columns.tolist() != ["row_index", "label", "text"]:
            raise ValueError(f"{source}: unexpected cleaned-data schema")
        frame["row_index"] = integer_values(frame["row_index"], f"{source} row_index")
        frame["label"] = integer_values(frame["label"], f"{source} label", binary=True)
        if frame["row_index"].duplicated().any() or frame["text"].str.strip().eq("").any():
            raise ValueError(f"{source}: duplicate IDs or blank text")
        sources[source] = frame.set_index("row_index")
    combined = pd.concat(sources.values())
    if not combined.index.is_unique:
        raise ValueError("Cleaned training pool and official test share row IDs")

    membership = pd.read_csv(root / "shared_splits/split_membership.csv", keep_default_na=False)
    if membership.columns.tolist() != ["source_dataset", "row_index", "split", "split_position"]:
        raise ValueError("Unexpected frozen-membership schema")
    if set(membership["split"]) != set(ALL_SPLITS):
        raise ValueError("Frozen membership must contain exactly all four splits")
    for col in ("row_index", "split_position"):
        membership[col] = integer_values(membership[col], f"membership {col}")
    if membership.duplicated(["split", "row_index"]).any():
        raise ValueError("Duplicate frozen split/row IDs")
    split_rows = {}
    summary = json.loads((root / "shared_splits/split_summary.json").read_text(encoding="utf-8"))
    for split in ALL_SPLITS:
        rows = membership.loc[membership["split"].eq(split)].sort_values("split_position")
        source = "preprocessed/labr_train.tsv.gz" if split in ("train", "validation") else "preprocessed/labr_test.tsv.gz"
        ids = rows["row_index"].to_numpy()
        if not rows["source_dataset"].eq(source).all():
            raise ValueError(f"{split}: wrong source dataset")
        if not np.array_equal(rows["split_position"], np.arange(len(rows))):
            raise ValueError(f"{split}: noncontiguous or duplicate positions")
        if not np.isin(ids, sources[source].index).all():
            raise ValueError(f"{split}: unknown source row ID")
        expected = summary["datasets"][split]
        labels = combined.loc[ids, "label"].to_numpy()
        if len(ids) != expected["rows"] or any(int((labels == c).sum()) != expected["labels"][str(c)]["count"] for c in (0, 1)):
            raise ValueError(f"{split}: counts differ from the frozen split summary")
        split_rows[split] = ids

    pool = sources["preprocessed/labr_train.tsv.gz"]
    official = sources["preprocessed/labr_test.tsv.gz"]
    train, validation = set(split_rows["train"]), set(split_rows["validation"])
    if train & validation or train | validation != set(pool.index):
        raise ValueError("Train/validation must partition the cleaned pool")
    if set(pool.loc[split_rows["train"], "text"]) & set(pool.loc[split_rows["validation"], "text"]):
        raise ValueError("Train/validation share identical cleaned text")
    if not np.array_equal(split_rows["test"], official.index.to_numpy()):
        raise ValueError("Official test membership or order changed")
    expected_secondary = official.index[~official["text"].isin(pool["text"])].to_numpy()
    if not np.array_equal(split_rows["test_no_text_overlap"], expected_secondary):
        raise ValueError("Secondary test must exclude text matches to the full training pool")
    return combined["label"], split_rows


def validate_predictions(frame: pd.DataFrame, split_rows: dict, truth: pd.Series,
                         pred_col: str, name: str = "predictions") -> dict:
    """Fail closed; every configuration must cover every agreed sample once."""
    required = {"row_index", "split", "label", pred_col}
    if not frame.columns.is_unique or not required.issubset(frame.columns):
        raise ValueError(f"{name}: required schema is {sorted(required)}")
    if set(frame["split"]) != set(SPLITS):
        raise ValueError(f"{name}: require exactly all three evaluation splits")
    frame = frame.copy()
    frame["row_index"] = integer_values(frame["row_index"], f"{name} row_index")
    frame["label"] = integer_values(frame["label"], f"{name} label", binary=True)
    frame[pred_col] = integer_values(frame[pred_col], f"{name} {pred_col}", binary=True)
    if frame.duplicated(["split", "row_index"]).any():
        raise ValueError(f"{name}: duplicate split/row IDs")
    for col in (c for c in frame if c.startswith("proba_")):
        values = pd.to_numeric(frame[col], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
            raise ValueError(f"{name}: invalid probability column {col}")
    predictions = {}
    for split in SPLITS:
        part = frame.loc[frame["split"].eq(split)].set_index("row_index")
        expected = split_rows[split]
        if len(part) != len(expected) or set(part.index) != set(expected):
            raise ValueError(f"{name} {split}: membership differs from frozen rows")
        part = part.loc[expected]
        if not np.array_equal(part["label"].to_numpy(), truth.loc[expected].to_numpy()):
            raise ValueError(f"{name} {split}: label mismatch")
        predictions[split] = part[pred_col].to_numpy()
    test_prediction = pd.Series(predictions["test"], index=split_rows["test"])
    if not np.array_equal(test_prediction.loc[split_rows["test_no_text_overlap"]], predictions["test_no_text_overlap"]):
        raise ValueError(f"{name}: secondary predictions differ from official-test predictions")
    return predictions


def load_predictions(root: Path, split_rows: dict, truth: pd.Series):
    if len(CONFIGURATIONS) != 8 or len({s["model"] for s in CONFIGURATIONS}) != 7:
        raise ValueError("Registry must contain eight configurations and seven model families")
    cache, available, status = {}, [], []
    for spec in CONFIGURATIONS:
        path = root / spec["path"]
        if not path.is_file():
            raise FileNotFoundError(f"Required predictions are missing: {spec['path']}")
        if path not in cache:
            cache[path] = pd.read_csv(path, keep_default_na=False)
        predictions = validate_predictions(cache[path], split_rows, truth, spec["pred_col"], spec["configuration"])
        available.append(dict(spec, preds=predictions))
        status.append(dict(member=spec["member"], configuration=spec["configuration"],
                           path=spec["path"], prediction_column=spec["pred_col"],
                           status="passed", sha256=file_sha256(path),
                           **{f"rows_{s}": len(predictions[s]) for s in SPLITS}))
    return available, pd.DataFrame(status)


def score_predictions(available, split_rows: dict, truth: pd.Series) -> pd.DataFrame:
    results = []
    for spec in available:
        for split in SPLITS:
            result = evaluate(truth.loc[split_rows[split]].to_numpy(), spec["preds"][split],
                              model=spec["model"], split=split, features=spec["features"])
            result.update(member=spec["member"], configuration=spec["configuration"])
            results.append(result)
    table = results_table(results)
    if len(table) != 24 or table.duplicated(["configuration", "split"]).any():
        raise ValueError("Expected exactly 24 distinct configuration/split results")
    return table


def comparison_tables(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    keys = ["member", "configuration", "model", "features"]
    metrics = ["macro_f1", "accuracy", "precision_negative", "recall_negative", "f1_negative"]
    wide = table.pivot(index=keys, columns="split", values=metrics)
    outputs = {}
    for name, a, b in (("validation_vs_test", "validation", "test"),
                       ("official_vs_no_text_overlap", "test", "test_no_text_overlap")):
        frame = pd.DataFrame(index=wide.index)
        for metric in metrics:
            frame[f"{a}_{metric}"] = wide[(metric, a)]
            frame[f"{b}_{metric}"] = wide[(metric, b)]
            frame[f"{b}_minus_{a}_{metric}"] = wide[(metric, b)] - wide[(metric, a)]
        outputs[name] = frame.reset_index().sort_values("test_macro_f1", ascending=False, ignore_index=True)
    outputs["negative_class_results"] = table[keys + ["split", "n", "precision_negative", "recall_negative", "f1_negative"]].copy()
    return outputs


def macro_f1_counts(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    scores = []
    for label in (0, 1):
        tp = ((p == label) & (y == label)).sum(axis=1)
        fp = ((p == label) & (y != label)).sum(axis=1)
        fn = ((p != label) & (y == label)).sum(axis=1)
        denominator = 2 * tp + fp + fn
        scores.append(np.divide(2 * tp, denominator, out=np.zeros_like(tp, dtype=float), where=denominator > 0))
    return (scores[0] + scores[1]) / 2


def bootstrap_comparisons(available, y_test: np.ndarray, *, resamples: int = 2000, seed: int = 42):
    """Shared row resamples support paired differences, not CI-overlap tests.

    These exploratory intervals are not adjusted for multiple comparisons and
    assume independent test rows despite known repeated/related reviews.
    """
    if resamples < 2 or len(y_test) == 0:
        raise ValueError("Bootstrap requires at least two resamples and nonempty labels")
    rng = np.random.default_rng(seed)
    bootstrap = np.empty((len(available), resamples))
    for start in range(0, resamples, 100):
        stop = min(start + 100, resamples)
        indices = rng.integers(0, len(y_test), size=(stop - start, len(y_test)))
        y = y_test[indices]
        for i, spec in enumerate(available):
            bootstrap[i, start:stop] = macro_f1_counts(y, spec["preds"]["test"][indices])
    observed = [float(macro_f1_counts(y_test[None], spec["preds"]["test"][None])[0]) for spec in available]
    intervals = pd.DataFrame([
        dict(configuration=spec["configuration"], macro_f1=observed[i],
             ci_low=float(np.percentile(bootstrap[i], 2.5)), ci_high=float(np.percentile(bootstrap[i], 97.5)),
             resamples=resamples, seed=seed)
        for i, spec in enumerate(available)
    ]).sort_values("macro_f1", ascending=False, ignore_index=True)
    differences = pd.DataFrame([
        dict(configuration_a=available[a]["configuration"], configuration_b=available[b]["configuration"],
             macro_f1_a_minus_b=observed[a] - observed[b],
             ci_low=float(np.percentile(bootstrap[a] - bootstrap[b], 2.5)),
             ci_high=float(np.percentile(bootstrap[a] - bootstrap[b], 97.5)),
             resamples=resamples, seed=seed)
        for a, b in combinations(range(len(available)), 2)
    ])
    return intervals, differences


def plot_comparisons(table, available, split_rows, truth, intervals, directory: Path):
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    figures = {}
    order = table.loc[table["split"].eq("test")].sort_values("macro_f1")["configuration"].tolist()
    colors = ("#577590", "#277b68", "#bb8054")

    def save(name, fig):
        fig.tight_layout()
        fig.savefig(directory / f"{name}.png", dpi=150, bbox_inches="tight")
        figures[name] = fig

    for metric, title in (("accuracy", "Accuracy"), ("macro_f1", "Macro F1 (primary metric)")):
        fig, ax = plt.subplots(figsize=(11, 6))
        positions = np.arange(len(order))
        for i, split in enumerate(SPLITS):
            values = table.loc[table["split"].eq(split)].set_index("configuration").loc[order, metric]
            bars = ax.barh(positions + (i - 1) * 0.24, values, height=0.23, color=colors[i], label=split)
            ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=7)
        ax.set_yticks(positions, order)
        ax.set_xlim(0, 1.08)
        ax.set_xlabel(title)
        ax.set_title(f"{title} on identical evaluation rows")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(axis="x", alpha=0.2)
        save(f"{metric}_comparison_all_splits", fig)

    fig, axes = plt.subplots(1, 3, figsize=(17, 6), sharey=True)
    for ax, metric, label in zip(axes, ("precision_negative", "recall_negative", "f1_negative"), ("Negative precision", "Negative recall", "Negative F1")):
        values = table.loc[table["split"].eq("test")].set_index("configuration").loc[order, metric]
        bars = ax.barh(order, values, color=colors[1])
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
        ax.set_xlim(0, 1.06)
        ax.set_title(label)
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle("Minority negative class on the official test (label 0)")
    save("negative_class_comparison_test", fig)

    for split in SPLITS:
        fig, axes = plt.subplots(3, 3, figsize=(15, 13), squeeze=False)
        y = truth.loc[split_rows[split]].to_numpy()
        by_name = {spec["configuration"]: spec for spec in available}
        for ax, name in zip(axes.ravel(), reversed(order)):
            plot_confusion_matrix(y, by_name[name]["preds"][split], title=name, normalize=True, ax=ax)
        axes.ravel()[-1].axis("off")
        fig.suptitle(f"{split}: counts and row percentages; labels negative / positive")
        save(f"confusion_matrices_{split}", fig)

    for name, a, b, title in (("validation_vs_test_macro_f1", "validation", "test", "Validation versus official test"),
                              ("official_vs_no_text_overlap_macro_f1", "test", "test_no_text_overlap", "Official versus no-text-overlap test")):
        pivot = table.pivot(index="configuration", columns="split", values="macro_f1").loc[order]
        fig, ax = plt.subplots(figsize=(11, 6))
        positions = np.arange(len(order))
        ax.hlines(positions, pivot[a], pivot[b], color="#b3b3b3")
        ax.scatter(pivot[a], positions, label=a, color=colors[0], marker="o", s=50)
        ax.scatter(pivot[b], positions, label=b, color=colors[1], marker="s", s=40)
        ax.set_yticks(positions, order)
        ax.set_xlim(0.6, 0.86)
        ax.set_xlabel("Macro F1")
        ax.set_title(title)
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(axis="x", alpha=0.2)
        save(name, fig)

    ci = intervals.set_index("configuration").loc[order]
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.errorbar(ci["macro_f1"], order, xerr=[ci["macro_f1"] - ci["ci_low"], ci["ci_high"] - ci["macro_f1"]], fmt="o", capsize=4, color=colors[1])
    ax.set_xlabel("Official-test Macro F1 (descriptive 95% row-bootstrap interval)")
    ax.set_title("Individual intervals do not test paired model differences")
    ax.grid(axis="x", alpha=0.2)
    save("macro_f1_ci_test", fig)
    return figures

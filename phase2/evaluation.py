"""Five-rating metrics, row-index alignment, and validation-only comparison.

Core scores reuse labr_phase2.evaluate_ratings. Phase 1 binary evaluators and
teammate notebook evaluators remain untouched.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from .labr_phase2 import RATINGS, _rating_array, evaluate_ratings
from .preprocessing import SHARED_DATA, load_shared_data, membership_fingerprint


def evaluate(y_true, y_pred):
    """Core approved metrics plus per-class precision, recall, F1 and support."""
    result = evaluate_ratings(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=RATINGS, average=None, zero_division=0)
    result["per_class"] = {
        str(rating): {"precision": float(precision[i]), "recall": float(recall[i]),
                      "f1": float(f1[i]), "support": int(support[i])}
        for i, rating in enumerate(RATINGS)
    }
    return result


def align_predictions(frame, predictions, *, prediction_column="prediction"):
    """Align a row_index/prediction DataFrame; reject missing/extra/duplicate IDs.

    A reordered prediction table is safe. An unindexed array is deliberately
    insufficient evidence of prediction alignment.
    """
    if (not isinstance(predictions, pd.DataFrame) or not predictions.columns.is_unique
            or not {"row_index", prediction_column}.issubset(predictions.columns)):
        raise ValueError("Predictions require unique row_index and prediction columns")
    for values in (frame["row_index"], predictions["row_index"]):
        if (not pd.api.types.is_integer_dtype(values) or values.isna().any()
                or values.lt(0).any() or not values.is_unique):
            raise ValueError("Row indices must be unique nonnegative integers")
    if set(frame["row_index"]) != set(predictions["row_index"]):
        raise ValueError("Prediction membership differs from the requested split")
    aligned = predictions.set_index("row_index").loc[frame["row_index"], prediction_column].to_numpy()
    return _rating_array(aligned, "aligned predictions")


def evaluate_predictions(frame, predictions, *, model, split, features=None):
    """Score indexed predictions against supplied truth without positional guessing."""
    if split not in ("validation", "test", "diagnostic_test"):
        raise ValueError("Evaluation split must be validation, test or diagnostic_test")
    predicted = align_predictions(frame, predictions)
    return {"model": model, "split": split, "features": features,
            "ordered_row_index_sha256": membership_fingerprint(frame["row_index"]),
            **evaluate(frame["rating"].to_numpy(), predicted)}


def compare_models(predictions, *, data_folder=SHARED_DATA):
    """Rank model-name -> indexed predictions using frozen Validation Macro-F1 only.

    Does not accept precomputed scores or a test split as a selection option.
    All models must predict the complete identical frozen validation membership.
    """
    if not predictions:
        raise ValueError("Supply at least one model's validation prediction table")
    validation = load_shared_data(data_folder)["validation"]
    results = [evaluate_predictions(validation, values, model=name, split="validation")
               for name, values in predictions.items()]
    columns = ("model", "split", "n", "accuracy", "macro_f1", "weighted_f1", "ordered_row_index_sha256")
    return pd.DataFrame([{key: row[key] for key in columns} for row in results]).sort_values(
        "macro_f1", ascending=False, kind="stable", ignore_index=True)


def evaluate_test(predictions, *, model, features=None, data_folder=SHARED_DATA):
    """Descriptive official and diagnostic test scores from one official prediction set.

    Never feeds test scores to compare_models. Diagnostic predictions are
    exactly the ordered eligible subset of the same official predictions.
    """
    test = load_shared_data(data_folder)["test"]
    official = evaluate_predictions(test, predictions, model=model, split="test", features=features)
    diagnostic = test.loc[test["diagnostic_eligible"]]
    subset = predictions.loc[predictions["row_index"].isin(diagnostic["row_index"])]
    secondary = evaluate_predictions(diagnostic, subset, model=model,
                                     split="diagnostic_test", features=features)
    return {"test": official, "diagnostic_test": secondary}

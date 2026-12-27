"""Additive integration checks; only tiny synthetic classifiers are fitted.

From the repository root:
    python -B -m unittest discover -s phase2 -v
    python -B -m unittest discover -s tests -v
"""
import ast
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import clone
from sklearn.utils.class_weight import compute_sample_weight

from phase2 import evaluation, features, labr_phase2, models, preprocessing


def tiny_frames():
    frames = {}
    for i, (split, count) in enumerate((("train", 20), ("validation", 5), ("test", 5))):
        frame = pd.DataFrame({
            "row_index": np.arange(100*i, 100*i+count, dtype=np.int64),
            "review_id": np.arange(100*i, 100*i+count, dtype=np.int64),
            "rating": np.tile(np.arange(1, 6, dtype=np.int64), count//5),
            "text": [f"common class{j % 5}" for j in range(count)],
        })
        frames[split] = frame
    frames["validation"]["text"] += " validation_only"
    frames["test"]["text"] += " test_only"
    frames["test"]["diagnostic_eligible"] = [True, False, True, True, False]
    return frames


def predictions(frame, values=None):
    return pd.DataFrame({"row_index": frame["row_index"].to_numpy(),
                         "prediction": frame["rating"].to_numpy() if values is None else values})


class PreprocessingIntegrationTests(unittest.TestCase):
    def test_public_functions_are_original_objects(self):
        for name in ("clean_arabic_text", "load_official_data", "prepare_data", "export_handoff",
                     "validate_handoff", "validate_splits", "review_groups", "membership_fingerprint"):
            self.assertIs(getattr(preprocessing, name), getattr(labr_phase2, name))

    def test_existing_top_level_import_remains_usable(self):
        import sys
        with patch.object(sys, "path", [str(preprocessing.ROOT/"phase2"), *sys.path]):
            import labr_phase2 as legacy
        for text in ("لا أنصح به!!!", "رائعة رائعة رائعة", "مؤلف مدرسة على"):
            self.assertEqual(legacy.clean_arabic_text(text), preprocessing.clean_arabic_text(text))
        self.assertEqual(legacy.evaluate_ratings([1, 3, 5], [2, 3, 5]),
                         labr_phase2.evaluate_ratings([1, 3, 5], [2, 3, 5]))

    def test_frozen_counts_classes_and_diagnostic_order(self):
        frames = preprocessing.load_shared_data()
        self.assertEqual({s: len(f) for s, f in frames.items()},
                         {"train": 39224, "validation": 9807, "test": 12651})
        for frame in frames.values():
            self.assertEqual(set(frame["rating"]), {1, 2, 3, 4, 5})
        self.assertEqual(int(frames["test"]["diagnostic_eligible"].sum()), 11363)
        manifest = preprocessing.verify_shared_data()
        selected = frames["test"].loc[frames["test"]["diagnostic_eligible"], "row_index"]
        self.assertEqual(preprocessing.membership_fingerprint(selected),
                         manifest["diagnostic"]["membership"]["ordered_row_index_sha256"])


class FeatureIntegrationTests(unittest.TestCase):
    def test_settings_match_existing_notebook_cell(self):
        notebook = json.loads((features.PHASE2/"member3_feature_extraction.ipynb").read_text(encoding="utf-8"))
        tree = ast.parse("".join(notebook["cells"][2]["source"]))
        assignment = next(n for n in tree.body if isinstance(n, ast.Assign)
                          and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "params")
        expected = {kw.arg: ast.literal_eval(kw.value) for kw in assignment.value.keywords}
        for representation in ("tfidf", "bow"):
            actual = features.make_vectorizer(representation).get_params()
            for key, value in expected.items():
                self.assertEqual(actual[key], value)
        self.assertTrue(features.make_vectorizer().sublinear_tf)
        with self.assertRaises(ValueError):
            features.make_vectorizer("character")

    def test_reproduction_fits_training_only_for_both_representations(self):
        frames = tiny_frames()
        with patch.object(features, "load_shared_data", return_value=frames):
            for representation in ("tfidf", "bow"):
                vectorizer, X = features.reproduce_features(representation)
                self.assertNotIn("validation_only", vectorizer.vocabulary_)
                self.assertNotIn("test_only", vectorizer.vocabulary_)
                self.assertEqual(X["train"].shape[0], 20)
                self.assertEqual(X["diagnostic_test"].shape[0], 3)
                self.assertTrue(all(sparse.issparse(m) for m in X.values()))
                self.assertEqual((X["validation"] != vectorizer.transform(frames["validation"]["text"])).nnz, 0)

    def test_feature_alignment_rejects_permutations_and_duplicates(self):
        frame = tiny_frames()["validation"]
        X = sparse.eye(5, format="csr")
        features.validate_feature_matrix(X, frame, frame["row_index"])
        for indices in (frame["row_index"][::-1], [100, 100, 102, 103, 104], [100., 101., 102., 103., 104.]):
            with self.assertRaises(ValueError):
                features.validate_feature_matrix(X, frame, indices)

    def test_feature_validation_rejects_dense_nonfinite_negative_and_wrong_width(self):
        frame = tiny_frames()["validation"]
        for matrix in (np.eye(5), sparse.csr_matrix(np.full((5, 2), -1.0)),
                       sparse.csr_matrix(np.full((5, 2), np.nan)), sparse.eye(4, format="csr")):
            with self.assertRaises(ValueError):
                features.validate_feature_matrix(matrix, frame, frame["row_index"])
        with self.assertRaises(ValueError):
            features.validate_feature_matrix(sparse.eye(5, format="csr"), frame, frame["row_index"], n_features=4)

    def test_existing_tfidf_and_bow_artifacts_are_aligned(self):
        for representation in ("tfidf", "bow"):
            X = features.load_features(representation)
            self.assertEqual({s: x.shape for s, x in X.items()}, {
                "train": (39224, 309510), "validation": (9807, 309510),
                "test": (12651, 309510), "diagnostic_test": (11363, 309510)})
            del X


class ModelIntegrationTests(unittest.TestCase):
    def test_all_eight_factories_are_unfitted_and_cloneable(self):
        self.assertEqual(len(models.MODEL_FEATURES), 8)
        for name in models.MODEL_FEATURES:
            model = models.make_model(name)
            self.assertFalse(hasattr(model, "classes_"))
            self.assertIsNot(model, clone(model))
        self.assertEqual(models.MODEL_FEATURES["linear_svm_bow"], "bow")
        with self.assertRaises(ValueError):
            models.make_model("binary_nb")

    def test_native_classifiers_fit_only_tiny_five_class_data(self):
        y = tiny_frames()["train"]["rating"].to_numpy()
        X = sparse.csr_matrix(np.eye(5)[y-1])
        for name in models.MODEL_FEATURES:
            if name == "xgboost":
                continue
            overrides = {"n_estimators": 3, "n_jobs": 1} if name == "random_forest" else {}
            model = models.fit_model(name, X, y, **overrides)
            np.testing.assert_array_equal(model.classes_, [1, 2, 3, 4, 5])
            self.assertTrue(np.isin(model.predict(X), [1, 2, 3, 4, 5]).all())

    def test_bow_svm_normalization_does_not_mutate_shared_counts(self):
        X = sparse.csr_matrix([[3, 4], [0, 2]])
        original = X.copy()
        normalizer = models.make_model("linear_svm_bow").steps[0][1]
        result = normalizer.transform(X)
        self.assertEqual((X != original).nnz, 0)
        np.testing.assert_allclose(np.asarray(result.multiply(result).sum(axis=1)).ravel(), [1, 1])

    def test_cnb_receives_training_only_balanced_sample_weights(self):
        y = np.array([1, 2, 3, 4, 5, 5], dtype=np.int64)
        estimator = SimpleNamespace(fit=unittest.mock.Mock())
        with patch.object(models, "make_model", return_value=estimator):
            models.fit_model("complement_nb", sparse.eye(6, format="csr"), y)
        np.testing.assert_allclose(estimator.fit.call_args.kwargs["sample_weight"],
                                   compute_sample_weight("balanced", y))

    def test_xgboost_label_adapter_with_synthetic_backend(self):
        class Backend:
            def __init__(self, **params):
                self.params = params
            def fit(self, X, y, sample_weight=None):
                self.y = np.asarray(y)
                self.weights = sample_weight
                self.n_features_in_ = X.shape[1]
                return self
            def predict(self, X):
                return np.arange(X.shape[0]) % 5
            def predict_proba(self, X):
                return np.eye(5)[self.predict(X)]
        y = np.arange(1, 6, dtype=np.int64)
        with patch.dict("sys.modules", {"xgboost": SimpleNamespace(XGBClassifier=Backend)}):
            model = models.fit_model("xgboost", sparse.eye(5, format="csr"), y)
        np.testing.assert_array_equal(model.estimator_.y, np.arange(5))
        np.testing.assert_array_equal(model.classes_, y)
        np.testing.assert_array_equal(model.predict(sparse.eye(5)), y)
        self.assertEqual(model.predict_proba(sparse.eye(5)).shape, (5, 5))
        with self.assertRaises(ValueError):
            models.make_model("xgboost", objective="binary:logistic")

    def test_missing_optional_xgboost_dependency_is_explicit(self):
        with patch.dict("sys.modules", {"xgboost": None}), self.assertRaisesRegex(ImportError, "optional xgboost"):
            models.make_model("xgboost").fit(sparse.eye(5, format="csr"), np.arange(1, 6))

    def test_training_rejects_binary_or_misaligned_targets(self):
        for y in (np.array([0, 1]), np.arange(1, 6)):
            with self.assertRaises(ValueError):
                models.fit_model("multinomial_nb", sparse.eye(2, format="csr"), y)


class EvaluationIntegrationTests(unittest.TestCase):
    def test_multiclass_extension_preserves_approved_metrics_and_axes(self):
        truth, guessed = [1, 1, 3, 5], [1, 2, 3, 3]
        expected = labr_phase2.evaluate_ratings(truth, guessed)
        actual = evaluation.evaluate(truth, guessed)
        for key, value in expected.items():
            self.assertEqual(actual[key], value)
        self.assertEqual(actual["per_class"]["3"], {"precision": .5, "recall": 1., "f1": 2/3, "support": 1})
        self.assertEqual(np.asarray(actual["confusion_matrix"]).shape, (5, 5))

    def test_reordered_predictions_align_by_source_row(self):
        frame = tiny_frames()["validation"]
        pred = predictions(frame).sample(frac=1, random_state=42)
        result = evaluation.evaluate_predictions(frame, pred, model="tiny", split="validation")
        self.assertEqual(result["accuracy"], 1.)
        self.assertEqual(result["ordered_row_index_sha256"], preprocessing.membership_fingerprint(frame["row_index"]))

    def test_missing_extra_duplicate_fractional_and_unindexed_predictions_fail(self):
        frame = tiny_frames()["validation"]
        valid = predictions(frame)
        bad = [valid.iloc[:-1], pd.concat([valid, valid.iloc[:1]]),
               valid.assign(row_index=[100, 101, 102, 103, 999]),
               valid.assign(prediction=[1., 2., 3., 4., 4.5]), np.arange(1, 6)]
        for pred in bad:
            with self.assertRaises(ValueError):
                evaluation.align_predictions(frame, pred)

    def test_comparison_uses_frozen_validation_not_test(self):
        frames = tiny_frames()
        good = predictions(frames["validation"])
        poor = predictions(frames["validation"], [5]*5)
        with patch.object(evaluation, "load_shared_data", return_value=frames):
            result = evaluation.compare_models({"poor": poor, "good": good})
            self.assertEqual(result["model"].tolist(), ["good", "poor"])
            self.assertEqual(set(result["split"]), {"validation"})
            with self.assertRaises(ValueError):
                evaluation.compare_models({"wrong_split": predictions(frames["test"])})

    def test_diagnostic_test_reuses_ordered_official_predictions(self):
        frames = tiny_frames()
        pred = predictions(frames["test"], [1, 1, 3, 5, 5]).sample(frac=1, random_state=42)
        with patch.object(evaluation, "load_shared_data", return_value=frames):
            result = evaluation.evaluate_test(pred, model="synthetic")
        self.assertEqual(result["test"]["n"], 5)
        self.assertEqual(result["diagnostic_test"]["n"], 3)
        self.assertEqual(result["test"]["accuracy"], 3/5)
        self.assertEqual(result["diagnostic_test"]["accuracy"], 2/3)


if __name__ == "__main__":
    unittest.main()

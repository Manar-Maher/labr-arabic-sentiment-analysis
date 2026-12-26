"""Run with python -B -m unittest discover -s phase2 -v (no LABR training)."""

import ast
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from labr_phase2 import (
    DEFAULT_DATA, RATINGS, ROOT, Phase2Data, _existing_definitions, clean_arabic_text,
    describe_reviews, evaluate_ratings, make_naive_bayes, overlap_report,
    prepare_data, review_groups, select_naive_bayes, validate_splits,
    EXPECTED_COUNTS, EXPORT_COLUMNS, HANDOFF_FILES, _read_export, _write_gzip_tsv,
    export_handoff, membership_fingerprint, validate_handoff, verify_handoff_counts,
)


def reviews(texts, *, ids=None, ratings=None, start=0):
    n = len(texts)
    return pd.DataFrame({
        "row_index": np.arange(start, start + n, dtype=np.int64),
        "rating": np.asarray(ratings if ratings is not None else [1 + i % 5 for i in range(n)], dtype=np.int64),
        "review_id": np.asarray(ids if ids is not None else np.arange(start, start + n), dtype=np.int64),
        "user_id": np.arange(n, dtype=np.int64),
        "book_id": np.arange(n, dtype=np.int64),
        "raw_text": texts, "text": texts,
    })


class CleanerAndGroupingTests(unittest.TestCase):
    def test_existing_cleaner_arabic_contract(self):
        cases = {
            "  لَا أنصَـح\tبه!! :)  ": "لا انصح به",
            "رااائع رائع رائع": "رائع",
            "ليس رائعا لكنه ليس سيئا": "ليس رائعا لكنه ليس سيئا",
            "٣٫٥! ۳.۵؟ 3.5 :)": "3.5 3.5 3.5",
            "مؤلف مدرسة على يئس": "مءلف مدرسه علي يئس",
            " \t!!!🙂 ": "",
        }
        for original, expected in cases.items():
            with self.subTest(original=original):
                self.assertEqual(clean_arabic_text(original), expected)
                self.assertEqual(clean_arabic_text(expected), expected)
        with self.assertRaises(TypeError):
            clean_arabic_text(None)

    def test_adapter_reuses_exact_definition_asts_without_notebook_setup(self):
        definitions = _existing_definitions()
        self.assertNotIn("train", definitions)
        self.assertNotIn("reviews", definitions)
        self.assertNotIn("TfidfVectorizer", definitions)
        self.assertEqual(definitions["clean_text"].__code__.co_filename, str(ROOT / "labr_eda_preprocessing.ipynb"))
        text = "لَا أنصح بهذا المؤلف ٣٫٥!!"
        for name in ("normalize_course_spelling", "reduce_elongation", "clean_review_punctuation", "collapse_adjacent_words"):
            text = definitions[name](text)
        self.assertEqual(text, clean_arabic_text("لَا أنصح بهذا المؤلف ٣٫٥!!"))

    def test_transitive_review_id_and_text_links(self):
        frame = reviews(["first", "bridge", "bridge", "different"], ids=[10, 10, 20, 30])
        groups = review_groups(frame)
        self.assertEqual(groups[0], groups[1])
        self.assertEqual(groups[1], groups[2])
        self.assertNotEqual(groups[2], groups[3])

    def test_blank_texts_do_not_join_unrelated_ids(self):
        groups = review_groups(reviews(["", "", " "], ids=[11, 22, 33]))
        self.assertEqual(len(set(groups)), 3)

    def test_missing_ids_and_duplicate_positions_fail(self):
        frame = reviews(["a", "b"])
        frame["review_id"] = frame["review_id"].astype("Int64")
        frame.loc[0, "review_id"] = pd.NA
        with self.assertRaisesRegex(ValueError, "missing fields"):
            review_groups(frame)
        frame = reviews(["a", "b"])
        frame.loc[1, "row_index"] = frame.loc[0, "row_index"]
        with self.assertRaisesRegex(ValueError, "duplicate row_index"):
            review_groups(frame)

    def test_conflicting_ratings_are_reported_and_grouped_not_relabelled(self):
        frame = reviews(["same", "same", "other"], ids=[11, 22, 33], ratings=[1, 5, 3])
        self.assertEqual(describe_reviews(frame)["conflicting_cleaned_text_groups"], 1)
        self.assertEqual(review_groups(frame)[0], review_groups(frame)[1])
        self.assertEqual(frame["rating"].tolist(), [1, 5, 3])

    def test_secondary_overlap_uses_ids_and_text_but_not_empty_text(self):
        pool = reviews(["first", "second", ""], ids=[10, 20, 30])
        test = reviews(["new", "first", "", "unseen"], ids=[10, 99, 77, 88], start=10)
        counts, mask = overlap_report(test, pool)
        self.assertEqual(counts, {"review_id_matches": 1, "cleaned_text_matches": 1, "any_known_matches": 2})
        self.assertEqual(mask.tolist(), [True, True, False, False])


class EvaluationAndNBTests(unittest.TestCase):
    def test_membership_hash_is_canonical_and_sensitive_to_order(self):
        self.assertEqual(membership_fingerprint(np.array([1, 2, 3])),
                         hashlib.sha256(b"1\n2\n3\n").hexdigest())
        self.assertNotEqual(membership_fingerprint(np.array([1, 2, 3])),
                            membership_fingerprint(np.array([3, 2, 1])))
        with self.assertRaises(ValueError):
            membership_fingerprint(np.array([1., 2.]))

    def test_gzip_tsv_lossless_special_text_and_deterministic_header(self):
        frame = pd.DataFrame({
            "row_index": [0, 1, 2, 3], "review_id": [10, 11, 12, 13],
            "rating": [1, 3, 4, 5],
            "text": ['العربية\t"نص"\nسطر جديد', "", "NA", "NaN"],
            "diagnostic_eligible": [True, False, True, False],
        })
        with TemporaryDirectory() as temporary:
            first, second = (Path(temporary) / name for name in ("first.tsv.gz", "second.tsv.gz"))
            _write_gzip_tsv(frame, first)
            _write_gzip_tsv(frame, second)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            self.assertEqual(first.read_bytes()[3] & 8, 0)  # No embedded filename.
            self.assertEqual(first.read_bytes()[4:8], b"\0\0\0\0")
            pd.testing.assert_frame_equal(_read_export(first, test=True), frame)

    def test_five_class_metrics_against_hand_counts(self):
        result = evaluate_ratings([1, 1, 2, 3, 4, 5], [1, 2, 2, 3, 4, 4])
        expected = [[1, 1, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0],
                    [0, 0, 0, 1, 0], [0, 0, 0, 1, 0]]
        self.assertEqual(result["labels"], list(RATINGS))
        self.assertEqual(result["confusion_matrix"], expected)
        self.assertEqual(result["support"], [2, 1, 1, 1, 1])
        self.assertAlmostEqual(result["accuracy"], 4 / 6)
        self.assertAlmostEqual(result["macro_f1"], 3 / 5)
        self.assertAlmostEqual(result["weighted_f1"], 11 / 18)

    def test_absent_ratings_still_get_five_matrix_axes_and_macro_denominator(self):
        result = evaluate_ratings([3, 3], [3, 3])
        self.assertEqual(np.shape(result["confusion_matrix"]), (5, 5))
        self.assertEqual(result["macro_f1"], .2)
        self.assertEqual(result["weighted_f1"], 1.)

    def test_binary_fractional_missing_and_misaligned_labels_fail(self):
        for bad in ([0, 1], [1., 2.], [1, 6], [1, np.nan], [[1, 2]], [], [True]):
            with self.subTest(labels=bad), self.assertRaises(ValueError):
                evaluate_ratings(bad, bad)
        with self.assertRaisesRegex(ValueError, "different lengths"):
            evaluate_ratings([1, 2], [1])

    @unittest.skipIf(os.environ.get("LABR_PREPROCESSING_ONLY") == "1", "Preprocessing-only run: no classifier fitting or feature extraction")
    def test_tiny_nb_smoke_has_five_uniform_priors_and_no_heldout_vocabulary(self):
        words = ["ضعيف", "سيئ", "محايد", "جيد", "ممتاز"]
        train = [f"مراجعه {word}" for word in words for _ in range(2)]
        target = np.repeat(np.arange(1, 6), 2)
        model = make_naive_bayes()
        model.fit(train, target)
        self.assertEqual(model.classes_.tolist(), list(RATINGS))
        np.testing.assert_allclose(np.exp(model.named_steps["nb"].class_log_prior_), [.2] * 5)
        vocabulary = dict(model.named_steps["tfidf"].vocabulary_)
        predicted = model.predict(["كلمهاختبارفقط محايد"])
        self.assertIn(int(predicted[0]), RATINGS)
        self.assertNotIn("كلمهاختبارفقط", vocabulary)
        self.assertEqual(vocabulary, model.named_steps["tfidf"].vocabulary_)

    def test_nb_configuration_rejects_invalid_values(self):
        for kwargs in ({"alpha": 0}, {"alpha": np.nan}, {"fit_prior": "balanced"},
                       {"min_df": 0}, {"min_df": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                make_naive_bayes(**kwargs)

    @unittest.skipIf(os.environ.get("LABR_PREPROCESSING_ONLY") == "1", "Preprocessing-only run: no classifier fitting or feature extraction")
    def test_tiny_selector_scores_only_validation_and_excludes_test_vocabulary(self):
        pool = reviews([
            f"مراجعه تقييم{rating} نسخه{copy}"
            for copy in range(6) for rating in RATINGS
        ])
        pool["group"] = review_groups(pool)
        train, validation = pool.iloc[:20].copy(), pool.iloc[20:].copy()
        test = reviews([f"test_only_token_{rating}" for rating in RATINGS], start=100)
        data = Phase2Data(pool, train, validation, test, test.copy(), pool.iloc[:0].copy(),
                          tuple(pool["row_index"]), tuple(test["row_index"]), {})
        validate_splits(data)
        with patch("labr_phase2.evaluate_ratings", wraps=evaluate_ratings) as evaluate:
            model, trials = select_naive_bayes(data, alphas=(1.,))
        self.assertEqual(len(trials), 2)
        self.assertEqual(set(trials["fit_prior"]), {False, True})
        self.assertEqual(evaluate.call_count, 2)
        for call in evaluate.call_args_list:
            self.assertEqual(call.args[0].tolist(), validation["rating"].tolist())
        self.assertEqual(model.classes_.tolist(), list(RATINGS))
        self.assertFalse(any("test_only_token" in term for term in model.named_steps["tfidf"].vocabulary_))


class OfficialPreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Any estimator fit here would violate the lightweight real-data contract.
        with patch("sklearn.naive_bayes.MultinomialNB.fit", side_effect=AssertionError("No LABR training")), \
             patch("sklearn.feature_extraction.text.TfidfVectorizer.fit_transform", side_effect=AssertionError("No LABR features")):
            cls.data = prepare_data(DEFAULT_DATA)

    def test_all_handoff_counts_match_and_discrepancies_block_export(self):
        self.assertEqual(verify_handoff_counts(self.data), EXPECTED_COUNTS)
        invalid = replace(self.data, validation=self.data.validation.iloc[1:].copy())
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "delivery"
            with self.assertRaisesRegex(ValueError, "count discrepancy"):
                export_handoff(invalid, output)
            self.assertFalse(output.exists())

    def test_export_roundtrip_manifest_integrity_and_idempotence(self):
        data = self.data
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "delivery"
            manifest = export_handoff(data, output)
            self.assertEqual({p.name for p in output.iterdir()}, set(HANDOFF_FILES))
            self.assertEqual(manifest["sizes"], EXPECTED_COUNTS)
            self.assertEqual(manifest["input_features"], ["text"])
            for name in ("train", "validation", "test"):
                path = output / f"{name}.tsv.gz"
                reloaded = pd.read_csv(path, sep="\t", encoding="utf-8", keep_default_na=False,
                                       dtype={"row_index": "int64", "review_id": "int64", "rating": "int64", "text": str,
                                              **({"diagnostic_eligible": bool} if name == "test" else {})})
                expected = getattr(data, name).loc[:, list(EXPORT_COLUMNS)].reset_index(drop=True)
                if name == "test":
                    expected = expected.assign(diagnostic_eligible=data.test["row_index"].isin(
                        data.test_no_known_overlap["row_index"]).to_numpy())
                    self.assertEqual(int(reloaded["diagnostic_eligible"].sum()), 11363)
                pd.testing.assert_frame_equal(reloaded, expected)
                self.assertEqual(manifest["splits"][name]["ordered_row_index_sha256"],
                                 membership_fingerprint(reloaded["row_index"]))
                self.assertEqual(sum(v["count"] for v in manifest["splits"][name]["class_distribution"].values()), len(reloaded))
            before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in output.iterdir()}
            self.assertEqual(export_handoff(data, output), manifest)
            self.assertEqual(before, {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in output.iterdir()})
            # Negative controls: a byte change and a semantically wrong manifest must fail.
            train = output / "train.tsv.gz"
            original = train.read_bytes()
            train.write_bytes(original + b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                validate_handoff(output, data)
            train.write_bytes(original)
            manifest_path = output / "split_manifest.json"
            original_manifest = manifest_path.read_bytes()
            changed = json.loads(original_manifest)
            changed["diagnostic"]["membership"]["rows"] = 0
            manifest_path.write_text(json.dumps(changed), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "metadata mismatch"):
                validate_handoff(output, data)
            manifest_path.write_bytes(original_manifest)
            self.assertEqual(validate_handoff(output, data), manifest)

    def test_export_refuses_repository_and_unexpected_existing_files(self):
        with self.assertRaisesRegex(ValueError, "outside the Git repository"):
            export_handoff(self.data, ROOT / "phase2")
        with TemporaryDirectory() as temporary:
            marker = Path(temporary) / "existing.py"
            marker.write_text("preserve = True\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exactly"):
                export_handoff(self.data, Path(temporary))
            self.assertEqual(marker.read_text(encoding="utf-8"), "preserve = True\n")
            self.assertEqual(list(Path(temporary).iterdir()), [marker])

    def test_changed_source_fingerprints_prevent_publication(self):
        summary = {**self.data.summary, "input_sha256": {**self.data.summary["input_sha256"], "reviews.tsv": "0" * 64}}
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "delivery"
            with self.assertRaisesRegex(ValueError, "source changed"):
                export_handoff(replace(self.data, summary=summary), output)
            self.assertFalse(output.exists())

    def test_repeated_preparation_has_identical_ordered_membership(self):
        with patch("sklearn.naive_bayes.MultinomialNB.fit", side_effect=AssertionError("No classifier fitting")), \
             patch("sklearn.feature_extraction.text.TfidfVectorizer.fit_transform", side_effect=AssertionError("No feature extraction")):
            repeated = prepare_data(DEFAULT_DATA)
        for name in ("pool", "train", "validation", "test", "test_no_known_overlap"):
            before, after = (getattr(data, name)["row_index"] for data in (self.data, repeated))
            self.assertEqual(before.tolist(), after.tolist())
            self.assertEqual(membership_fingerprint(before), membership_fingerprint(after))

    def test_official_counts_membership_order_and_all_ratings(self):
        data = self.data
        self.assertEqual(data.summary["original"], {"train": 50606, "test": 12651, "total": 63257})
        for split, ids in (("train", data.official_train_ids), ("test", data.official_test_ids)):
            expected = tuple(int(x) for x in (DEFAULT_DATA / f"5class-unbalanced-{split}.txt").read_text().split())
            self.assertEqual(ids, expected)
        self.assertEqual(tuple(data.test["row_index"]), data.official_test_ids)
        for frame in (data.pool, data.train, data.validation, data.test):
            self.assertEqual(set(frame["rating"]), set(RATINGS))
        self.assertEqual(data.test["rating"].value_counts().sort_index().tolist(), [602, 1088, 2360, 3838, 4763])

    def test_training_only_filtering_and_provenance(self):
        data = self.data
        validate_splits(data)
        self.assertFalse(data.pool["text"].eq("").any())
        self.assertEqual(len(data.pool) + len(data.excluded_training), 50606)
        self.assertTrue(set(data.excluded_training["row_index"]).issubset(data.official_train_ids))
        self.assertTrue(set(data.test["row_index"]).isdisjoint(data.pool["row_index"]))
        for name in ("row_index", "review_id", "raw_text"):
            self.assertIn(name, data.pool)
        self.assertEqual(set(data.excluded_training["exclusion_reason"]), {"blank_after_cleaning", "exact_source_copy"})

    def test_development_split_is_disjoint_on_ids_text_and_components(self):
        data = self.data
        for key in ("row_index", "review_id", "text", "group"):
            self.assertFalse(set(data.train[key]) & set(data.validation[key]), key)
        for frame in (data.train, data.validation):
            delta = (frame["rating"].value_counts(normalize=True) - data.pool["rating"].value_counts(normalize=True)).abs()
            self.assertLess(float(delta.max()), .01)

    def test_secondary_subset_has_no_known_pool_matches(self):
        data = self.data
        counts, mask = overlap_report(data.test_no_known_overlap, data.pool)
        self.assertFalse(mask.any())
        self.assertEqual(counts["any_known_matches"], 0)
        self.assertLess(len(data.test_no_known_overlap), len(data.test))
        _, fullmask = overlap_report(data.test, data.pool)
        pd.testing.assert_frame_equal(data.test_no_known_overlap, data.test.loc[~fullmask])

    def test_old_cleaned_exports_match_reused_cleaner(self):
        # Read-only regression reference; no Phase 1 dataset is copied or exported.
        available = pd.concat([self.data.pool, self.data.excluded_training, self.data.test]).set_index("row_index")
        for split in ("train", "test"):
            old = pd.read_csv(ROOT / "preprocessed" / f"labr_{split}.tsv.gz", sep="\t", keep_default_na=False)
            actual = old["row_index"].map(available["text"])
            # The five-class and binary official partitions differ; their union covers all rows.
            self.assertFalse(actual.isna().any())
            self.assertEqual(actual.tolist(), old["text"].tolist())

    def test_mutated_test_or_shared_training_ids_fail_before_training(self):
        data = self.data
        invalid = replace(data, test=data.test.iloc[::-1].copy())
        with patch("sklearn.naive_bayes.MultinomialNB.fit") as fit:
            with self.assertRaisesRegex(ValueError, "test membership/order"):
                select_naive_bayes(invalid)
            fit.assert_not_called()
        invalid_train = data.train.copy()
        invalid_train.loc[invalid_train.index[0], "review_id"] = data.validation.iloc[0]["review_id"]
        with self.assertRaisesRegex(ValueError, "review_id"):
            validate_splits(replace(data, train=invalid_train))

    def test_preparation_cli_has_no_training_or_artifact_writes(self):
        tree = ast.parse((ROOT / "phase2" / "labr_phase2.py").read_text(encoding="utf-8"))
        cli = next(node for node in tree.body if isinstance(node, ast.If))
        calls = [ast.unparse(node.func) for node in ast.walk(cli) if isinstance(node, ast.Call)]
        self.assertNotIn("select_naive_bayes", calls)
        self.assertFalse(any(name.endswith((".fit", ".fit_transform", ".to_csv", ".write_text")) for name in calls))


if __name__ == "__main__":
    unittest.main()

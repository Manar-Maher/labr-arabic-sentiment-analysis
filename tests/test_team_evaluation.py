"""Exercise the comparison contract with small, deliberately invalid inputs."""

import unittest
import hashlib
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from labr_team_evaluation import bootstrap_comparisons, validate_predictions
from scripts.verify_integration import hash_matches


class ArtifactHashTests(unittest.TestCase):
    def test_text_newlines_are_portable_but_strict_mode_is_exact(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.csv"
            for original, converted in ((b"a,b\n0,1\n", b"a,b\r\n0,1\r\n"),
                                        (b"a,b\r\n0,1\r\n", b"a,b\n0,1\n")):
                path.write_bytes(converted)
                expected = hashlib.sha256(original).hexdigest()
                self.assertTrue(hash_matches(path, expected))
                self.assertFalse(hash_matches(path, expected, exact=True))

    def test_numeric_or_whitespace_changes_still_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.csv"
            expected = hashlib.sha256(b"a,b\n0,1\n").hexdigest()
            for altered in (b"a,b\n1,1\n", b"a,b\n0,1 \n"):
                path.write_bytes(altered)
                self.assertFalse(hash_matches(path, expected))

    def test_binary_newline_changes_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.joblib"
            expected = hashlib.sha256(b"model\nbytes\n").hexdigest()
            path.write_bytes(b"model\r\nbytes\r\n")
            self.assertFalse(hash_matches(path, expected))


class PredictionContractTests(unittest.TestCase):
    def setUp(self):
        self.rows = {"validation": np.array([1, 2]), "test": np.array([3, 4, 5]),
                     "test_no_text_overlap": np.array([4, 5])}
        self.truth = pd.Series({1: 0, 2: 1, 3: 0, 4: 1, 5: 0})
        self.frame = pd.DataFrame([
            dict(row_index=i, split=s, label=self.truth[i], pred_tfidf=int(i % 2 == 0))
            for s, ids in self.rows.items() for i in ids
        ])

    def validate(self, frame):
        return validate_predictions(frame, self.rows, self.truth, "pred_tfidf")

    def test_valid_reordered_rows_align_to_frozen_order(self):
        expected = self.validate(self.frame)
        actual = self.validate(self.frame.sample(frac=1, random_state=42))
        for split in self.rows:
            np.testing.assert_array_equal(actual[split], expected[split])

    def test_each_missing_split_is_rejected(self):
        for split in self.rows:
            with self.subTest(split=split), self.assertRaisesRegex(ValueError, "three evaluation splits"):
                self.validate(self.frame.loc[self.frame["split"].ne(split)])

    def test_unknown_split_is_rejected(self):
        extra = self.frame.iloc[[0]].assign(split="train")
        with self.assertRaisesRegex(ValueError, "three evaluation splits"):
            self.validate(pd.concat([self.frame, extra]))

    def test_missing_schema_columns_are_rejected(self):
        for col in ("row_index", "split", "label", "pred_tfidf"):
            with self.subTest(column=col), self.assertRaisesRegex(ValueError, "required schema"):
                self.validate(self.frame.drop(columns=col))

    def test_duplicate_split_row_key_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate split/row"):
            self.validate(pd.concat([self.frame, self.frame.iloc[[0]]]))

    def test_same_row_id_in_test_and_secondary_is_valid(self):
        self.validate(self.frame)  # Their shared IDs are intentional.

    def test_missing_or_replaced_member_of_each_split_is_rejected(self):
        for split in self.rows:
            ix = self.frame.index[self.frame["split"].eq(split)][0]
            with self.subTest(split=split, mutation="missing"), self.assertRaisesRegex(ValueError, "membership"):
                self.validate(self.frame.drop(index=ix))
            altered = self.frame.copy()
            altered.loc[ix, "row_index"] = 99
            with self.subTest(split=split, mutation="replacement"), self.assertRaisesRegex(ValueError, "membership"):
                self.validate(altered)

    def test_incorrect_ground_truth_label_is_rejected(self):
        altered = self.frame.copy()
        altered.loc[0, "label"] = 1 - altered.loc[0, "label"]
        with self.assertRaisesRegex(ValueError, "label mismatch"):
            self.validate(altered)

    def test_invalid_binary_values_are_rejected(self):
        for col in ("label", "pred_tfidf"):
            for value in (2, -1, np.nan, np.inf, 0.5, "", "bad"):
                altered = self.frame.astype({col: object})
                altered.loc[0, col] = value
                with self.subTest(column=col, value=value), self.assertRaises(ValueError):
                    self.validate(altered)

    def test_invalid_row_ids_are_rejected(self):
        for value in (-1, np.nan, np.inf, 1.5, "", "bad"):
            altered = self.frame.astype({"row_index": object})
            altered.loc[0, "row_index"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.validate(altered)

    def test_secondary_prediction_must_match_official_test(self):
        altered = self.frame.copy()
        ix = altered.index[altered["split"].eq("test_no_text_overlap")][0]
        altered.loc[ix, "pred_tfidf"] = 1 - altered.loc[ix, "pred_tfidf"]
        with self.assertRaisesRegex(ValueError, "secondary predictions differ"):
            self.validate(altered)

    def test_invalid_optional_probability_is_rejected(self):
        for value in (-0.1, 1.1, np.nan, np.inf):
            altered = self.frame.assign(proba_example=0.5)
            altered.loc[0, "proba_example"] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "probability"):
                self.validate(altered)

    def test_identical_models_have_exactly_zero_paired_interval(self):
        predictions = self.validate(self.frame)
        available = [dict(configuration=name, preds=predictions) for name in ("A", "B")]
        intervals, differences = bootstrap_comparisons(
            available, self.truth.loc[self.rows["test"]].to_numpy(), resamples=30, seed=42)
        self.assertEqual(len(intervals), 2)
        np.testing.assert_array_equal(differences[["macro_f1_a_minus_b", "ci_low", "ci_high"]], [[0, 0, 0]])


if __name__ == "__main__":
    unittest.main()

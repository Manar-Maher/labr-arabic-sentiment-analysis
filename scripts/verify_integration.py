"""Validate the integrated project; opt into local pre-commit checks separately."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def require(condition, message):
    if not condition:
        raise AssertionError(message)


TEXT_SUFFIXES = {".csv", ".json", ".ipynb", ".py", ".md", ".txt"}


def hash_matches(path, expected, *, exact=False):
    """Allow only Git's LF/CRLF conversion for text; binary bytes stay exact."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() == expected:
        return True
    if exact or path.suffix.lower() not in TEXT_SUFFIXES:
        return False
    lf = data.replace(b"\r\n", b"\n")
    return any(hashlib.sha256(candidate).hexdigest() == expected
               for candidate in (lf, lf.replace(b"\n", b"\r\n")))


def artifact_integrity(*, exact=False):
    """Check published references without requiring Git history or local state."""
    manifest = json.loads((ROOT / "team_results/artifact_sha256.json").read_text(encoding="utf-8"))
    for name, expected in manifest["preserved_sha256"].items():
        require((ROOT / name).is_file(), f"Original file missing: {name}")
        require(hash_matches(ROOT / name, expected, exact=exact), f"Original file changed: {name}")
    for name, expected in manifest["imported_sha256"].items():
        require(hash_matches(ROOT / name, expected, exact=exact), f"Imported file changed: {name}")

    notebook = json.loads((ROOT / "member5_random_forest_complement_nb.ipynb").read_text(encoding="utf-8"))
    code = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    retained = manifest["member5_retained_code_cells"]
    require(len(code) == len(retained) == 26, "Member 5 must retain all 26 nonremoved code cells")
    for cell, expected in zip(code, retained):
        actual = hashlib.sha256(json.dumps(cell, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
        require(actual == expected["sha256"], f"Member 5 code/output changed at original cell {expected['original_position']}")
    require(manifest["member5_removed_original_positions"] == [2, 10, 13, 14, 31], "Unexpected cleanup scope")
    headings = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "markdown"]
    require(len(headings) == 14 and all(s.startswith("#") for s in headings), "Missing Member 5 section headings")
    member5_files = {n for n in manifest["preserved_sha256"] if n.startswith("Abdulla khaled results/")}
    require(len(member5_files) == 7, "Must protect all seven original Member 5 results")

    for name in ("labr_eda_preprocessing.ipynb", "member1_naive_bayes.ipynb", "member5_random_forest_complement_nb.ipynb"):
        n = json.loads((ROOT / name).read_text(encoding="utf-8"))
        for cell in n["cells"]:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]))
    return manifest


def integrity():
    manifest = artifact_integrity()
    print(f"INTEGRITY VERIFIED: {len(manifest['preserved_sha256'])} original references, three imports and retained Member 5 cells; binary hashes exact, text LF/CRLF compatible.")


def preservation():
    """Temporary session check: deliberately excluded from default validation.

    Requires the original local snapshot and Git object. Run only before the
    first commit; these conditions intentionally expire after integration.
    """
    head_file = ROOT / ".unlazy/labr-integration/git-head.txt"
    require(head_file.is_file(), "Local session snapshot missing; use default permanent validation after cloning")
    manifest = artifact_integrity(exact=True)
    commit = manifest["source_commit_member1"]
    for name, expected in manifest["imported_sha256"].items():
        source = subprocess.check_output(["git", "show", f"{commit}:{name}"], cwd=ROOT)
        require(hashlib.sha256(source).hexdigest() == expected, f"Imported reference changed: {name}")
        require((ROOT / name).read_bytes() == source, f"Import differs from original Git blob: {name}")
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    require(actual == head_file.read_text(encoding="utf-8").strip(), "HEAD changed; use default permanent validation after committing")
    subprocess.run(["git", "diff", "--cached", "--exit-code"], cwd=ROOT, check=True, capture_output=True)
    tracked_venv = subprocess.check_output(["git", "ls-files", ".venv"], cwd=ROOT, text=True)
    require(not tracked_venv.strip(), ".venv must remain untracked")
    for path in (".venv/probe", "__pycache__/probe.pyc", ".ipynb_checkpoints/probe.ipynb", ".unlazy/probe"):
        result = subprocess.run(["git", "check-ignore", "--quiet", path], cwd=ROOT)
        require(result.returncode == 0, f"Ignore rule missing: {path}")
    result = subprocess.run(["git", "check-ignore", "--quiet", "member5_random_forest_complement_nb.ipynb"], cwd=ROOT)
    require(result.returncode == 1, "Member 5 work must remain visible to Git")
    print(f"PRESERVATION VERIFIED: {len(manifest['preserved_sha256'])} original files, three exact imports, 26 retained Member 5 code cells, seven unchanged Member 5 results.")


def from_counts(row):
    tn, fp, fn, tp = [int(row[k]) for k in ("tn", "fp", "fn", "tp")]

    def ratio(a, b):
        return a / b if b else 0.0

    pn, rn = ratio(tn, tn + fn), ratio(tn, tn + fp)
    pp, rp = ratio(tp, tp + fp), ratio(tp, tp + fn)
    f0, f1 = ratio(2 * tn, 2 * tn + fp + fn), ratio(2 * tp, 2 * tp + fp + fn)
    return dict(n=tn + fp + fn + tp, accuracy=ratio(tn + tp, tn + fp + fn + tp),
                macro_f1=(f0 + f1) / 2, macro_precision=(pn + pp) / 2, macro_recall=(rn + rp) / 2,
                precision_negative=pn, recall_negative=rn, f1_negative=f0, support_negative=tn + fp,
                precision_positive=pp, recall_positive=rp, f1_positive=f1, support_positive=fn + tp,
                tn=tn, fp=fp, fn=fn, tp=tp)


def evaluation():
    import numpy as np
    import pandas as pd
    import nbformat
    from PIL import Image
    from labr_team_evaluation import (
        CONFIGURATIONS, SPLITS, comparison_tables, load_predictions,
        load_truth_and_splits, score_predictions,
    )

    fixture = json.loads((ROOT / "tests/fixtures/audit_confusion_counts.json").read_text(encoding="utf-8"))["rows"]
    expected_keys = {(r["configuration"], r["split"]) for r in fixture}
    require(len(fixture) == len(expected_keys) == 24, "Invalid audit fixture coverage")
    table = pd.read_csv(ROOT / "team_results/all_model_results.csv")
    require(len(table) == 24, "Expected 24 metric rows")
    require(set(zip(table["configuration"], table["split"])) == expected_keys, "Wrong evaluated configurations or splits")
    require(not table.duplicated(["configuration", "split"]).any(), "Duplicate metric rows")
    require(table["model"].nunique() == 7 and table["configuration"].nunique() == 8, "Wrong family/configuration count")
    indexed = table.set_index(["configuration", "split"])
    for reference in fixture:
        key = (reference["configuration"], reference["split"])
        for metric, expected in from_counts(reference).items():
            require(np.isclose(indexed.loc[key, metric], expected, atol=1e-12, rtol=0), f"Audit mismatch: {key} {metric}")

    truth, split_rows = load_truth_and_splits(ROOT)
    available, status = load_predictions(ROOT, split_rows, truth)
    fresh = score_predictions(available, split_rows, truth)
    pd.testing.assert_frame_equal(table, fresh, check_dtype=False, atol=1e-12, rtol=0)
    stored_status = pd.read_csv(ROOT / "team_results/configuration_status.csv")
    pd.testing.assert_frame_equal(stored_status.drop(columns="sha256"), status.drop(columns="sha256"), check_dtype=False)
    for _, row in stored_status.iterrows():
        require(hash_matches(ROOT / row["path"], row["sha256"]), f"Prediction provenance hash mismatch: {row['path']}")
    for name, expected in comparison_tables(fresh).items():
        actual = pd.read_csv(ROOT / f"team_results/{name}.csv")
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, atol=1e-12, rtol=0)

    ci = pd.read_csv(ROOT / "team_results/test_macro_f1_bootstrap_ci.csv")
    paired = pd.read_csv(ROOT / "team_results/paired_test_macro_f1_differences.csv")
    require(len(ci) == 8 and ci["configuration"].nunique() == 8, "Missing confidence intervals")
    require(len(paired) == 28 and not paired.duplicated(["configuration_a", "configuration_b"]).any(), "Missing paired differences")
    require((ci["ci_low"] <= ci["ci_high"]).all() and (paired["ci_low"] <= paired["ci_high"]).all(), "Invalid interval bounds")
    require(ci["resamples"].eq(2000).all() and paired["resamples"].eq(2000).all(), "Wrong bootstrap resample count")
    scores = table.loc[table["split"].eq("test")].set_index("configuration")["macro_f1"]
    for _, row in paired.iterrows():
        require(np.isclose(row["macro_f1_a_minus_b"], scores[row["configuration_a"]] - scores[row["configuration_b"]], atol=1e-12, rtol=0), "Incorrect paired observed difference")

    names = ["accuracy_comparison_all_splits", "macro_f1_comparison_all_splits", "negative_class_comparison_test",
             "confusion_matrices_validation", "confusion_matrices_test", "confusion_matrices_test_no_text_overlap",
             "validation_vs_test_macro_f1", "official_vs_no_text_overlap_macro_f1", "macro_f1_ci_test"]
    for name in names:
        path = ROOT / f"team_results/figures/{name}.png"
        with Image.open(path) as im:
            require(im.width > 1000 and im.height > 500, f"Unexpected figure dimensions: {name}")
            im.verify()
    run = json.loads((ROOT / "team_results/evaluation_run.json").read_text(encoding="utf-8"))
    require((run["configurations"], run["model_families"], run["metric_rows"]) == (8, 7, 24), "Wrong execution manifest counts")
    require(run["execution_mode"] == "saved_predictions_only" and run["primary_metric"] == "macro_f1", "Wrong execution mode or primary metric")
    for category in ("input_sha256", "output_sha256"):
        for name, expected in run[category].items():
            require(hash_matches(ROOT / name, expected), f"Execution provenance hash mismatch: {name}")

    notebook = nbformat.read(ROOT / "team_model_evaluation.ipynb", as_version=4)
    nbformat.validate(notebook)
    execution_counts = []
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        require(isinstance(cell.execution_count, int), "Evaluation notebook contains unexecuted code")
        execution_counts.append(cell.execution_count)
        require(not any(o.output_type == "error" for o in cell.outputs), "Evaluation notebook contains an error")
        tree = ast.parse(cell.source)
        require(not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                        and n.func.attr in {"fit", "fit_transform", "partial_fit", "predict", "predict_proba", "load_model"}
                        for n in ast.walk(tree)), "Evaluation notebook invokes model training or inference")
    require(execution_counts == list(range(1, len(execution_counts) + 1)), "Notebook was not executed sequentially")
    helper = ast.parse((ROOT / "labr_team_evaluation.py").read_text(encoding="utf-8"))
    require(not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                    and n.func.attr in {"fit", "fit_transform", "partial_fit", "predict", "predict_proba", "load_model"}
                    for n in ast.walk(helper)), "Evaluation helper invokes model training or inference")
    require(len(CONFIGURATIONS) == 8, "Registry drift")
    print("EVALUATION VERIFIED: eight configurations, seven families, 24 audit-matching metric rows, 28 paired differences, nine valid figures and an executed prediction-only notebook.")


def contracts():
    import unittest

    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_team_evaluation.py")
    count = suite.countTestCases()
    require(count > 0, "No prediction-contract tests discovered")
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    require(result.wasSuccessful(), "Prediction-contract tests failed")
    print(f"CONTRACTS VERIFIED: {count} tests passed, including malformed-input rejection and paired bootstrap control.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("integrity", "preservation", "contracts", "evaluation", "all"), default="all",
                        help="all = permanent integrity/tests/evaluation; preservation = optional original-session pre-commit check")
    scope = parser.parse_args().scope
    if scope == "preservation":
        preservation()
    if scope in ("integrity", "all"):
        integrity()
    if scope in ("contracts", "all"):
        contracts()
    if scope in ("evaluation", "all"):
        evaluation()

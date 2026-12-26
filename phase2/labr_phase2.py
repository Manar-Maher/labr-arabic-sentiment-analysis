"""Five-rating LABR preparation and NB utilities; the CLI validates without training.

Reuse: labr_eda_preprocessing.ipynb cells 3/4 (cleaning) and 11 (linked
groups); member1_naive_bayes.ipynb (validation-only alpha/prior comparison).
Phase 1 notebooks, model artifacts, and binary evaluators remain untouched.
"""

from __future__ import annotations

import argparse
import ast
import csv
from dataclasses import dataclass
from functools import lru_cache
import gzip
import hashlib
from importlib.metadata import version
import io
import json
from pathlib import Path
import platform
import re
from tempfile import TemporaryDirectory
import unicodedata
import zlib

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT.parent / "LABR-dataset" / "data"
RATINGS = (1, 2, 3, 4, 5)
RAW_COLUMNS = ("rating", "review_id", "user_id", "book_id", "raw_text")
REQUIRED_COLUMNS = ("row_index", *RAW_COLUMNS, "text")
DEFAULT_HANDOFF = ROOT.parent / "phase2_handoff"
EXPORT_COLUMNS = ("row_index", "review_id", "rating", "text")
HANDOFF_FILES = ("train.tsv.gz", "validation.tsv.gz", "test.tsv.gz", "split_manifest.json")
EXPECTED_COUNTS = {
    "original_corpus": 63_257, "official_training": 50_606,
    "removed_blank_training": 1, "removed_exact_training_copies": 1_574,
    "cleaned_training_pool": 49_031, "train": 39_224, "validation": 9_807,
    "test": 12_651, "diagnostic_test": 11_363,
}


@lru_cache(maxsize=1)
def _existing_definitions() -> dict:
    """Load named definitions from our trusted notebook, never its setup/cells.

    This adapter avoids a second cleaner/group implementation while Phase 1
    must stay unchanged. It is controlled reuse, not an untrusted-code sandbox.
    Missing/redefined names fail explicitly if the notebook is reorganized.
    """
    constants = {
        "arabic_marks", "arabic_spellings", "course_spellings",
        "course_punctuation", "elongated_letters", "word_run",
    }
    functions = {
        "clean_text", "reduce_elongation", "collapse_adjacent_words",
        "normalize_course_spelling", "clean_review_punctuation",
        "linked_review_groups",
    }
    notebook = ROOT / "labr_eda_preprocessing.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8-sig"))["cells"]
    selected, found = [], set()
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        for node in ast.parse("".join(cell["source"])).body:
            name = None
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Name) and target.id in constants:
                    name = target.id
            elif isinstance(node, ast.FunctionDef) and node.name in functions:
                if node.decorator_list or node.args.defaults or node.args.kw_defaults:
                    raise ValueError(f"Unexpected decorated/defaulted definition: {node.name}")
                name = node.name
            if name is not None:
                if name in found:
                    raise ValueError(f"Redefined Phase 1 dependency: {name}")
                found.add(name)
                selected.append(node)
    if found != constants | functions:
        raise ValueError(f"Missing Phase 1 dependencies: {sorted((constants | functions) - found)}")
    namespace = {
        "__builtins__": {"str": str, "len": len},
        "re": re, "unicodedata": unicodedata, "np": np, "pd": pd,
        "coo_matrix": coo_matrix, "connected_components": connected_components,
    }
    module = ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[]))
    exec(compile(module, str(notebook), "exec"), namespace)
    return namespace


def clean_arabic_text(text: str) -> str:
    """Compose the existing validated cleaner in its original order."""
    if not isinstance(text, str):
        raise TypeError("Review text must be a string")
    functions = _existing_definitions()
    for name in (
        "normalize_course_spelling", "reduce_elongation",
        "clean_review_punctuation", "collapse_adjacent_words",
    ):
        text = functions[name](text)
    return text


def _rating_array(values, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or not len(array) or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must be a nonempty 1D array of integer ratings")
    if not np.isin(array, RATINGS).all():
        raise ValueError(f"{name} must contain only ratings 1–5")
    return array


def _validate_frame(frame: pd.DataFrame, name: str, *, all_ratings: bool = True) -> None:
    if not frame.columns.is_unique or not set(REQUIRED_COLUMNS).issubset(frame):
        raise ValueError(f"{name}: missing or duplicate provenance/text columns")
    if frame[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError(f"{name}: missing fields")
    for column in ("row_index", "review_id", "user_id", "book_id"):
        if not pd.api.types.is_integer_dtype(frame[column]) or frame[column].lt(0).any():
            raise ValueError(f"{name}: {column} must contain nonnegative integers")
    if not frame["row_index"].is_unique:
        raise ValueError(f"{name}: duplicate row_index")
    for column in ("raw_text", "text"):
        if not frame[column].map(lambda value: isinstance(value, str)).all():
            raise ValueError(f"{name}: {column} must contain strings")
    ratings = _rating_array(frame["rating"].to_numpy(), name)
    if all_ratings and set(ratings) != set(RATINGS):
        raise ValueError(f"{name}: all five ratings are required")


def load_official_data(data_dir: Path = DEFAULT_DATA) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read original five-class indices, retaining exact membership and order."""
    data_dir = Path(data_dir)
    reviews = pd.read_csv(
        data_dir / "reviews.tsv", sep="\t", header=None, names=list(RAW_COLUMNS),
        encoding="utf-8-sig", quoting=csv.QUOTE_NONE, keep_default_na=False,
        dtype={**dict.fromkeys(RAW_COLUMNS[:4], "int64"), "raw_text": str},
    )
    if not reviews.index.equals(pd.RangeIndex(len(reviews))):
        raise ValueError("Raw reviews must have exactly five tab-separated fields")
    reviews.insert(0, "row_index", np.arange(len(reviews), dtype=np.int64))
    reviews["text"] = reviews["raw_text"]
    _validate_frame(reviews, "raw corpus")
    if len(reviews) != 63_257:
        raise ValueError(f"Expected 63,257 raw reviews, found {len(reviews):,}")
    parts = {}
    for split, expected in (("train", 50_606), ("test", 12_651)):
        ids = pd.read_csv(
            data_dir / f"5class-unbalanced-{split}.txt", header=None, dtype="int64",
        )
        if ids.shape != (expected, 1):
            raise ValueError(f"Expected {expected:,} {split} indices in one column")
        indices = ids.iloc[:, 0]
        if not indices.is_unique or not indices.between(0, len(reviews) - 1).all():
            raise ValueError(f"Invalid {split} source row indices")
        parts[split] = reviews.iloc[indices.to_numpy()].copy().reset_index(drop=True)
        _validate_frame(parts[split], f"official {split}")
    train_ids, test_ids = (set(parts[s]["row_index"]) for s in ("train", "test"))
    if train_ids & test_ids or train_ids | test_ids != set(reviews["row_index"]):
        raise ValueError("Official indices must partition the entire five-rating corpus")
    return parts["train"], parts["test"]


def describe_reviews(frame: pd.DataFrame) -> dict:
    """EDA/quality checks adapted from existing EDA and Manar's audit cells."""
    _validate_frame(frame, "EDA input", all_ratings=False)
    words = frame["text"].str.split().str.len()
    nonblank = frame.loc[frame["text"].str.strip().ne("")]
    return {
        "rows": len(frame),
        "ratings": {int(k): int(v) for k, v in frame["rating"].value_counts().sort_index().items()},
        "missing_fields": int(frame[list(REQUIRED_COLUMNS)].isna().sum().sum()),
        "blank_cleaned_texts": int(frame["text"].str.strip().eq("").sum()),
        "extra_exact_records": int(frame.duplicated(subset=list(RAW_COLUMNS)).sum()),
        "extra_cleaned_texts": int(nonblank["text"].duplicated().sum()),
        "conflicting_cleaned_text_groups": int(nonblank.groupby("text")["rating"].nunique().gt(1).sum()),
        "repeated_review_ids": int(frame["review_id"].duplicated().sum()),
        "words": {"median": float(words.median()), "p95": float(words.quantile(.95)), "max": int(words.max())},
    }


def review_groups(frame: pd.DataFrame) -> np.ndarray:
    """Link review IDs and nonblank text transitively using our existing helper."""
    _validate_frame(frame, "grouping input", all_ratings=False)
    # Empty texts have unique keys, so unrelated punctuation-only rows do not link.
    text_keys = pd.Series([
        ("text", text) if text.strip() else ("empty", int(row_id))
        for row_id, text in zip(frame["row_index"], frame["text"], strict=True)
    ], dtype=object)
    return _existing_definitions()["linked_review_groups"](frame["review_id"], text_keys)


def overlap_report(test: pd.DataFrame, pool: pd.DataFrame) -> tuple[dict, pd.Series]:
    """Report benchmark overlap; never remove training rows based on test data."""
    id_match = test["review_id"].isin(pool["review_id"])
    text_match = test["text"].ne("") & test["text"].isin(pool.loc[pool["text"].ne(""), "text"])
    return {
        "review_id_matches": int(id_match.sum()),
        "cleaned_text_matches": int(text_match.sum()),
        "any_known_matches": int((id_match | text_match).sum()),
    }, id_match | text_match


@dataclass(frozen=True)
class Phase2Data:
    pool: pd.DataFrame
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    test_no_known_overlap: pd.DataFrame
    excluded_training: pd.DataFrame
    official_train_ids: tuple[int, ...]
    official_test_ids: tuple[int, ...]
    summary: dict


def validate_splits(data: Phase2Data) -> None:
    """Check the shared contract again before any optional estimator fit."""
    for name in ("pool", "train", "validation", "test"):
        _validate_frame(getattr(data, name), name)
    if tuple(data.test["row_index"]) != data.official_test_ids:
        raise ValueError("Official test membership/order changed")
    train_ids, val_ids, pool_ids = (set(getattr(data, n)["row_index"]) for n in ("train", "validation", "pool"))
    excluded = set(data.excluded_training["row_index"])
    if (train_ids & val_ids or train_ids | val_ids != pool_ids or pool_ids & excluded
            or pool_ids | excluded != set(data.official_train_ids)
            or (pool_ids | excluded) & set(data.official_test_ids)):
        raise ValueError("Development splits must partition only official training rows")
    for key in ("review_id", "text", "group"):
        if set(data.train[key]) & set(data.validation[key]):
            raise ValueError(f"Train/validation leakage through {key}")
    assigned = pd.concat([data.train, data.validation]).sort_values("row_index").reset_index(drop=True)
    pd.testing.assert_frame_equal(assigned, data.pool.sort_values("row_index").reset_index(drop=True))
    if data.pool["text"].str.strip().eq("").any() or data.pool.duplicated(subset=list(RAW_COLUMNS)).any():
        raise ValueError("Training pool still contains blank text or exact source copies")
    _, overlap = overlap_report(data.test, data.pool)
    pd.testing.assert_frame_equal(data.test_no_known_overlap, data.test.loc[~overlap].copy())


def prepare_data(data_dir: Path = DEFAULT_DATA, *, seed: int = 42, n_splits: int = 5) -> Phase2Data:
    """Prepare in memory: train-only filtering, grouped split, unchanged test."""
    official_train, test = load_official_data(data_dir)
    official_train_ids = tuple(official_train["row_index"])
    official_test_ids = tuple(test["row_index"])
    for frame in (official_train, test):
        frame["text"] = frame["raw_text"].map(clean_arabic_text)
    original_quality = describe_reviews(official_train)
    blank = official_train["text"].str.strip().eq("")
    duplicate = official_train.duplicated(subset=list(RAW_COLUMNS)) & ~blank
    excluded = official_train.loc[blank | duplicate].copy()
    excluded["exclusion_reason"] = np.where(blank.loc[excluded.index], "blank_after_cleaning", "exact_source_copy")
    pool = official_train.loc[~blank & ~duplicate].copy()
    pool["group"] = review_groups(pool)
    if n_splits < 2 or pool["group"].nunique() < n_splits:
        raise ValueError("Need at least n_splits >= 2 distinct review groups")
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fit, held = next(splitter.split(pool[["text"]], pool["rating"], pool["group"]))
    train, validation = pool.iloc[fit].copy(), pool.iloc[held].copy()
    overlap, matching = overlap_report(test, pool)
    secondary = test.loc[~matching].copy()
    summary = {
        "original": {"train": len(official_train), "test": len(test), "total": len(official_train) + len(test)},
        "official_training_quality": original_quality,
        "excluded_training": {"blank": int(blank.sum()), "exact_copies": int(duplicate.sum())},
        "splits": {name: describe_reviews(frame) for name, frame in
                   (("pool", pool), ("train", train), ("validation", validation), ("test", test))},
        "split_method": {"name": "StratifiedGroupKFold", "n_splits": n_splits, "fold": 0, "seed": seed,
                         "group_keys": ["review_id", "nonblank cleaned text"], "groups": int(pool["group"].nunique())},
        "official_test_overlap_with_pool": overlap,
        "test_no_known_overlap_rows": len(secondary),
        "limitations": ["Official test retains known overlaps; its score is not leakage-free.",
                        "The secondary test excludes known ID/text matches, not unmeasured near-duplicates."],
        "input_sha256": {name: hashlib.sha256((Path(data_dir) / name).read_bytes()).hexdigest()
                         for name in ("reviews.tsv", "5class-unbalanced-train.txt", "5class-unbalanced-test.txt")},
    }
    data = Phase2Data(pool, train, validation, test, secondary, excluded,
                      official_train_ids, official_test_ids, summary)
    validate_splits(data)
    return data


def verify_handoff_counts(data: Phase2Data) -> dict:
    """Fail before export if any approved count or split setting has changed."""
    reasons = data.excluded_training["exclusion_reason"]
    observed = {
        "original_corpus": len(data.official_train_ids) + len(data.official_test_ids),
        "official_training": len(data.official_train_ids),
        "removed_blank_training": int(reasons.eq("blank_after_cleaning").sum()),
        "removed_exact_training_copies": int(reasons.eq("exact_source_copy").sum()),
        "cleaned_training_pool": len(data.pool), "train": len(data.train),
        "validation": len(data.validation), "test": len(data.test),
        "diagnostic_test": len(data.test_no_known_overlap),
    }
    if observed != EXPECTED_COUNTS:
        differences = {k: {"expected": v, "observed": observed[k]}
                       for k, v in EXPECTED_COUNTS.items() if observed[k] != v}
        raise ValueError(f"Handoff count discrepancy: {differences}")
    settings = data.summary["split_method"]
    if (settings["seed"], settings["n_splits"], settings["fold"]) != (42, 5, 0):
        raise ValueError("The finalized handoff requires the approved seed 42, first of five folds")
    validate_splits(data)
    if set(data.official_train_ids) | set(data.official_test_ids) != set(range(63_257)):
        raise ValueError("Official memberships must cover every valid raw row index")
    return observed


def membership_fingerprint(row_indices) -> str:
    """SHA-256 of decimal row indices, one per LF, including the last LF."""
    values = np.asarray(row_indices)
    if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer) or (values < 0).any():
        raise ValueError("Membership requires a 1D array of nonnegative integer row indices")
    return hashlib.sha256("".join(f"{int(i)}\n" for i in values).encode("ascii")).hexdigest()


def _sha256(path: Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _distribution(frame: pd.DataFrame) -> dict:
    counts = frame["rating"].value_counts()
    return {str(r): {"count": int(counts.get(r, 0)),
                     "percentage": round(100 * int(counts.get(r, 0)) / len(frame), 10)}
            for r in RATINGS}


def _export_frames(data: Phase2Data) -> dict[str, pd.DataFrame]:
    frames = {name: getattr(data, name).loc[:, list(EXPORT_COLUMNS)].reset_index(drop=True).copy()
              for name in ("train", "validation", "test")}
    frames["test"]["diagnostic_eligible"] = data.test["row_index"].isin(
        data.test_no_known_overlap["row_index"]
    ).to_numpy(dtype=bool)
    return frames


def _write_gzip_tsv(frame: pd.DataFrame, path: Path) -> None:
    # An empty embedded filename avoids leaking the random staging path into gzip.
    with Path(path).open("xb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as text:
                frame.to_csv(text, sep="\t", index=False, lineterminator="\n",
                             quoting=csv.QUOTE_MINIMAL, quotechar='"', doublequote=True)


def _read_export(path: Path, *, test: bool = False) -> pd.DataFrame:
    dtypes = {"row_index": "int64", "review_id": "int64", "rating": "int64", "text": str}
    if test:
        dtypes["diagnostic_eligible"] = str
    frame = pd.read_csv(path, sep="\t", encoding="utf-8", compression="gzip",
                        keep_default_na=False, dtype=dtypes)
    expected = [*EXPORT_COLUMNS, *(["diagnostic_eligible"] if test else [])]
    if frame.columns.tolist() != expected:
        raise ValueError(f"Unexpected export schema: {path.name}")
    if test:
        if not frame["diagnostic_eligible"].isin(["True", "False"]).all():
            raise ValueError("Diagnostic eligibility must serialize as True or False")
        frame["diagnostic_eligible"] = frame["diagnostic_eligible"].eq("True")
    return frame


def _split_details(frame: pd.DataFrame, path: Path | None = None) -> dict:
    details = {"rows": len(frame), "class_distribution": _distribution(frame),
               "ordered_row_index_sha256": membership_fingerprint(frame["row_index"])}
    if path is not None:
        details.update(file=path.name, sha256=_sha256(path), bytes=path.stat().st_size)
    return details


def _schema() -> dict:
    return {
        "columns": {name: [*EXPORT_COLUMNS, *(["diagnostic_eligible"] if name == "test" else [])]
                    for name in ("train", "validation", "test")},
        "dtypes": {"row_index": "int64", "review_id": "int64", "rating": "int64",
                   "text": "string", "diagnostic_eligible": "bool"},
        "serialization": {"encoding": "utf-8", "separator": "\t", "lineterminator": "\n",
                          "index": False, "quoting": "QUOTE_MINIMAL", "quotechar": '"',
                          "doublequote": True, "gzip_mtime": 0,
                          "gzip_filename": "", "gzip_compresslevel": 9},
    }


def _check_handoff_folder(folder: Path) -> None:
    if not folder.is_dir() or {p.name for p in folder.iterdir()} != set(HANDOFF_FILES):
        raise ValueError("Handoff must contain exactly the three datasets and split_manifest.json")
    if any(not p.is_file() or p.is_symlink() for p in folder.iterdir()):
        raise ValueError("Handoff entries must be regular files")


def validate_handoff(folder: Path, data: Phase2Data | None = None) -> dict:
    """Verify bytes, order, ratings, grouping, diagnostics, and optional memory parity."""
    folder = Path(folder)
    _check_handoff_folder(folder)
    manifest = json.loads((folder / "split_manifest.json").read_text(encoding="utf-8"))
    if (manifest["format_version"] != 1 or manifest["sizes"] != EXPECTED_COUNTS
            or manifest["schema"] != _schema() or manifest["allowed_ratings"] != list(RATINGS)
            or manifest["class_mapping"] != {str(r): r for r in RATINGS}
            or manifest["input_features"] != ["text"] or manifest["target"] != "rating"
            or (manifest["split_method"]["name"], manifest["split_method"]["seed"],
                manifest["split_method"]["n_splits"], manifest["split_method"]["fold"])
            != ("StratifiedGroupKFold", 42, 5, 0)):
        raise ValueError("Unexpected manifest contract")
    frames = {}
    for name in ("train", "validation", "test"):
        path = folder / f"{name}.tsv.gz"
        if _sha256(path) != manifest["splits"][name]["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {path.name}")
        frame = _read_export(path, test=name == "test")
        _rating_array(frame["rating"].to_numpy(), name)
        if (set(frame["rating"]) != set(RATINGS) or not frame["row_index"].is_unique
                or not frame["row_index"].between(0, 63_256).all()
                or frame["review_id"].lt(0).any() or len(frame) != EXPECTED_COUNTS[name]
                or _split_details(frame, path) != manifest["splits"][name]):
            raise ValueError(f"Invalid data or split metadata: {name}")
        frames[name] = frame
    train, validation, test = (frames[n] for n in ("train", "validation", "test"))
    for key in ("row_index", "review_id", "text"):
        if set(train[key]) & set(validation[key]):
            raise ValueError(f"Exported development leakage through {key}")
    pool = pd.concat([train, validation], ignore_index=True)
    if (pool["row_index"].isin(test["row_index"]).any()
            or pool["text"].str.strip().eq("").any()):
        raise ValueError("Invalid development/test row membership or blank development text")
    groups = _existing_definitions()["linked_review_groups"](pool["review_id"], pool["text"])
    if set(groups[:len(train)]) & set(groups[len(train):]):
        raise ValueError("Exported linked groups span training and validation")
    if int(len(set(groups))) != manifest["split_method"]["groups"]:
        raise ValueError("Exported linked group count differs from preparation")
    overlap, matched = overlap_report(test, pool)
    if not np.array_equal(test["diagnostic_eligible"].to_numpy(), (~matched).to_numpy()):
        raise ValueError("Diagnostic eligibility differs from known ID/text overlap")
    diagnostic = test.loc[test["diagnostic_eligible"]]
    if (len(diagnostic) != EXPECTED_COUNTS["diagnostic_test"]
            or _split_details(diagnostic) != manifest["diagnostic"]["membership"]
            or overlap != manifest["official_test_overlap"]["counts"]
            or membership_fingerprint(test["row_index"]) != manifest["official_test_membership_sha256"]):
        raise ValueError("Diagnostic or official-test membership metadata mismatch")
    if data is not None:
        verify_handoff_counts(data)
        for name, expected in _export_frames(data).items():
            pd.testing.assert_frame_equal(frames[name], expected)
        if manifest["input_sha256"] != data.summary["input_sha256"]:
            raise ValueError("Source fingerprints differ from preparation")
    return manifest


def _verify_source_inputs(data: Phase2Data, data_dir: Path) -> None:
    for name, expected in data.summary["input_sha256"].items():
        if _sha256(Path(data_dir) / name) != expected:
            raise ValueError(f"Dataset source changed since preparation: {name}")


def export_handoff(data: Phase2Data, folder: Path = DEFAULT_HANDOFF,
                   *, data_dir: Path = DEFAULT_DATA) -> dict:
    """Validate staged output, then publish once; identical reruns never overwrite."""
    sizes = verify_handoff_counts(data)
    folder = Path(folder).absolute()
    if folder.is_symlink() or folder.is_junction() or folder.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("Handoff must be a real folder outside the Git repository")
    if folder.exists():
        _check_handoff_folder(folder)
    if not folder.parent.is_dir():
        raise FileNotFoundError(f"Handoff parent folder does not exist: {folder.parent}")
    _verify_source_inputs(data, data_dir)
    # Only these newly generated temporary files are cleaned up on failure.
    with TemporaryDirectory(prefix=".phase2_handoff_", dir=folder.parent) as temporary:
        staging = Path(temporary).resolve()
        if staging.parent != folder.parent.resolve():
            raise ValueError("Unexpected staging location")
        frames = _export_frames(data)
        for name, frame in frames.items():
            path = staging / f"{name}.tsv.gz"
            _write_gzip_tsv(frame, path)
            pd.testing.assert_frame_equal(_read_export(path, test=name == "test"), frame)
        overlap = data.summary["official_test_overlap_with_pool"]
        manifest = {
            "format_version": 1, "dataset": "LABR official five-class unbalanced",
            "allowed_ratings": list(RATINGS), "class_mapping": {str(r): r for r in RATINGS},
            "input_features": ["text"], "target": "rating",
            "provenance_only": ["row_index", "review_id"],
            "row_index_definition": "Zero-based position in original reviews.tsv",
            "membership_hash_definition": "SHA-256 of ASCII decimal row_index values, one per LF, including final LF",
            "input_sha256": data.summary["input_sha256"],
            "implementation_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): _sha256(p)
                                      for p in (ROOT / "labr_eda_preprocessing.ipynb", Path(__file__).resolve())},
            "software": {"python": platform.python_version(), "zlib": zlib.ZLIB_RUNTIME_VERSION,
                         **{name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn")}},
            "sizes": sizes, "cleaning_exclusions": data.summary["excluded_training"],
            "cleaning": {"policy": "Approved notebook normalization; no truncation or stopword removal",
                         "training_only_exclusions": True,
                         "quality_before_exclusions": data.summary["official_training_quality"],
                         "quality_by_prepared_split": data.summary["splits"]},
            "split_method": data.summary["split_method"],
            "splits": {name: _split_details(frame, staging / f"{name}.tsv.gz")
                       for name, frame in frames.items()},
            "official_test_membership_sha256": membership_fingerprint(np.asarray(data.official_test_ids)),
            "official_training_membership_sha256": membership_fingerprint(np.asarray(data.official_train_ids)),
            "diagnostic": {"subset_of": "test", "selection": "diagnostic_eligible == True",
                           "membership": _split_details(frames["test"].loc[frames["test"]["diagnostic_eligible"]])},
            "official_test_overlap": {
                "comparison": "Cleaned training pool (training + validation), not excluded training rows",
                "criteria": ["same review_id", "identical nonblank cleaned text"], "counts": overlap,
                "both_criteria_matches": overlap["review_id_matches"] + overlap["cleaned_text_matches"] - overlap["any_known_matches"],
            },
            "schema": _schema(), "limitations": data.summary["limitations"],
            "training_validation_shared": {"row_indices": 0, "review_ids": 0, "cleaned_texts": 0, "linked_groups": 0},
        }
        (staging / "split_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8", newline="\n",
        )
        validate_handoff(staging, data)
        _verify_source_inputs(data, data_dir)
        if folder.exists():
            validate_handoff(folder, data)
            if any(_sha256(staging / name) != _sha256(folder / name) for name in HANDOFF_FILES):
                raise FileExistsError("Existing handoff differs; nothing was overwritten")
        else:
            staging.rename(folder)
    return validate_handoff(folder, data)


def evaluate_ratings(y_true, y_pred) -> dict:
    """Phase 2 extension of the team's evaluation contract (true rows/pred columns)."""
    truth, predicted = _rating_array(y_true, "truth"), _rating_array(y_pred, "predictions")
    if len(truth) != len(predicted):
        raise ValueError("Truth and predictions have different lengths")
    counts = confusion_matrix(truth, predicted, labels=RATINGS)
    return {
        "n": len(truth), "labels": list(RATINGS),
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, labels=RATINGS, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(truth, predicted, labels=RATINGS, average="weighted", zero_division=0)),
        "support": counts.sum(axis=1).tolist(), "confusion_matrix": counts.tolist(),
    }


def make_naive_bayes(*, alpha: float = 1., fit_prior: bool = False, min_df: int = 2) -> Pipeline:
    """Unfitted text-only NB; False gives uniform priors over all observed ratings."""
    if not np.isfinite(alpha) or alpha <= 0 or not isinstance(fit_prior, bool):
        raise ValueError("Use positive finite alpha and boolean fit_prior")
    if not isinstance(min_df, int) or isinstance(min_df, bool) or min_df < 1:
        raise ValueError("min_df must be a positive integer")
    return Pipeline([
        ("tfidf", TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2),
                                  min_df=min_df, lowercase=False, sublinear_tf=True)),
        ("nb", MultinomialNB(alpha=alpha, fit_prior=fit_prior)),
    ])


def select_naive_bayes(data: Phase2Data, *, alphas=(.01, .1, 1.)) -> tuple[Pipeline, pd.DataFrame]:
    """Optional training API: select only on validation; never score test here.

    This is deliberately not invoked by the validation CLI or real-data tests.
    Compare learned priors against five-class uniform priors for imbalance.
    """
    validate_splits(data)
    trials, best_model, best_score = [], None, -np.inf
    for alpha in sorted(set(alphas)):
        for fit_prior in (False, True):
            model = make_naive_bayes(alpha=alpha, fit_prior=fit_prior)
            model.fit(data.train["text"], data.train["rating"])
            if not np.array_equal(model.classes_, RATINGS):
                raise ValueError("NB must learn all five ratings")
            scores = evaluate_ratings(data.validation["rating"], model.predict(data.validation["text"]))
            trials.append({"alpha": alpha, "fit_prior": fit_prior, **scores})
            if scores["macro_f1"] > best_score:
                best_model, best_score = model, scores["macro_f1"]
    if best_model is None:
        raise ValueError("At least one alpha is required")
    return best_model, pd.DataFrame(trials).sort_values("macro_f1", ascending=False, kind="stable")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate five-class LABR preprocessing and optionally export the shared handoff; no training")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--export-handoff", action="store_true")
    parser.add_argument("--handoff-dir", type=Path, default=DEFAULT_HANDOFF)
    args = parser.parse_args()
    prepared = prepare_data(args.data_dir)
    if args.export_handoff:
        exported = export_handoff(prepared, args.handoff_dir, data_dir=args.data_dir)
        print(json.dumps({"handoff": str(args.handoff_dir), "status": "PASS", **exported}, ensure_ascii=False, indent=2))
    else:
        print(json.dumps({"preprocessing_and_splits": "verified", **prepared.summary}, ensure_ascii=False, indent=2))

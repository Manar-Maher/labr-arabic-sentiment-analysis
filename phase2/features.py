"""Member 3's exact word features, with frozen-data and artifact alignment checks.

load_features reads existing artifacts; reproduce_features is explicit, fits
training only, and returns in-memory results. Neither function writes files.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from .preprocessing import RATINGS, SHARED_DATA, load_shared_data

SPLITS = ("train", "validation", "test")
PHASE2 = Path(__file__).resolve().parent


def make_vectorizer(representation="tfidf"):
    """Exact settings from member3_feature_extraction.ipynb, code cell 2."""
    params = dict(analyzer="word", token_pattern=r"(?u)\b\w+\b",
                  ngram_range=(1, 2), min_df=2, lowercase=False)
    if representation == "tfidf":
        return TfidfVectorizer(**params, sublinear_tf=True)
    if representation == "bow":
        return CountVectorizer(**params)
    raise ValueError("representation must be 'tfidf' or 'bow'")


def validate_feature_matrix(matrix, frame, row_indices, *, n_features=None):
    """Reject misordered, nonfinite, negative or incompatible sparse features."""
    indices = np.asarray(row_indices)
    if (indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer)
            or (indices < 0).any() or len(np.unique(indices)) != len(indices)
            or not np.array_equal(indices, frame["row_index"].to_numpy())):
        raise ValueError("Feature row indices must exactly match the frozen split order")
    if (not sparse.issparse(matrix) or matrix.ndim != 2 or matrix.shape[0] != len(frame)
            or matrix.shape[1] == 0 or (n_features is not None and matrix.shape[1] != n_features)):
        raise ValueError("Feature matrix must be sparse with aligned rows and columns")
    values = matrix.tocsr().data
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Feature values must be finite and nonnegative")
    return matrix


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_features(representation="tfidf", *, folder=None, data_folder=SHARED_DATA):
    """Load and validate Member 3's matrices and ordered row-index sidecars.

    Checks every recorded artifact hash, dataset binding, feature definition,
    matrix statistic and row order. Does not unpickle or refit a vectorizer.
    The returned diagnostic_test is an in-memory subset of official test.
    """
    vectorizer = make_vectorizer(representation)
    folder = Path(folder) if folder is not None else PHASE2 / f"shared_{representation}"
    frames = load_shared_data(data_folder)
    manifest = json.loads((Path(data_folder) / "split_manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((folder / "features_summary.json").read_text(encoding="utf-8"))
    expected = {key: vectorizer.get_params()[key] for key in (
        "analyzer", "token_pattern", "ngram_range", "min_df", "lowercase",
        *(["sublinear_tf"] if representation == "tfidf" else []))}
    expected["ngram_range"] = list(expected["ngram_range"])
    required = {f"{representation}_vectorizer.joblib",
                *(f"X_{split}.npz" for split in SPLITS),
                *(f"{split}_row_index.csv" for split in SPLITS)}
    if (summary["representation"] != representation or summary["ratings"] != list(RATINGS)
            or summary["fitted_on"] != "phase2/shared_data/train.tsv.gz"
            or summary["vectorizer_params"] != expected
            or summary["split_sha256"] != {s: manifest["splits"][s]["sha256"] for s in SPLITS}
            or set(summary["sha256"]) != required
            or summary["diagnostic_rows"] != int(frames["test"]["diagnostic_eligible"].sum())):
        raise ValueError("Feature summary differs from the frozen dataset or notebook settings")
    for name in sorted(required):
        if _sha256(folder / name) != summary["sha256"][name]:
            raise ValueError(f"Feature artifact SHA-256 mismatch: {name}")
    matrices, width = {}, None
    for split in SPLITS:
        sidecar = pd.read_csv(folder / f"{split}_row_index.csv", dtype={"row_index": "int64"})
        if sidecar.columns.tolist() != ["row_index"]:
            raise ValueError(f"Unexpected feature index schema: {split}")
        matrix = sparse.load_npz(folder / f"X_{split}.npz").tocsr()
        validate_feature_matrix(matrix, frames[split], sidecar["row_index"], n_features=width)
        width = matrix.shape[1]
        stats = {"shape": list(matrix.shape), "nnz": int(matrix.nnz),
                 "empty_rows": int((matrix.getnnz(axis=1) == 0).sum())}
        if stats != summary["matrices"][split]:
            raise ValueError(f"Feature matrix statistics differ: {split}")
        matrices[split] = matrix
    matrices["diagnostic_test"] = matrices["test"][frames["test"]["diagnostic_eligible"].to_numpy()]
    return matrices


def reproduce_features(representation="tfidf", *, data_folder=SHARED_DATA):
    """Explicit training-only reproduction; return (vectorizer, sparse matrices).

    Never cleans, resplits, drops zero-feature rows, or overwrites artifacts.
    """
    frames = load_shared_data(data_folder)
    vectorizer = make_vectorizer(representation)
    matrices = {"train": vectorizer.fit_transform(frames["train"]["text"]).tocsr()}
    for split in ("validation", "test"):
        matrices[split] = vectorizer.transform(frames[split]["text"]).tocsr()
    for split in SPLITS:
        validate_feature_matrix(matrices[split], frames[split], frames[split]["row_index"],
                                n_features=len(vectorizer.vocabulary_))
    matrices["diagnostic_test"] = matrices["test"][frames["test"]["diagnostic_eligible"].to_numpy()]
    return vectorizer, matrices

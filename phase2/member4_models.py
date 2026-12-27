"""Member 4 | Phase 2 Decision Tree and XGBoost for exact ratings 1-5.

Each model is trained once with one fixed configuration (no search). The settings
start from the best Phase 1 models and are adjusted for five imbalanced classes.
Run from the repository root:

    python phase2/member4_models.py dt
    python phase2/member4_models.py xgb
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.feature_selection import chi2
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_class_weight

PHASE2 = Path(__file__).resolve().parent
OUT = PHASE2 / "member4_results"
SEED = 42
RATINGS = np.arange(1, 6)
K_FEATURES = {"dt": 5_000, "xgb": 10_000}
# Balanced weights are raised to this power: 0 = unweighted, 1 = fully balanced.
# 0.5 lifts the rare ratings 1-2 without flooding them with false positives.
WEIGHT_POWER = {"dt": 1.0, "xgb": 0.5}
DT_PARAMS = dict(criterion="gini", splitter="best", max_depth=60, min_samples_leaf=5,
                 min_samples_split=20, max_features=0.3, ccp_alpha=1e-5)
XGB_PARAMS = dict(n_estimators=300, learning_rate=0.15, max_depth=6, min_child_weight=2.5,
                  subsample=0.8, colsample_bytree=0.3, reg_lambda=4.0, reg_alpha=0.01,
                  max_bin=64)
EARLY_STOPPING = 25


def load_split(split: str):
    """Shared TF-IDF matrix and rating frame, with the row order checked."""
    X = load_npz(PHASE2 / "shared_tfidf" / f"X_{split}.npz").tocsr()
    frame = pd.read_csv(PHASE2 / "shared_data" / f"{split}.tsv.gz", sep="\t",
                        keep_default_na=False).drop(columns="text")
    ids = pd.read_csv(PHASE2 / "shared_tfidf" / f"{split}_row_index.csv")["row_index"]
    if X.shape[0] != len(frame) or not np.array_equal(ids, frame["row_index"]):
        raise ValueError(f"{split}: feature rows do not match the shared data")
    return X, frame


def top_features(X_train, y_train, k: int) -> np.ndarray:
    """The k best columns by chi-squared against the five ratings, train only."""
    scores = np.nan_to_num(chi2(X_train, y_train)[0], nan=0.0)
    return np.sort(np.argsort(-scores, kind="stable")[:k])


def class_weights(y_train, power: float) -> dict[int, float]:
    weights = compute_class_weight("balanced", classes=RATINGS, y=y_train) ** power
    return dict(zip(RATINGS.tolist(), weights.tolist()))


def predict_ratings(which: str, model, X) -> np.ndarray:
    """Predicted rating 1-5 (XGBoost is trained on 0-4)."""
    return model.predict(X).astype(int) + (1 if which == "xgb" else 0)


def load_model(which: str):
    """Return (fitted model, selected feature indices)."""
    idx = np.load(OUT / "models" / f"{which}_feature_indices.npy")
    if which == "dt":
        return joblib.load(OUT / "models" / "decision_tree.joblib"), idx
    import xgboost as xgb

    model = xgb.XGBClassifier()
    model.load_model(OUT / "models" / "xgboost.ubj")
    return model, idx


def train(which: str) -> None:
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    X_tr, frame = load_split("train")
    y_tr = frame["rating"].to_numpy()
    idx = top_features(X_tr, y_tr, K_FEATURES[which])
    weights = class_weights(y_tr, WEIGHT_POWER[which])
    np.save(OUT / "models" / f"{which}_feature_indices.npy", idx)
    print(f"[{which}] fitting on {len(y_tr):,} rows x {len(idx):,} features", flush=True)

    start = time.time()
    if which == "dt":
        model = DecisionTreeClassifier(class_weight=weights, random_state=SEED, **DT_PARAMS)
        model.fit(X_tr[:, idx], y_tr)
        info = {"params": DT_PARAMS, "depth": int(model.get_depth()), "n_leaves": int(model.get_n_leaves())}
        joblib.dump(model, OUT / "models" / "decision_tree.joblib", compress=3)
    else:
        import xgboost as xgb

        X_va, valid = load_split("validation")
        model = xgb.XGBClassifier(objective="multi:softprob", eval_metric="mlogloss", tree_method="hist",
                                  early_stopping_rounds=EARLY_STOPPING, n_jobs=8, random_state=SEED,
                                  **XGB_PARAMS)
        model.fit(X_tr[:, idx], y_tr - 1, sample_weight=np.vectorize(weights.get)(y_tr), verbose=10,
                  eval_set=[(X_va[:, idx], valid["rating"].to_numpy() - 1)])
        info = {"params": XGB_PARAMS, "rounds_used": int(model.best_iteration) + 1}
        model.save_model(OUT / "models" / "xgboost.ubj")
    info.update(model=which, k_features=len(idx), class_weights=weights, seed=SEED,
                fit_seconds=round(time.time() - start, 1))
    (OUT / "models" / f"{which}_fit.json").write_text(json.dumps(info, indent=2))
    print(f"[{which}] done {info}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("dt", "xgb"):
        raise SystemExit("usage: python phase2/member4_models.py dt|xgb")
    train(sys.argv[1])

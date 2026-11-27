"""Member 4 | Hyperparameter search for Decision Tree and XGBoost.

Run from the repository root:

    python member4_tuning.py dt      # Decision Tree search
    python member4_tuning.py xgb     # XGBoost search

Both searches use Member 3's shared TF-IDF features and choose settings by
validation macro-F1 only. Test is never touched here. Trials are stored in
~/labr_member4/optuna_member4.db (outside OneDrive), so an interrupted search
resumes where it stopped when rerun. Progress is appended to
member4_results/tuning_log.txt. member4_decision_tree_xgboost.ipynb refits the best
settings and evaluates them with labr_evaluation.py.

Imbalance handling (negative = label 0 is ~16% of every split):
- class weighting is a searched hyperparameter (none, "balanced", or a custom
  negative-class weight), and
- the decision threshold on P(positive) is tuned on validation for every trial
  instead of being fixed at 0.5.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from scipy.sparse import load_npz
from sklearn.feature_selection import chi2
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
FEATURE_DIR = ROOT / "shared_tfidf"
OUT_DIR = ROOT / "member4_results"
# Kept outside OneDrive: OneDrive briefly locks files while syncing, which can
# break a SQLite database that is written after every trial.
DB_PATH = Path.home() / "labr_member4" / "optuna_member4.db"
STORAGE = f"sqlite:///{DB_PATH.as_posix()}"
SEED = 42
K_CHOICES = (2_000, 5_000, 10_000, 20_000, 50_000)
# XGBoost cost grows with feature count and tree count; 50k features with
# thousands of trees takes ~25 min per trial on CPU, so its search is capped.
XGB_K_CHOICES = (2_000, 5_000, 10_000, 20_000)
XGB_MAX_TREES = 1_500
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)

N_TRIALS = {"dt": 300, "xgb": 10}  # XGBoost trials take 2-15 min each on CPU
LOG_FILE = OUT_DIR / "tuning_log.txt"


def log(msg: str) -> None:
    """Print and append to member4_results/tuning_log.txt so progress can be watched live."""
    line = f"{time.strftime('%H:%M:%S')}  {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


# ---------------------------------------------------------------- data
def load_labels() -> pd.Series:
    """row_index -> label from Member 1's cleaned files (row_index is unique across both)."""
    parts = [
        pd.read_csv(ROOT / "preprocessed" / name, sep="\t", keep_default_na=False,
                    usecols=["row_index", "label"])
        for name in ("labr_train.tsv.gz", "labr_test.tsv.gz")
    ]
    labels = pd.concat(parts).set_index("row_index")["label"]
    assert labels.index.is_unique
    return labels


def load_split(split: str, labels: pd.Series):
    """Load one shared TF-IDF split, check its row order against Member 2's frozen membership."""
    X = load_npz(FEATURE_DIR / f"X_{split}.npz").tocsr()
    ids = pd.read_csv(FEATURE_DIR / f"{split}_row_index.csv")["row_index"].to_numpy()
    membership = pd.read_csv(ROOT / "shared_splits" / "split_membership.csv")
    frozen = (membership[membership["split"] == split]
              .sort_values("split_position")["row_index"].to_numpy())
    assert np.array_equal(ids, frozen), f"{split}: feature rows do not match split_membership.csv"
    assert X.shape[0] == len(ids)
    return X, labels.loc[ids].to_numpy().astype(int), ids


def chi2_order(X_train, y_train) -> np.ndarray:
    """Feature indices ranked by chi-squared score on the training split only."""
    scores, _ = chi2(X_train, y_train)
    return np.argsort(-np.nan_to_num(scores, nan=0.0), kind="stable")


def select(order: np.ndarray, k: int) -> np.ndarray:
    return np.sort(order[:k])


# ---------------------------------------------------------------- metrics
def best_threshold(y_true, p_pos) -> tuple[float, float]:
    """Threshold on P(positive) that maximises macro-F1; ties go to the one closest to 0.5."""
    best_t, best_f1 = 0.5, -1.0
    for t in THRESHOLDS:
        f1 = f1_score(y_true, (p_pos >= t).astype(int), average="macro", zero_division=0)
        if f1 > best_f1 + 1e-12 or (abs(f1 - best_f1) <= 1e-12 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_t, best_f1 = float(t), float(f1)
    return best_t, best_f1


def class_weight_from(trial: optuna.Trial):
    mode = trial.suggest_categorical("class_weight_mode", ["none", "balanced", "custom"])
    if mode == "none":
        return None, 1.0
    if mode == "balanced":
        return "balanced", None
    w = trial.suggest_float("neg_weight", 1.5, 10.0, log=True)
    return {0: w, 1: 1.0}, w


# ---------------------------------------------------------------- objectives
def make_dt_objective(X_tr, y_tr, X_va, y_va, order):
    cache: dict[int, tuple] = {}

    def objective(trial: optuna.Trial) -> float:
        k = trial.suggest_categorical("k_features", list(K_CHOICES))
        if k not in cache:
            idx = select(order, k)
            cache[k] = (X_tr[:, idx], X_va[:, idx])
        Xt, Xv = cache[k]

        class_weight, _ = class_weight_from(trial)
        params = dict(
            criterion=trial.suggest_categorical("criterion", ["gini", "entropy"]),
            splitter=trial.suggest_categorical("splitter", ["best", "random"]),
            max_depth=(None if trial.suggest_categorical("depth_limited", [False, True]) is False
                       else trial.suggest_int("max_depth", 5, 300, log=True)),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 200, log=True),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 100, log=True),
            max_features=trial.suggest_categorical("max_features", ["all", "sqrt", "log2", "0.3"]),
            ccp_alpha=(0.0 if not trial.suggest_categorical("prune", [False, True])
                       else trial.suggest_float("ccp_alpha", 1e-6, 1e-3, log=True)),
        )
        params["max_features"] = {"all": None, "0.3": 0.3}.get(params["max_features"], params["max_features"])

        model = DecisionTreeClassifier(class_weight=class_weight, random_state=SEED, **params)
        model.fit(Xt, y_tr)
        p = model.predict_proba(Xv)[:, 1]
        t, f1 = best_threshold(y_va, p)
        trial.set_user_attr("threshold", t)
        trial.set_user_attr("val_macro_f1_at_0.5",
                            float(f1_score(y_va, (p >= 0.5).astype(int), average="macro")))
        trial.set_user_attr("n_leaves", int(model.get_n_leaves()))
        trial.set_user_attr("depth", int(model.get_depth()))
        return f1

    return objective


def make_xgb_objective(X_tr, y_tr, X_va, y_va, order, n_jobs: int):
    import xgboost as xgb

    cache: dict[int, tuple] = {}
    n_neg, n_pos = int((y_tr == 0).sum()), int((y_tr == 1).sum())

    def objective(trial: optuna.Trial) -> float:
        k = trial.suggest_categorical("k_features", list(XGB_K_CHOICES))
        if k not in cache:
            idx = select(order, k)
            cache[k] = (X_tr[:, idx], X_va[:, idx])
        Xt, Xv = cache[k]

        # The minority class is label 0, so up-weighting negatives means scale_pos_weight < 1.
        mode = trial.suggest_categorical("class_weight_mode", ["none", "balanced", "custom"])
        if mode == "none":
            neg_weight = 1.0
        elif mode == "balanced":
            neg_weight = n_pos / n_neg
        else:
            neg_weight = trial.suggest_float("neg_weight", 1.5, 10.0, log=True)

        params = dict(
            n_estimators=XGB_MAX_TREES,
            learning_rate=trial.suggest_float("learning_rate", 0.05, 0.3, log=True),
            max_depth=trial.suggest_int("max_depth", 3, 10),
            min_child_weight=trial.suggest_float("min_child_weight", 0.5, 20.0, log=True),
            gamma=trial.suggest_float("gamma", 1e-3, 5.0, log=True),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            scale_pos_weight=1.0 / neg_weight,
            tree_method="hist",
            eval_metric="logloss",
            early_stopping_rounds=40,
            n_jobs=n_jobs,
            random_state=SEED,
        )
        model = xgb.XGBClassifier(**params)
        model.fit(Xt, y_tr, eval_set=[(Xv, y_va)], verbose=False)
        p = model.predict_proba(Xv, iteration_range=(0, model.best_iteration + 1))[:, 1]
        t, f1 = best_threshold(y_va, p)
        trial.set_user_attr("threshold", t)
        trial.set_user_attr("neg_weight_used", float(neg_weight))
        trial.set_user_attr("n_estimators", int(model.best_iteration + 1))
        trial.set_user_attr("val_macro_f1_at_0.5",
                            float(f1_score(y_va, (p >= 0.5).astype(int), average="macro")))
        return f1

    return objective


# ---------------------------------------------------------------- refit helpers
def dt_from_params(params: dict) -> DecisionTreeClassifier:
    """Rebuild the Decision Tree exactly as a tuning trial configured it."""
    mode = params["class_weight_mode"]
    class_weight = {"none": None, "balanced": "balanced"}.get(mode, {0: params.get("neg_weight"), 1: 1.0})
    max_features = {"all": None, "0.3": 0.3}.get(params["max_features"], params["max_features"])
    return DecisionTreeClassifier(
        criterion=params["criterion"],
        splitter=params["splitter"],
        max_depth=params["max_depth"] if params["depth_limited"] else None,
        min_samples_split=params["min_samples_split"],
        min_samples_leaf=params["min_samples_leaf"],
        max_features=max_features,
        ccp_alpha=params["ccp_alpha"] if params["prune"] else 0.0,
        class_weight=class_weight,
        random_state=SEED,
    )


def xgb_from_params(params: dict, user_attrs: dict, n_jobs: int = 8):
    """Rebuild XGBoost with the tuned settings and the early-stopped tree count."""
    import xgboost as xgb

    return xgb.XGBClassifier(
        n_estimators=user_attrs["n_estimators"],
        learning_rate=params["learning_rate"],
        max_depth=params["max_depth"],
        min_child_weight=params["min_child_weight"],
        gamma=params["gamma"],
        subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        reg_lambda=params["reg_lambda"],
        reg_alpha=params["reg_alpha"],
        scale_pos_weight=1.0 / user_attrs["neg_weight_used"],
        tree_method="hist",
        eval_metric="logloss",
        n_jobs=n_jobs,
        random_state=SEED,
    )


# ---------------------------------------------------------------- main
def main(which: str) -> None:
    OUT_DIR.mkdir(exist_ok=True)
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    log(f"[{which}] loading shared TF-IDF features and ranking them with chi2 on train")
    labels = load_labels()
    X_tr, y_tr, _ = load_split("train", labels)
    X_va, y_va, _ = load_split("validation", labels)
    order = chi2_order(X_tr, y_tr)

    if which == "dt":
        objective = make_dt_objective(X_tr, y_tr, X_va, y_va, order)
        n_parallel = 6  # sklearn tree building releases the GIL
    elif which == "xgb":
        objective = make_xgb_objective(X_tr, y_tr, X_va, y_va, order, n_jobs=8)
        n_parallel = 1  # each XGBoost fit already uses every core
    else:
        raise SystemExit("usage: python member4_tuning.py dt|xgb")

    study = optuna.create_study(
        study_name=f"member4_{which}", storage=STORAGE, load_if_exists=True,
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED, multivariate=True),
    )
    done = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    remaining = max(0, N_TRIALS[which] - done)
    log(f"[{which}] {done}/{N_TRIALS[which]} trials already complete, running {remaining} more")
    start = time.time()

    def report(study, trial):
        if trial.value is None:
            log(f"[{which}] trial {trial.number:3d}  {trial.state.name}")
            return
        finished = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
        secs = trial.duration.total_seconds() if trial.duration else float("nan")
        log(f"[{which}] trial {trial.number:3d} ({finished}/{N_TRIALS[which]})  "
            f"val macro-F1 {trial.value:.4f}  best {study.best_value:.4f}  "
            f"k={trial.params['k_features']:>6}  took {secs:5.0f}s  "
            f"elapsed {(time.time() - start) / 60:5.1f} min")

    if remaining:
        study.optimize(objective, n_trials=remaining, n_jobs=n_parallel, callbacks=[report],
                       catch=(MemoryError,))

    trials = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs", "duration", "state"))
    trials.to_csv(OUT_DIR / f"{which}_tuning_trials.csv", index=False)
    best = study.best_trial
    summary = {"study": study.study_name, "best_trial": best.number,
               "val_macro_f1": best.value, "params": best.params, "user_attrs": best.user_attrs,
               "n_complete_trials": len(trials[trials["state"] == "COMPLETE"])}
    (OUT_DIR / f"{which}_best_params.json").write_text(json.dumps(summary, indent=2))
    log(f"[{which}] DONE. best trial {best.number}, val macro-F1 {best.value:.4f}")
    log(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")

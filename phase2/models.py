"""Unfitted matrix-based interfaces for eight five-rating configurations.

LR and SVM defaults follow the selected Phase 2 notebooks. MNB reuses the
approved factory. RF/CNB reuse Phase 1 model-family defaults; DT/XGBoost are
multiclass starting points, not claims of completed Phase 2 training or tuning.
Importing this module never loads artifacts or fits a model.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.utils.validation import check_is_fitted

from .labr_phase2 import RATINGS, _rating_array, make_naive_bayes

MODEL_FEATURES = {
    "multinomial_nb": "tfidf", "logistic_regression": "tfidf",
    "linear_svm_tfidf": "tfidf", "linear_svm_bow": "bow",
    "decision_tree": "tfidf", "xgboost": "tfidf",
    "random_forest": "tfidf", "complement_nb": "tfidf",
}


class RatingXGBoost(ClassifierMixin, BaseEstimator):
    """Keep public ratings 1–5 while XGBoost internally requires classes 0–4."""
    def __init__(self, params=None):
        self.params = params

    def fit(self, X, y, sample_weight=None):
        ratings = _rating_array(y, "training ratings")
        if set(ratings) != set(RATINGS):
            raise ValueError("XGBoost training requires all five ratings")
        try:
            from xgboost import XGBClassifier
        except ImportError as error:
            raise ImportError("XGBoost training requires the optional xgboost package") from error
        self.estimator_ = XGBClassifier(**(self.params or {}))
        self.estimator_.fit(X, ratings - 1, sample_weight=sample_weight)
        self.classes_ = np.asarray(RATINGS)
        self.n_features_in_ = self.estimator_.n_features_in_
        return self

    def predict(self, X):
        check_is_fitted(self, "estimator_")
        return np.asarray(self.estimator_.predict(X), dtype=np.int64) + 1

    def predict_proba(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(X)


def make_model(name, **overrides):
    """Return an unfitted estimator; overrides are explicit, never tuned here.

    The BoW SVM normalizes counts to L2, exactly as Member 3's notebook does.
    Raw shared BoW matrices themselves remain unchanged.
    """
    if name not in MODEL_FEATURES:
        raise ValueError(f"Unknown model {name!r}; choose from {tuple(MODEL_FEATURES)}")
    if name == "multinomial_nb":
        return clone(make_naive_bayes().named_steps["nb"]).set_params(**overrides)
    if name == "logistic_regression":
        params = dict(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=500,
                      tol=1e-3, random_state=42)
        return LogisticRegression(**(params | overrides))
    if name.startswith("linear_svm_"):
        params = dict(C=0.1, class_weight="balanced", dual=False, tol=1e-3,
                      max_iter=3000, random_state=42)
        model = LinearSVC(**(params | overrides))
        return make_pipeline(Normalizer(norm="l2"), model) if name == "linear_svm_bow" else model
    if name == "decision_tree":
        return DecisionTreeClassifier(**(dict(class_weight="balanced", random_state=42) | overrides))
    if name == "random_forest":
        params = dict(n_estimators=60, max_depth=40, min_samples_leaf=2,
                      class_weight="balanced", random_state=42, n_jobs=2)
        return RandomForestClassifier(**(params | overrides))
    if name == "complement_nb":
        return ComplementNB(**(dict(alpha=1.0) | overrides))
    params = dict(objective="multi:softprob", num_class=5, eval_metric="mlogloss",
                  tree_method="hist", n_estimators=100, random_state=42, n_jobs=2) | overrides
    if params["objective"] != "multi:softprob" or params["num_class"] != 5 or "scale_pos_weight" in params:
        raise ValueError("Use five-class soft probabilities and sample weights, not binary class weighting")
    return RatingXGBoost(params=params)


def fit_model(name, X_train, y_train, **overrides):
    """Explicit training API; do not call on validation or test data.

    CNB and XGBoost receive training-only balanced sample weights. Other
    factories use class weights or the approved MNB uniform-prior setting.
    No tuning, model persistence, test evaluation or automatic invocation.
    """
    ratings = _rating_array(y_train, "training ratings")
    if set(ratings) != set(RATINGS) or X_train.shape[0] != len(ratings):
        raise ValueError("Training requires aligned rows and all five ratings")
    model = make_model(name, **overrides)
    if name in ("complement_nb", "xgboost"):
        model.fit(X_train, ratings, sample_weight=compute_sample_weight("balanced", ratings))
    else:
        model.fit(X_train, ratings)
    return model

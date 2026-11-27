# Member 4 | Shared evaluation, Decision Tree and XGBoost

## Shared evaluation code

`labr_evaluation.py` is the one place where every team model is scored, so all
numbers in the comparison come from the same code. Labels are `0` = negative
(minority, about 16%) and `1` = positive.

```python
from labr_evaluation import evaluate, print_report, plot_confusion_matrix, save_results

result = evaluate(y_test, y_pred, model="Random Forest", split="test", features="TF-IDF")
print_report(result)
plot_confusion_matrix(y_test, y_pred, title="Random Forest - official test", normalize=True)
save_results(result, "member5_results/random_forest_results.csv")
```

| Function | What it does |
| --- | --- |
| `evaluate(y_true, y_pred, model, split, features)` | Returns accuracy, macro F1, macro precision, macro recall, per-class precision/recall/F1/support, and confusion counts `tn, fp, fn, tp` (positive = label 1). Rejects labels other than 0/1 and mismatched lengths. |
| `print_report(result)` | Prints the metrics and a per-class table. |
| `plot_confusion_matrix(y_true, y_pred, normalize=False, save_path=None, ax=None)` | 2×2 matrix with true class on rows. `normalize=True` adds row percentages, which makes errors on the small negative class visible. |
| `subset_by_row_index(row_index, y_true, y_pred, keep_row_index)` | Scores official-test predictions on the no-overlap subset without rerunning the model. |
| `results_table(results)` / `save_results(results, path)` | Combine results into one table. `save_results` appends to a CSV and replaces rows with the same model, features and split, so rerunning a notebook does not duplicate rows. |

Macro F1 averages both classes equally and is the selection metric. Accuracy
alone looks good for a model that ignores the negative class.

**Check.** On Member 3's saved predictions, `evaluate` reproduces every value in
`member3_results/linear_svm_results.csv` (largest difference 1.1e-16), so
Member 3's test metrics are no longer provisional.

## Decision Tree and XGBoost

Both models use Member 3's shared TF-IDF matrices and Member 2's frozen splits.
`member4_tuning.py` checks every matrix's row order against
`shared_splits/split_membership.csv` before training.

**Feature subset.** Tree models split on only a few thousand columns, and fitting
on all 247,204 is 5–20× slower on CPU. Columns are ranked by chi-squared on the
**training split only**, and the number kept (`k_features` in 2,000 to 50,000) is
tuned. TF-IDF values are Member 3's, unchanged; the vectorizer is never refit.

**Imbalance.** Two levers are tuned on validation:

- class weighting: none, `balanced`, or a custom negative-class weight from 1.5 to 10
  (for XGBoost this is `scale_pos_weight < 1`, because the minority is label 0);
- the decision threshold on P(positive), searched from 0.05 to 0.95 for every trial.

SMOTE-style oversampling was not used. Synthetic points in a 247k-dimensional
sparse TF-IDF space are not meaningful, and for trees it mostly duplicates what
class weighting already does.

**Search.** Optuna TPE, seed 42, maximising validation macro F1. Test is never
used for selection.

| | Decision Tree | XGBoost |
| --- | --- | --- |
| Trials | 300 | 10 (each takes 0.5–25 min on CPU) |
| Searched | `k_features`, criterion, splitter, depth limit, `min_samples_split`, `min_samples_leaf`, `max_features`, cost-complexity pruning, class weighting, threshold | `k_features` (2k–20k), learning rate, `max_depth`, `min_child_weight`, `gamma`, `subsample`, `colsample_bytree`, L1/L2, class weighting, threshold; up to 1,500 trees with early stopping on validation log-loss |
| Best | 2,000 features, entropy, random splitter, no depth limit, `min_samples_split=109`, `max_features=0.3`, `ccp_alpha≈1e-5`, negative weight 1.8, threshold 0.42 | 20,000 features, 1,324 trees, lr 0.060, depth 8, `colsample_bytree=0.32`, no class weighting, threshold 0.65 |
| Validation macro F1 | 0.6923 | 0.7684 |

All trials are in `member4_results/dt_tuning_trials.csv` and `xgb_tuning_trials.csv`.

## Results

Tuned thresholds, scored with `labr_evaluation.py`.

| Model | Split | Accuracy | Macro F1 | Macro precision | Macro recall | Neg. F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| XGBoost | validation | 0.8827 | 0.7684 | 0.7892 | 0.7521 | 0.6057 |
| XGBoost | test | 0.8819 | 0.7696 | 0.7906 | 0.7531 | 0.6087 |
| XGBoost | test_no_text_overlap | 0.8782 | 0.7636 | 0.7829 | 0.7483 | 0.5990 |
| Decision Tree | validation | 0.8420 | 0.6923 | 0.7037 | 0.6830 | 0.4776 |
| Decision Tree | test | 0.8437 | 0.7032 | 0.7119 | 0.6958 | 0.4991 |
| Decision Tree | test_no_text_overlap | 0.8364 | 0.6900 | 0.6979 | 0.6832 | 0.4770 |

`member4_results/member4_results.csv` has every metric, including rows at the
default 0.5 threshold.

- XGBoost beats the Decision Tree by about 6.6 macro-F1 points on test; the 95%
  bootstrap intervals do not overlap.
- For XGBoost the threshold mattered more than class weights: 0.65 instead of 0.5
  raised test macro F1 from 0.749 to 0.770.
- The Decision Tree's tuned threshold (0.42) helped on validation but was slightly
  below 0.5 on test (0.7032 vs 0.7061). The tuned value is reported because it
  was chosen on validation.
- XGBoost loses only 0.6 points on `test_no_text_overlap`, the smallest drop of any
  model so far.

## Files

| Path | Contents |
| --- | --- |
| `labr_evaluation.py` | shared evaluation code |
| `member4_tuning.py` | hyperparameter search (`python member4_tuning.py dt` or `xgb`) |
| `member4_decision_tree_xgboost.ipynb` | refits the best settings, evaluates, saves everything below |
| `team_model_evaluation.ipynb` | scores every member's predictions on the same rows (see the main README) |
| `member4_results/models/` | `decision_tree.joblib`, `xgboost.json`, the selected feature indices (`*_feature_indices.npy`) and `*_meta.json` with the threshold and settings |
| `member4_results/member4_predictions.csv` | `row_index, split, label, proba_dt, pred_dt, proba_xgb, pred_xgb` for validation, test and test_no_text_overlap; no review text |
| `member4_results/member4_results.csv` | all metrics, both thresholds |
| `member4_results/*_best_params.json`, `*_tuning_trials.csv`, `optuna_member4.db`, `tuning_log.txt` | search results and history (the XGBoost study contains one unfinished trial from stopping the search at 10; it is ignored) |
| `member4_results/figures/` | confusion matrices, search history, hyperparameter importance |

Load a saved model:

```python
import json, numpy as np, xgboost as xgb
from scipy.sparse import load_npz

meta = json.load(open("member4_results/models/xgboost_meta.json"))
idx = np.load("member4_results/models/" + meta["selected_feature_file"])
model = xgb.XGBClassifier()
model.load_model("member4_results/models/xgboost.json")
X = load_npz("shared_tfidf/X_test.npz")[:, idx]
pred = (model.predict_proba(X)[:, 1] >= meta["threshold"]).astype(int)
```

The Decision Tree works the same way with `joblib.load("member4_results/models/decision_tree.joblib")`.

## Rerun

```sh
python -m pip install numpy pandas scipy scikit-learn matplotlib joblib xgboost optuna notebook
python member4_tuning.py dt     # ~10 min on 8 CPU cores
python member4_tuning.py xgb    # ~1.5 h for 10 trials
```

Then run `member4_decision_tree_xgboost.ipynb` and `team_model_evaluation.ipynb`
from the repository root. Labels come from `preprocessed/`, so the
review-text split CSVs are not needed. The tuning database is written to
`~/labr_member4/optuna_member4.db` (outside cloud-synced folders) and resumes
an interrupted search; the notebook falls back to the copy in `member4_results/`.
Run with scikit-learn 1.6 or newer and xgboost 3.x. These notebooks were run
with Python 3.10, scikit-learn 1.6.1 and xgboost 3.2.0.

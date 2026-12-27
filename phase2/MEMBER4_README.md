# Member 4 — Phase 2 Decision Tree and XGBoost

Predicts the exact rating (1–5, including neutral rating 3) with the two Phase 1 Member 4 models. Both use the frozen Phase 2 splits and Member 3's shared TF-IDF features.

## Method

Each model was trained **once with one fixed configuration**. There was no hyperparameter search. The settings start from the best Phase 1 models and were adjusted by judgement for five classes and a short training time.

| | Decision Tree | XGBoost |
| --- | --- | --- |
| Features (chi-squared, ranked on train only) | 5,000 | 10,000 |
| Main settings | gini, depth ≤ 60, min leaf 5, `max_features=0.3` | 300 rounds, learning rate 0.15, depth 6, `colsample_bytree=0.3` |
| Class imbalance | balanced class weights | square root of the balanced weights |

XGBoost could stop early on validation log-loss but used all 300 rounds, so more rounds might still help. The binary decision threshold from Phase 1 does not apply to five classes; the prediction is the most probable rating.

## Results

Scored with the team's `evaluate_ratings` in `labr_phase2.py`.

| Model | Split | Accuracy | Macro-F1 | Weighted-F1 |
| --- | --- | ---: | ---: | ---: |
| XGBoost | validation | 0.4677 | 0.4030 | 0.4547 |
| XGBoost | test | 0.4759 | 0.4095 | 0.4636 |
| XGBoost | diagnostic_test | 0.4692 | 0.4024 | 0.4570 |
| Decision Tree | validation | 0.3314 | 0.2825 | 0.3392 |
| Decision Tree | test | 0.3458 | 0.2962 | 0.3554 |
| Decision Tree | diagnostic_test | 0.3329 | 0.2848 | 0.3435 |

F1 per rating on the official test:

| Model | 1 | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 0.378 | 0.297 | 0.358 | 0.390 | 0.624 |
| Decision Tree | 0.220 | 0.199 | 0.251 | 0.332 | 0.479 |

- Always predicting 5 would score 0.376 accuracy but only about 0.11 Macro-F1. The Decision Tree is below that accuracy because balanced weights trade accuracy for the rare ratings.
- Rating 2 is the hardest for both models. XGBoost most often confuses 4 with 5.
- The official test has known overlaps with the training pool; `diagnostic_test` removes them. No test score was used to choose settings.

## Files and rerun

`member4_results/` holds the metrics, per-class reports, predictions (`row_index, split, rating, prediction, model, variant`), confusion matrices and fitted models.

```sh
python -m pip install numpy pandas scipy scikit-learn matplotlib joblib xgboost notebook
python phase2/member4_models.py dt     # seconds
python phase2/member4_models.py xgb    # about 4 minutes on 8 cores
```

Then run `phase2/member4_decision_tree_xgboost.ipynb`. It was run with Python 3.10, scikit-learn 1.6.1 and xgboost 3.2.0.

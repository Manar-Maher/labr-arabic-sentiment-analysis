# Member 2 | Shared splits and Logistic Regression

## Regenerate the shared datasets

Use the team's existing cleaned LABR inputs from the repository root.

- `preprocessed/labr_train.tsv.gz` contains the cleaned training pool.
- `preprocessed/labr_test.tsv.gz` contains the official test rows.

Use Python 3.12 and the package versions recorded in the split summary. From
the repository root, install the notebook dependencies and launch Jupyter.

```sh
python -m pip install notebook "pandas==3.0.1" "scikit-learn==1.9.1" "scipy==1.18.1" "numpy==2.5.5" "joblib==1.6.0"
python -m notebook
```

Open `member2_preprocessing_splitting.ipynb` and run all cells. It verifies the
cleaned inputs, then takes the first of five shuffled stratified group folds
with seed 42 and exact cleaned text as the group key. It verifies the files
it writes under `shared_splits/`.

The notebook generates `train.csv`, `validation.csv`, `test.csv`,
`test_no_text_overlap.csv`, `split_manifest.csv`, and `split_summary.json`.
Keep the generated CSVs local because they contain review text. The optional
secondary test excludes exact cleaned-text matches to the full training pool.
The official test keeps all original rows in source order.

## Check the frozen membership

The tracked `shared_splits/split_membership.csv` records the source dataset
path, source `row_index`, split name, and zero-based `split_position` in each
split CSV. The secondary test is a subset of official test, so its rows occur
once in each of those two memberships. To verify a regenerated split, filter
the membership CSV by `split`, sort by `split_position`, and compare its
`row_index` column in order with the corresponding generated CSV. The tracked
`split_summary.json` records the input audit, class counts, and overlap checks.

The source paths above refer to the cleaned inputs with these SHA-256 hashes.

| Source file | SHA-256 |
| --- | --- |
| `labr_train.tsv.gz` | `948ef96eb6663531bd7fc331b2c7c2c7812c2343e583c73f820a3ccc6e6c59b6` |
| `labr_test.tsv.gz` | `93e2cdd0e87d2beec774c68773a5ce76791ec2cf5066435c9af05d3224ffe0f5` |

## Run Logistic Regression

The notebook uses `shared_splits/split_membership.csv` and the labels from the
existing cleaned LABR exports. Split CSV regeneration is optional for this run.

Member 3's feature artifacts come from `origin/MayaMember3` at
`1367ecc6843786725d35d624b627c178dd70fa24`. The directory contains the fitted vectorizer, four
sparse NPZ matrices, their ordered row-index CSVs, and `features_summary.json`.
Use the original artifacts with the dependency versions above.

From a Bash shell (including Git Bash on Windows), retrieve the directory
without switching branches or staging the files. Run this in a checkout where
`shared_tfidf/` is absent. Keep this local copy out of your commit.

```bash
git fetch origin
git archive 1367ecc6843786725d35d624b627c178dd70fa24 shared_tfidf | tar -xf -
```

Open `member2_logistic_regression.ipynb` from the repository root and run
all cells. It validates row IDs, split membership, labels, and matrix order.
It fits on train, compares all eight settings on validation, and selects by
validation macro-F1. The fixed model then exports predictions for Member 4.
The notebook leaves test metrics to the team evaluation notebook.

## Final results

| Validation measure | Value |
| --- | ---: |
| Rows | 7,906 |
| Best C | 10 |
| Class weight | balanced |
| Accuracy | 0.895649 |
| Macro-F1 | 0.801751 |

The validation confusion matrix, with actual labels on rows and predicted
labels on columns in order negative then positive, is
`[[820, 453], [372, 6261]]`.

| Output under `member2_results/` | Contents |
| --- | --- |
| `models/logistic_regression.joblib` | Validation-selected training fit |
| `logistic_regression_predictions.csv` | 27,431 rows across validation, test, and test_no_text_overlap |
| `logistic_regression_validation_grid.csv` | All eight validation macro-F1 scores |
| `logistic_regression_validation_metrics.json` | Settings, accuracy, macro-F1, class report, and confusion matrix |

The predictions CSV contains only `row_index`, `split`, `label`, and
`pred_tfidf`. Each split is exported in its frozen order.

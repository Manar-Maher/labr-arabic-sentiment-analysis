# Member 2 | Shared splits and Logistic Regression

## Regenerate the shared datasets

Use the team's existing cleaned LABR inputs from the repository root.

- `preprocessed/labr_train.tsv.gz` contains the cleaned training pool.
- `preprocessed/labr_test.tsv.gz` contains the official test rows.

Use Python 3.12 and the package versions recorded in the split summary. From
the repository root, install the notebook dependencies and launch Jupyter.

```sh
python -m pip install notebook "pandas==3.0.1" "scikit-learn==1.9.1"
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

After regenerating the splits, place Member 3's shared features under
`shared_tfidf/` or update the path configuration in
`member2_logistic_regression.ipynb`.

- `tfidf_vectorizer.joblib` contains the trusted fitted vectorizer from Member 3.
- `X_train.npz` and `train_row_index.csv` contain the training features and
  their ordered source row IDs.
- `X_validation.npz` and `validation_row_index.csv` contain the validation
  features and their ordered source row IDs.

Each feature row-ID CSV has one `row_index` column. Run all cells in
`member2_logistic_regression.ipynb`. It validates the feature row order against
the frozen splits, compares eight model settings, and selects by validation
macro-F1. Training is skipped if those features are unavailable. The notebook
leaves official test evaluation for the team to run later.

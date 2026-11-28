# Member 3 | Shared TF-IDF features and Linear SVM

## Regenerate the shared features

Regenerate `shared_splits/` with `member2_preprocessing_splitting.ipynb`
first. See [MEMBER2_README.md](MEMBER2_README.md). Then use Python 3.12 and
the versions below, and run both notebooks from the repository root in this
order.

```sh
python -m pip install notebook "pandas==3.0.1" "scikit-learn==1.9.1" scipy joblib
python -m notebook
```

1. `member3_feature_extraction.ipynb` checks each split's ordered `row_index`
   against `shared_splits/split_membership.csv`. It fits TF-IDF on `train.csv`
   only and transforms validation, test, and the no-overlap test with that
   same fitted object. It then writes `shared_tfidf/` through a staging folder
   and reloads every file to check it.
2. `member3_linear_svm.ipynb` trains Linear SVM on the shared TF-IDF features
   and on a matching Bag-of-Words representation, then writes
   `member3_results/`.

The features were built with scikit-learn 1.9.1, scipy 1.18.1, numpy 2.5.5, and
joblib 1.6.0. Load `tfidf_vectorizer.joblib` with the same scikit-learn version.
`features_summary.json` records the exact versions.

## TF-IDF configuration

One fixed configuration is shared by the whole team. It was chosen to match
Member 1's word features and was not tuned on validation or test.

| Parameter | Value |
| --- | --- |
| Input column | `text` (Member 1's cleaned text, used as-is) |
| `token_pattern` | `(?u)\b\w+\b` (built-in regex; keeps one-letter tokens such as the negation `لا`) |
| `ngram_range` | `(1, 2)` |
| `min_df` | `2` |
| `lowercase` | `False` |
| `sublinear_tf` | `True` |
| Other settings | scikit-learn defaults (`norm="l2"`, `use_idf=True`, `smooth_idf=True`) |
| Vocabulary size | 247,204 |

The vectorizer uses no custom Python tokenizer, so the joblib file loads in
any notebook without extra definitions. Thirty training rows, three
validation rows, nine test rows, and eight no-overlap test rows have all-zero
vectors because none of their tokens survive `min_df=2`.

## Shared files

All files are under `shared_tfidf/`. Matrices are SciPy CSR (`float64`) saved
with `scipy.sparse.save_npz`. Each `*_row_index.csv` has a single `row_index`
column in matrix-row order. That order is the same as the matching
`shared_splits/<split>.csv`.

| File | Shape / rows | Size |
| --- | --- | ---: |
| `tfidf_vectorizer.joblib` | fitted `TfidfVectorizer` | 7.8 MB |
| `X_train.npz` + `train_row_index.csv` | 31,623 × 247,204 | 19.6 MB |
| `X_validation.npz` + `validation_row_index.csv` | 7,906 × 247,204 | 4.7 MB |
| `X_test.npz` + `test_row_index.csv` | 10,211 × 247,204 | 5.7 MB |
| `X_test_no_text_overlap.npz` + `test_no_text_overlap_row_index.csv` | 9,314 × 247,204 | 5.5 MB |
| `features_summary.json` | parameters, shapes, nnz, versions, SHA-256 of every other file | < 0.01 MB |

The total is about 44 MB. No file is near GitHub's 100 MB limit.

## Load the features

```python
from pathlib import Path
import joblib
import pandas as pd
from scipy.sparse import load_npz

feature_dir = Path("shared_tfidf")
vectorizer = joblib.load(feature_dir / "tfidf_vectorizer.joblib")  # trusted team file only
X_train = load_npz(feature_dir / "X_train.npz")
train_ids = pd.read_csv(feature_dir / "train_row_index.csv")["row_index"]
train = pd.read_csv("shared_splits/train.csv", keep_default_na=False)
assert (train_ids.to_numpy() == train["row_index"].to_numpy()).all()
y_train = train["label"].to_numpy()
```

Use the same pattern for `validation`, `test`, and `test_no_text_overlap`.
Do not refit the vectorizer. Loading a joblib file runs pickled code, so only
load the team's own copy.

## Verification checks

The feature notebook stops if any of these checks fails.

- Row counts are 31,623, 7,906, 10,211, and 9,314. The ordered `row_index`
  values match `split_membership.csv` sorted by `split_position`.
- Each published file's SHA-256 matches `features_summary.json`.
- Each matrix is CSR with shape `(rows, 247,204)` and only finite values. Each
  reloaded matrix equals the in-memory matrix exactly.
- Each row-ID file matches its split CSV in order.
- The reloaded vectorizer has the same parameters, vocabulary, and IDF weights.
  Its `transform` of validation reproduces `X_validation.npz` exactly.
- Sections 1–3 of `member2_logistic_regression.ipynb` ran unchanged on a copy
  and reported `Aligned training and validation features: (31623, 247204), (7906, 247204)`.

## Linear SVM and Bag-of-Words vs TF-IDF

The model is `LinearSVC(random_state=42, max_iter=20_000)`. Convergence
warnings are raised as errors, and every fit converged. Bag-of-Words uses
`CountVectorizer` with the same `token_pattern`, `ngram_range`, `min_df`, and
`lowercase`, fitted on `train` only. It learns the identical 247,204-term
vocabulary, so only the weighting differs. For each representation, `C` in
(0.01, 0.1, 1, 10) and `class_weight` in (None, "balanced") were compared by
validation macro-F1. On a tie, the smaller `C` and then the unweighted setting
wins. Test was not used for selection.

| Representation | Best C | class_weight | Split | Accuracy | Macro-F1 | Neg. precision | Neg. recall |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| TF-IDF | 1 | balanced | validation | 0.8981 | 0.8007 | 0.7109 | 0.6182 |
| TF-IDF | 1 | balanced | test | 0.9040 | 0.8155 | 0.7350 | 0.6461 |
| TF-IDF | 1 | balanced | test_no_text_overlap | 0.8979 | 0.8034 | 0.7160 | 0.6245 |
| BoW | 0.01 | balanced | validation | 0.8812 | 0.7885 | 0.6195 | 0.6803 |
| BoW | 0.01 | balanced | test | 0.8823 | 0.7941 | 0.6259 | 0.6964 |
| BoW | 0.01 | balanced | test_no_text_overlap | 0.8756 | 0.7829 | 0.6078 | 0.6782 |

Confusion matrices on the official test have actual labels on rows and
predicted labels on columns, in the order `[0, 1]`.

| | TF-IDF pred 0 | TF-IDF pred 1 | BoW pred 0 | BoW pred 1 |
| --- | ---: | ---: | ---: | ---: |
| Actual 0 | 1,079 | 591 | 1,163 | 507 |
| Actual 1 | 389 | 8,152 | 695 | 7,846 |

TF-IDF wins by about 2 macro-F1 points on both test sets. The paired bootstrap
95% interval is roughly 1.3 to 2.9 points, so the gap is small but consistent.
BoW recalls more negative reviews but flags many more positive reviews as
negative. Test metrics are provisional and come from scikit-learn until
Member 4's shared evaluation code is available.

## Results for Member 5

- `member3_results/linear_svm_predictions.csv` has the columns `row_index`,
  `split`, `label`, `pred_tfidf`, and `pred_bow`. It covers validation, test, and
  test_no_text_overlap. The last is a subset of test, so those rows appear
  under both split names. It contains no review text.
- `member3_results/linear_svm_results.csv` has one row per representation and
  split. It records the settings, accuracy, macro-F1, per-class precision,
  recall, and F1, confusion-matrix counts, and the metrics status.
- `member3_results/linear_svm_validation_grid.csv` holds all 16 validation trials.

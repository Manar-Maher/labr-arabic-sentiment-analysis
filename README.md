# LABR Arabic Sentiment Analysis

We classify Arabic book reviews from LABR as negative or positive. The classes are imbalanced: about 16% of reviews are negative. Start with the cleaned files below for the shared model comparison.

## Team

| Member | Responsibility | Model | Details | Status |
| --- | --- | --- | --- | --- |
| 1 | Data cleaning | Multinomial Naive Bayes | this README, [preprocessing notebook](labr_eda_preprocessing.ipynb) | cleaning done; NB predictions on the shared splits pending |
| 2 | Preprocessing and shared splits | Logistic Regression | [MEMBER2_README.md](MEMBER2_README.md) | splits done; test predictions pending |
| 3 | TF-IDF features, BoW vs TF-IDF | Linear SVM | [MEMBER3_README.md](MEMBER3_README.md) | done |
| 4 | Shared evaluation code | Decision Tree, XGBoost | [MEMBER4_README.md](MEMBER4_README.md) | done |
| 5 | Model comparison and error analysis | Random Forest | — | pending |

## Load the cleaned data

| File | Reviews | Use |
| --- | ---: | --- |
| [Training pool](preprocessed/labr_train.tsv.gz) | 39,529 | Create the shared training and validation split |
| [Official test](preprocessed/labr_test.tsv.gz) | 10,211 | Evaluate the final models |

```python
import pandas as pd

train_pool = pd.read_csv("preprocessed/labr_train.tsv.gz", sep="\t", keep_default_na=False)
test = pd.read_csv("preprocessed/labr_test.tsv.gz", sep="\t", keep_default_na=False)
```

Both files contain `row_index`, `label`, and `text`. Use `text` as model input and `label` as the target. **`0` means negative (1–2 stars) and `1` means positive (4–5 stars).** `row_index` is the zero-based row number in the original `reviews.tsv`. Use it to match the shared split and predictions across notebooks.

## Use the same evaluation setup

1. **Member 2** creates one training/validation split from the training pool and shares the `row_index` values for each part. Keep matching cleaned texts together and group by review ID when using the original review records.
2. **Member 3** fits TF-IDF on the shared training rows, then uses that same fitted vectorizer to transform validation and test.
3. **Everyone** uses the shared splits and TF-IDF features for the main comparison. Select model settings on validation and report accuracy, macro-F1, macro precision, macro recall, and a confusion matrix on the official test set using Member 4’s evaluation code, [`labr_evaluation.py`](labr_evaluation.py).
4. **Everyone** saves a predictions file in the format below, so [the team evaluation notebook](team_model_evaluation.ipynb) can score all models on the same rows.

**Known overlap.** The official test still contains 620 rows that exactly match a training record. Report this with the official test score. If the team also reports scores on test rows without known overlaps, evaluate every model on the same subset.

## Compare all models

[`team_model_evaluation.ipynb`](team_model_evaluation.ipynb) reads each member's saved predictions, checks that every model covers exactly the shared split rows with the true labels, and scores them with `labr_evaluation.py`. It writes [`team_results/all_model_results.csv`](team_results/all_model_results.csv), bootstrap intervals for test macro-F1, and comparison figures in `team_results/figures/`. A model whose file is not in the repo yet is listed as pending, so rerun the notebook after pushing your predictions.

Save one CSV per member, with no review text:

| Column | Meaning |
| --- | --- |
| `row_index` | source row ID from `preprocessed/` |
| `split` | `validation`, `test`, or `test_no_text_overlap` |
| `label` | true label |
| `pred_<name>` | predicted label (0/1), one column per model or feature set |

| Member | Expected file | Prediction column |
| --- | --- | --- |
| 1 | `member1_results/naive_bayes_predictions.csv` | `pred_tfidf` |
| 2 | `member2_results/logistic_regression_predictions.csv` | `pred_tfidf` |
| 3 | `member3_results/linear_svm_predictions.csv` | `pred_tfidf`, `pred_bow` |
| 4 | `member4_results/member4_predictions.csv` | `pred_dt`, `pred_xgb` |
| 5 | `member5_results/random_forest_predictions.csv` | `pred_tfidf` |

Member 1's Naive Bayes was evaluated on its own split. Rerun it on Member 2's shared splits before adding it to the comparison.

### Current results on the official test

| Model | Features | Accuracy | Macro F1 | Macro precision | Macro recall | Negative F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Linear SVM | TF-IDF | 0.9040 | 0.8155 | 0.8337 | 0.8003 | 0.6877 |
| Linear SVM | BoW | 0.8823 | 0.7941 | 0.7826 | 0.8075 | 0.6593 |
| XGBoost | TF-IDF | 0.8819 | 0.7696 | 0.7906 | 0.7531 | 0.6087 |
| Decision Tree | TF-IDF | 0.8437 | 0.7032 | 0.7119 | 0.6958 | 0.4991 |

Naive Bayes, Logistic Regression, and Random Forest are pending. Validation and no-overlap scores are in the notebook.

## Data cleaning

- Standardize Unicode, whitespace, and common Arabic letter variants. Remove common vowel marks (tashkeel) and tatweel, and keep `ئ`.
- Standardize Arabic-Indic and Persian digits to `0–9`. Preserve decimal values such as `٣٫٥` → `3.5` and replace other punctuation and symbols with spaces.
- Shorten stretched Arabic words such as `رااائع` → `رائع` and collapse adjacent repeated words such as `رائع رائع` → `رائع`.
- Keep full-length reviews and whole words, including negation such as `لا` and `ليس`.
- Remove 1,313 extra exact training copies and three training reviews that became empty. An exact copy matches on review ID, user ID, book ID, rating, and original text. The test export includes every official test row.

## Notebooks

- [EDA notebook](labr_eda.ipynb) profiles the original reviews and official splits.
- [Preprocessing and Naive Bayes notebook](labr_eda_preprocessing.ipynb) regenerates both files and includes the duplicate audit and a separate Naive Bayes duplicate study.
- [Shared splits](member2_preprocessing_splitting.ipynb) and [Logistic Regression](member2_logistic_regression.ipynb) (Member 2).
- [TF-IDF features](member3_feature_extraction.ipynb) and [Linear SVM with BoW comparison](member3_linear_svm.ipynb) (Member 3).
- [Decision Tree and XGBoost](member4_decision_tree_xgboost.ipynb) with the [tuning script](member4_tuning.py) (Member 4).
- [Team evaluation](team_model_evaluation.ipynb) scores every model's predictions on the same rows.

To rerun the notebooks, place `reviews.tsv`, `2class-unbalanced-train.txt`, and `2class-unbalanced-test.txt` from the course dataset beside them. Install the dependencies and open the notebooks from the repository root.

```bash
python -m pip install notebook numpy pandas scipy matplotlib scikit-learn
```

Member 4's notebooks also need `xgboost` and `optuna`. Each member README lists the exact versions used.

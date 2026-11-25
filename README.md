# LABR Arabic Sentiment Analysis

We classify Arabic book reviews from LABR as negative or positive. Start with the cleaned files below for the shared model comparison.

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
3. **Everyone** uses the shared splits and TF-IDF features for the main comparison. Select model settings on validation and report accuracy, macro-F1, and a confusion matrix on the official test set using Member 4’s evaluation code.

**Known overlap.** The official test still contains 620 rows that exactly match a training record. Report this with the official test score. If the team also reports scores on test rows without known overlaps, evaluate every model on the same subset.

## Data cleaning

- Standardize Unicode, whitespace, and common Arabic letter variants. Remove common vowel marks (tashkeel) and tatweel, and keep `ئ`.
- Standardize Arabic-Indic and Persian digits to `0–9`. Preserve decimal values such as `٣٫٥` → `3.5` and replace other punctuation and symbols with spaces.
- Shorten stretched Arabic words such as `رااائع` → `رائع` and collapse adjacent repeated words such as `رائع رائع` → `رائع`.
- Keep full-length reviews and whole words, including negation such as `لا` and `ليس`.
- Remove 1,313 extra exact training copies and three training reviews that became empty. An exact copy matches on review ID, user ID, book ID, rating, and original text. The test export includes every official test row.

## Notebooks

- [EDA notebook](labr_eda.ipynb) profiles the original reviews and official splits.
- [Preprocessing and Naive Bayes notebook](labr_eda_preprocessing.ipynb) regenerates both files and includes the duplicate audit and a separate Naive Bayes duplicate study.

To rerun the notebooks, place `reviews.tsv`, `2class-unbalanced-train.txt`, and `2class-unbalanced-test.txt` from the course dataset beside them. Install the dependencies and open the notebooks from the repository root.

```bash
python -m pip install notebook numpy pandas scipy matplotlib scikit-learn
```

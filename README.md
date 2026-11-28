# LABR | Arabic Sentiment Analysis

**AIS411 — Natural Language Processing****Project 01 — Sentiment Analysis on Imbalanced Data**

> This pull request integrates all five members' contributions into one verified prediction-based evaluation workflow. It preserves the original trained models, predictions, shared features, and experimental results.

## 1. Project overview

The project compares machine learning approaches for binary sentiment classification of Arabic book reviews from LABR. The main challenge is the imbalance between positive and negative reviews. Macro F1 is the primary comparison metric because it gives both classes equal importance.

| Project statistic            |   Value |
| ---------------------------- | ------: |
| Cleaned reviews              |  49,740 |
| Team members                 |       5 |
| Sentiment classes            |       2 |
| Model families               |       7 |
| Evaluated configurations     |       8 |
| Shared TF-IDF features       | 247,204 |
| Model/split evaluation rows  |      24 |
| Automated verification tests |   16/16 |

## 2. Overall architecture

```text
LABR Arabic book reviews
          |
          v
Manar: Data cleaning and EDA
          |
          v
Hana: Frozen shared dataset splits
          |
          v
Maya: Training-only feature extraction
          |
          +--> TF-IDF (shared features)
          |        |
          |        +--> Manar: Multinomial NB
          |        +--> Hana: Logistic Regression
          |        +--> Maya: Linear SVM
          |        +--> Nada: Decision Tree + XGBoost
          |        +--> Abdulla: Random Forest + Complement NB
          |
          +--> Bag of Words --> Maya: Linear SVM
                               |
All eight configurations -------+
          |
          v
Saved predictions (six CSV files)
          |
          v
Nada: Shared metric functions
Abdulla: Unified evaluation and comparison
          |
          v
Metrics | Confusion matrices | Paired comparisons
```

Each model learns from training data, uses validation data for configuration selection, and is evaluated with the fixed test membership. Models do not depend on one another's predictions for training.

## 3. Dataset and imbalance

| Original rating | Sentiment | Label |
| --------------- | --------- | ----: |
| 1–2 stars      | Negative  |     0 |
| 3 stars         | Excluded  |    — |
| 4–5 stars      | Positive  |     1 |

```text
Positive  83.84%  ██████████████████████████████████
Negative  16.16%  ███████
```

| Class    | Reviews | Percentage |
| -------- | ------: | ---------: |
| Positive |  41,703 |     83.84% |
| Negative |   8,037 |     16.16% |
| Total    |  49,740 |       100% |

A majority-class baseline achieves 83.90% validation accuracy while recalling none of the negative reviews. Its validation Macro F1 is only 45.62%, illustrating why accuracy alone is inadequate.

## 4. Individual contributions

### Member 1 — Manar: Cleaning, EDA and Multinomial Naive Bayes

- Explored review text, ratings and class distribution.
- Prepared binary labels and cleaned Arabic text using Unicode normalization, Arabic letter normalization, removal of diacritics and tatweel, digit normalization, punctuation cleaning and reduction of repeated letters/words.
- Removed extra exact training records and empty reviews, while retaining whole words and negation.
- Implemented Multinomial Naive Bayes using the shared TF-IDF features; selected `alpha=0.06` and `fit_prior=False` on validation.
- Exported predictions for the unified evaluation.

```text
Raw reviews --> EDA and cleaning --> Cleaned exports
Shared TF-IDF --> Multinomial NB --> Saved predictions
```

**Official test:** Accuracy 89.07% | Macro F1 79.85% | Negative recall 65.51%.

**Files:** `labr_eda.ipynb`, `labr_eda_preprocessing.ipynb`, `member1_naive_bayes.ipynb`, `member1_results/`.

### Member 2 — Hana: Preprocessing, splitting and Logistic Regression

- Prepared the frozen training and validation membership using stratified group splitting, grouping identical cleaned texts.
- Preserved the official test set and prepared its no-text-overlap subset.
- Maintained consistent row identifiers and labels for all models.
- Implemented Logistic Regression and investigated regularization and class weighting.
- Selected `C=10`, `solver=liblinear`, and balanced class weights.
- Exported the trained estimator and predictions.

```text
Cleaned training pool --> Stratified group splitting
                         |--> Training
                         +--> Validation
Shared TF-IDF --> Logistic Regression --> Saved predictions
```

**Official test:** Accuracy 90.13% | Macro F1 81.51% | Negative recall 66.83%.

**Files:** `member2_preprocessing_splitting.ipynb`, `member2_logistic_regression.ipynb`, `shared_splits/`, `member2_results/`.

### Member 3 — Maya: Feature extraction and Linear SVM

- Converted Arabic text into numerical word unigram/bigram features.
- Fitted TF-IDF and Bag of Words only on training text; transformed validation and test text without refitting.
- Saved the shared TF-IDF vectorizer, sparse matrices, row identifiers and feature metadata.
- Implemented Linear SVM on both representations and investigated regularization and class weighting.
- Selected `C=1` for TF-IDF and `C=0.01` for BoW, both with balanced class weights.

```text
Training text --> Tokenization --> Unigrams + Bigrams
                                    |--> TF-IDF --> Linear SVM
                                    +--> BoW -----> Linear SVM
```

| Representation | Test accuracy | Test Macro F1 | Negative recall |
| -------------- | ------------: | ------------: | --------------: |
| TF-IDF         |        90.40% |        81.55% |          64.61% |
| BoW            |        88.23% |        79.41% |          69.64% |

**Files:** `member3_feature_extraction.ipynb`, `member3_linear_svm.ipynb`, `shared_tfidf/`, `member3_results/`.

### Member 4 — Nada: Decision Tree, XGBoost and shared evaluation

- Implemented Decision Tree and XGBoost with training-only chi-squared feature ranking.
- Used Optuna for hyperparameter search (300 completed DT trials and 10 completed XGBoost trials).
- Investigated class weights and decision thresholds; selected configurations using validation Macro F1.
- Developed shared evaluation functions, classification metrics and confusion matrices.
- Saved estimators, selected-feature indices, thresholds and predictions.

```text
Shared TF-IDF --> Training-only feature ranking
                   |--> 2,000 features --> Decision Tree
                   +--> 20,000 features --> XGBoost
Validation --> Optuna and threshold selection
Final configurations --> Saved predictions
```

| Model         | Selected features | Decision threshold | Test accuracy | Test Macro F1 | Negative recall |
| ------------- | ----------------: | -----------------: | ------------: | ------------: | --------------: |
| Decision Tree |             2,000 |               0.42 |        84.37% |        70.32% |          47.60% |
| XGBoost       |            20,000 |               0.65 |        88.19% |        76.96% |          56.17% |

**Files:** `member4_decision_tree_xgboost.ipynb`, `member4_tuning.py`, `labr_evaluation.py`, `member4_results/`.

### Member 5 — Abdulla Khaled: Random Forest, Complement NB and team integration

- Loaded the shared TF-IDF features and verified feature/label alignment and data overlap.
- Implemented a majority-class diagnostic baseline, Random Forest and Complement Naive Bayes.
- Investigated class weighting and sample weighting without creating synthetic samples.
- Tuned Random Forest maximum depth and Complement NB smoothing on validation.
- Evaluated both selected models, produced classification reports and confusion matrices, and analyzed shared and model-specific errors.
- Saved and validated both fitted estimators and predictions.
- Integrated all eight configurations into one prediction-based comparison, preserving Nada's metric functions and each member's results.

```text
Shared TF-IDF + frozen labels
              |
       Integrity checks
              |
       Majority baseline
              |
      +-------+--------+
      |                |
Random Forest     Complement NB
      |                |
Class weighting   Sample weighting
      |                |
Depth tuning      Alpha tuning
      |                |
      +-------+--------+
              |
Final evaluation --> Error analysis --> Export
              |
       Unified team comparison
```

| Model         | Selected settings                                       | Test accuracy | Test Macro F1 | Negative recall |
| ------------- | ------------------------------------------------------- | ------------: | ------------: | --------------: |
| Random Forest | 60 trees, depth 120, min leaf 2, balanced class weights |        84.66% |        74.65% |          66.71% |
| Complement NB | alpha 0.1, balanced sample weights                      |        87.60% |        78.65% |          69.88% |

**Files:** `member5_random_forest_complement_nb.ipynb`, `Abdulla khaled results/`, `team_model_evaluation.ipynb`, `labr_team_evaluation.py`, `team_results/`.

## 5. Shared data splitting

```text
                    49,740 cleaned reviews
                    /                    \
          Training pool                 Official test
              39,529                        10,211
             /      \                          |
        31,623      7,906                Exclude 897 rows
         Train     Validation            matching pool text
                                               |
                                        No-overlap test
                                             9,314
```

| Split                |  Total | Negative | Positive | Purpose                |
| -------------------- | -----: | -------: | -------: | ---------------------- |
| Training             | 31,623 |    5,094 |   26,529 | Learn model parameters |
| Validation           |  7,906 |    1,273 |    6,633 | Select configurations  |
| Official test        | 10,211 |    1,670 |    8,541 | Final benchmark        |
| No-text-overlap test |  9,314 |    1,526 |    7,788 | Secondary evaluation   |

The secondary test is a subset, not an independent dataset. The 897 excluded rows match cleaned text in the original training pool (701 match training and 196 match validation). Training and validation share no identical cleaned texts. Near-duplicates are not fully ruled out.

## 6. Shared feature extraction

```text
Training text --> Fit vectorizer --> Training matrix
                       |
                       +--> Saved vocabulary and IDF
                                  |
Validation text ----------------> Transform --> X_validation
Official test text -------------> Transform --> X_test
No-overlap test text -----------> Transform --> X_test_no_text_overlap
```

| TF-IDF setting             | Value         |
| -------------------------- | ------------- |
| Analyzer                   | Word          |
| N-grams                    | (1, 2)        |
| Minimum document frequency | 2             |
| Sublinear TF               | True          |
| Normalization              | L2            |
| Stopword filtering         | None          |
| Vocabulary size            | 247,204       |
| Fit scope                  | Training only |

| Matrix                 | Shape             |
| ---------------------- | ----------------- |
| X_train                | 31,623 × 247,204 |
| X_validation           | 7,906 × 247,204  |
| X_test                 | 10,211 × 247,204 |
| X_test_no_text_overlap | 9,314 × 247,204  |

All seven primary model families use the shared TF-IDF representation; Nada's models use training-selected subsets of its columns. BoW is an additional SVM configuration.

## 7. Imbalance handling experiments

Validation results for Abdulla's models:

| Experiment        | Accuracy | Macro F1 | Negative recall |
| ----------------- | -------: | -------: | --------------: |
| Majority baseline |   83.90% |   45.62% |           0.00% |
| Original RF       |   83.90% |   45.62% |           0.00% |
| Balanced RF       |   81.82% |   71.51% |          67.24% |
| Tuned RF          |   84.05% |   73.70% |          66.22% |
| Original CNB      |   85.15% |   54.00% |           8.88% |
| Balanced CNB      |   83.46% |   75.71% |          83.82% |
| Tuned CNB         |   87.87% |   78.97% |          70.86% |

```text
Validation Macro F1 (bars scaled to 100%)
RF original   45.62%  ██████████████████
RF balanced   71.51%  █████████████████████████████
RF tuned      73.70%  █████████████████████████████
CNB original  54.00%  ██████████████████████
CNB balanced  75.71%  ██████████████████████████████
CNB tuned     78.97%  ████████████████████████████████
```

Weighting improves minority-class detection. The final configurations prioritize Macro F1, not maximum negative recall alone.

## 8. Hyperparameter tuning

### Random Forest

| Maximum depth | Validation accuracy |         Macro F1 | Negative recall |
| ------------: | ------------------: | ---------------: | --------------: |
|            40 |              81.82% |           71.51% |          67.24% |
|            80 |              83.52% |           73.15% |          66.38% |
|           120 |              84.05% | **73.70%** |          66.22% |

### Complement Naive Bayes

| Alpha | Validation accuracy |         Macro F1 | Negative recall |
| ----: | ------------------: | ---------------: | --------------: |
|  0.01 |              88.35% |           76.02% |          51.69% |
|  0.10 |              87.87% | **78.97%** |          70.86% |
|  0.50 |              84.82% |           76.79% |          80.75% |
|  1.00 |              83.46% |           75.71% |          83.82% |
|  2.00 |              81.77% |           74.22% |          85.86% |
|  5.00 |              79.17% |           71.84% |          87.43% |

Selected settings are the best among the tested configurations by validation Macro F1. Test data was not used for selection.

## 9. Unified evaluation

```text
Six prediction CSVs + frozen membership + true labels
                         |
                  Validate inputs
                         |
     Required columns | Binary labels | Unique IDs
     Exact membership | All three splits | Subset consistency
                         |
               Shared metric functions
                         |
          +--------------+--------------+
          |              |              |
      Metric tables   Confusion      Paired bootstrap
                      matrices       comparisons
```

Every configuration is evaluated on the same samples with the same scoring functions. Invalid or missing predictions cause evaluation to stop. The evaluator reads saved predictions and does not retrain models.

## 10. Final model comparison

### Official test (10,211 reviews)

| Model                | Member  | Accuracy |         Macro F1 | Negative precision |  Negative recall |      Negative F1 |
| -------------------- | ------- | -------: | ---------------: | -----------------: | ---------------: | ---------------: |
| Linear SVM — TF-IDF | Maya    |   90.40% | **81.55%** |             73.50% |           64.61% |           68.77% |
| Logistic Regression  | Hana    |   90.13% |           81.51% |             71.08% |           66.83% | **68.89%** |
| Multinomial NB       | Manar   |   89.07% |           79.85% |             66.95% |           65.51% |           66.22% |
| Linear SVM — BoW    | Maya    |   88.23% |           79.41% |             62.59% |           69.64% |           65.93% |
| Complement NB        | Abdulla |   87.60% |           78.65% |             60.47% | **69.88%** |           64.83% |
| XGBoost              | Nada    |   88.19% |           76.96% |             66.43% |           56.17% |           60.87% |
| Random Forest        | Abdulla |   84.66% |           74.65% |             52.45% |           66.71% |           58.72% |
| Decision Tree        | Nada    |   84.37% |           70.32% |             52.44% |           47.60% |           49.91% |

```text
Official test Macro F1 (bars scaled to 100%)
SVM TF-IDF      81.55%  █████████████████████████████████
Logistic Reg.   81.51%  █████████████████████████████████
Multinomial NB  79.85%  ████████████████████████████████
SVM BoW         79.41%  ████████████████████████████████
Complement NB   78.65%  ███████████████████████████████
XGBoost         76.96%  ███████████████████████████████
Random Forest   74.65%  ██████████████████████████████
Decision Tree   70.32%  ████████████████████████████
```

### Macro F1 across all evaluation splits

| Model                |       Validation | Official test | No-text-overlap test |
| -------------------- | ---------------: | ------------: | -------------------: |
| Linear SVM — TF-IDF |           80.07% |        81.55% |               80.34% |
| Logistic Regression  | **80.18%** |        81.51% |               80.28% |
| Multinomial NB       |           80.12% |        79.85% |               78.65% |
| Linear SVM — BoW    |           78.85% |        79.41% |               78.29% |
| Complement NB        |           78.97% |        78.65% |               77.57% |
| XGBoost              |           76.84% |        76.96% |               76.36% |
| Random Forest        |           73.70% |        74.65% |               73.88% |
| Decision Tree        |           69.23% |        70.32% |               69.00% |

[Full evaluation metrics (24 rows)](https://github.com/Manar-Maher/labr-arabic-sentiment-analysis/blob/1d43b05c06350232f9373e15cc307dc30514339a/team_results/all_model_results.csv)

## 11. Original evaluation figures

These nine figures are embedded directly from the verified integration commit. Viewers must have access to the private repository. Each figure also has a direct file link as a fallback.

### Macro F1 across all splits

![Macro F1 across all splits](../blob/1d43b05c06350232f9373e15cc307dc30514339a/team_results/figures/macro_f1_comparison_all_splits.png?raw=true)

[Open original figure](https://github.com/Manar-Maher/labr-arabic-sentiment-analysis/blob/1d43b05c06350232f9373e15cc307dc30514339a/team_results/figures/macro_f1_comparison_all_splits.png)

### Accuracy across all splits

![Accuracy across all splits](../blob/1d43b05c06350232f9373e15cc307dc30514339a/team_results/figures/accuracy_comparison_all_splits.png?raw=true)

[Open original figure](https://github.com/Manar-Maher/labr-arabic-sentiment-analysis/blob/1d43b05c06350232f9373e15cc307dc30514339a/team_results/figures/accuracy_comparison_all_splits.png)

### Minority-class performance

![Minority-class performance](../blob/1d43b05c06350232f9373e15cc307dc30514339a/team_results/figures/negative_class_comparison_test.png?raw=true)

[Open original figure](https://github.com/Manar-Maher/labr-arabic-sentiment-analysis/blob/1d43b05c06350232f9373e15cc307dc30514339a/team_results/figures/negative_class_comparison_test.png)

### Official-test confusion matrices

![Official-test confusion matrices](../blob/1d43b05c06350232f9373e15cc307dc30514339a/team_results/figures/confusion_matrices_test.png?raw=true)

[Open original figure](https://github.com/Manar-Maher/labr-arabic-sentiment-analysis/blob/1d43b05c06350232f9373e15cc307dc30514339a/team_results/figures/confusion_matrices_test.png)

### Validation confusion matrices

![Validation confusion matrices](../blob/1d43b05c06350232f9373e15cc307dc30514339a/team_results/figures/confusion_matrices_validation.png?raw=true)

[Open original figure](https://github.com/Manar-Maher/labr-arabic-sentiment-analysis/blob/1d43b05c06350232f9373e15cc307dc30514339a/team_results/figures/confusion_matrices_validation.png)

### No-overlap confusion matrices

![No-overlap confusion matrices](../blob/1d43b05c06350232f9373e15cc307dc30514339a/team_results/figures/confusion_matrices_test_no_text_overlap.png?raw=true)

[Open original figure](https://github.com/Manar-Maher/labr-arabic-sentiment-analysis/blob/1d43b05c06350232f9373e15cc307dc30514339a/team_results/figures/confusion_matrices_test_no_text_overlap.png)

### Validation versus official test

![Validation versus official test](../blob/1d43b05c06350232f9373e15cc307dc30514339a/team_results/figures/validation_vs_test_macro_f1.png?raw=true)

[Open original figure](https://github.com/Manar-Maher/labr-arabic-sentiment-analysis/blob/1d43b05c06350232f9373e15cc307dc30514339a/team_results/figures/validation_vs_test_macro_f1.png)

### Official versus no-overlap test

![Official versus no-overlap test](../blob/1d43b05c06350232f9373e15cc307dc30514339a/team_results/figures/official_vs_no_text_overlap_macro_f1.png?raw=true)

[Open original figure](https://github.com/Manar-Maher/labr-arabic-sentiment-analysis/blob/1d43b05c06350232f9373e15cc307dc30514339a/team_results/figures/official_vs_no_text_overlap_macro_f1.png)

### Bootstrap confidence intervals

![Bootstrap confidence intervals](../blob/1d43b05c06350232f9373e15cc307dc30514339a/team_results/figures/macro_f1_ci_test.png?raw=true)

[Open original figure](https://github.com/Manar-Maher/labr-arabic-sentiment-analysis/blob/1d43b05c06350232f9373e15cc307dc30514339a/team_results/figures/macro_f1_ci_test.png)

---

## 12. Error analysis

Official-test confusion counts (actual labels are rows; predicted labels are columns; positive = 1):

| Model               |    TN |  FP |    FN |    TP |
| ------------------- | ----: | --: | ----: | ----: |
| SVM TF-IDF          | 1,079 | 591 |   389 | 8,152 |
| Logistic Regression | 1,116 | 554 |   454 | 8,087 |
| Multinomial NB      | 1,094 | 576 |   540 | 8,001 |
| SVM BoW             | 1,163 | 507 |   695 | 7,846 |
| Complement NB       | 1,167 | 503 |   763 | 7,778 |
| XGBoost             |   938 | 732 |   474 | 8,067 |
| Random Forest       | 1,114 | 556 | 1,010 | 7,531 |
| Decision Tree       |   795 | 875 |   721 | 7,820 |

| RF/CNB error overlap | Samples |
| -------------------- | ------: |
| Both correct         |   8,090 |
| Only RF wrong        |     855 |
| Only CNB wrong       |     555 |
| Both wrong           |     711 |

CNB made 300 fewer errors than RF. Sampled errors suggest difficulties with mixed sentiment, negation, implicit sentiment, conditional expressions and ambiguous labels. These are qualitative observations, not measured causal attributions.

## 13. Key findings

- Linear SVM TF-IDF has the highest observed official-test Macro F1 (81.55%). Logistic Regression has the highest validation Macro F1 (80.18%) and nearly identical official-test performance (81.51%). The small test difference does not establish statistically significant superiority.
- Complement NB has the highest official-test negative recall among the eight selected configurations (69.88%). Logistic Regression has the highest negative-class F1 (68.89%).
- Class and sample weighting substantially improve the investigated RF and CNB baselines.
- TF-IDF outperforms BoW in overall SVM Macro F1, while BoW recalls more negative reviews.
- All configurations have lower Macro F1 on the no-text-overlap subset. This comparison is descriptive and does not isolate a causal effect of overlap.

## 14. Repository structure

```text
labr-arabic-sentiment-analysis/
|-- preprocessed/
|-- shared_splits/
|-- shared_tfidf/
|-- member1_results/
|-- member2_results/
|-- member3_results/
|-- member4_results/
|-- Abdulla khaled results/
|-- team_results/
|   |-- figures/
|   |-- all_model_results.csv
|   |-- negative_class_results.csv
|   +-- paired_test_macro_f1_differences.csv
|-- scripts/
|-- tests/
|-- labr_evaluation.py
|-- labr_team_evaluation.py
|-- team_model_evaluation.ipynb
|-- requirements-evaluation.txt
+-- README.md
```

Original notebooks and source attribution are retained; see the root README for source commits and member-specific dependencies.

## 15. Reproduce evaluation

Use Python 3.12 from the integrated repository root. Create the virtual environment only if one does not already exist.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-evaluation.txt
python -B scripts/run_team_evaluation.py
python -B scripts/verify_integration.py
```

The runner refreshes the saved-prediction evaluation outputs; it does not regenerate data/features or fit estimators. For a presentation using the already verified outputs, only the verification command is necessary.

## 16. Verification checklist

- [X] Five members' contributions integrated.
- [X] Seven model families and eight configurations evaluated.
- [X] 24 metric rows verified.
- [X] 16 automated tests passed.
- [X] 64 protected original artifact references verified.
- [X] Nine comparison figures and 28 paired comparisons generated.
- [X] Fresh local clone verification passed.
- [X] Individual contribution and integrated branches published.
- [X] No retraining performed during integration.
- [ ] Team review and approval.
- [ ] Final merge into main.

## 17. Known limitations

- Original raw inputs and some optional text-bearing split exports are absent.
- Final fitted Multinomial NB and SVM estimators are not persisted in the current repository.
- XGBoost runtime inference was not independently verified in the integration environment; its saved predictions were evaluated.
- Estimator persistence environments differ across members.
- Exact cleaned-text overlap and some conflicting-label text groups remain in the official benchmark.
- Paired bootstrap intervals are exploratory, unadjusted for multiple comparisons and assume independent rows despite repeated or related reviews.
- Verified saved-prediction evaluation does not imply full end-to-end training reproduction.

## 18. Integration status

**Ready for team review.** The integrated branch `integration/all-five-members` contains the complete evaluation workflow. The separate `member5-models-only` branch records Abdulla's eight contribution files and depends on shared TF-IDF artifacts for training. Final merge requires team approval.

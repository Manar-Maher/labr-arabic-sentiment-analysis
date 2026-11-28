# LABR Arabic Sentiment Analysis

AIS411 NLP project: classify Arabic book reviews from the imbalanced LABR binary benchmark. **Macro F1 is the primary model-comparison metric.** Label `0` is negative (1-2 stars); label `1` is positive (4-5 stars). Three-star reviews are outside the binary task.

The unified project contains **five members' contributions, seven model families and eight evaluated configurations**. The extra configuration is Linear SVM with Bag-of-Words (BoW). Member 5's majority-class baseline is retained as a diagnostic and is not counted among the eight configurations.

## Contributions and source history

| Member | Responsibility and implementation | Source commit |
| --- | --- | --- |
| 1 | Cleaning and EDA: `labr_eda.ipynb`, `labr_eda_preprocessing.ipynb`. Shared-feature Multinomial NB: `member1_naive_bayes.ipynb`, `member1_results/naive_bayes_predictions.csv`. | [`298e1869c300f9705639d51e26b2682318192bf6`](https://github.com/Manar-Maher/labr-arabic-sentiment-analysis/commit/298e1869c300f9705639d51e26b2682318192bf6) on `member-1`; original cleaning in [`ac7b83e`](https://github.com/Manar-Maher/labr-arabic-sentiment-analysis/commit/ac7b83e) |
| 2 | Shared preprocessing/splits and LR: `member2_preprocessing_splitting.ipynb`, `member2_logistic_regression.ipynb`, `shared_splits/`, `member2_results/`. | [`757fa74ce27967cab0382e14195ae20974e11a37`](https://github.com/Manar-Maher/labr-arabic-sentiment-analysis/commit/757fa74ce27967cab0382e14195ae20974e11a37) on `member2-preprocessing-logistic-regression` |
| 3 | Shared TF-IDF, BoW and SVM: `member3_feature_extraction.ipynb`, `member3_linear_svm.ipynb`, `shared_tfidf/`, `member3_results/`. | [`1367ecc6843786725d35d624b627c178dd70fa24`](https://github.com/Manar-Maher/labr-arabic-sentiment-analysis/commit/1367ecc6843786725d35d624b627c178dd70fa24) on `MayaMember3` |
| 4 | DT, XGBoost, tuning and evaluation: `member4_decision_tree_xgboost.ipynb`, `member4_tuning.py`, `labr_evaluation.py`, original `team_model_evaluation.ipynb`, `member4_results/`. | [`e5c99617a7df95a90e742bbf05a35bbdea9c809d`](https://github.com/Manar-Maher/labr-arabic-sentiment-analysis/commit/e5c99617a7df95a90e742bbf05a35bbdea9c809d) on `Nada-4` |
| 5 - Abdulla Khaled | RF, Complement NB, imbalance experiments, comparison and error analysis: `member5_random_forest_complement_nb.ipynb`, all seven original files in `Abdulla khaled results/`. | Local work on `abdulla-khaled-member5-models`; the notebook/results were untracked at integration start and should be committed separately from unified team integration. |

Starting integration commit: `0a7b10bff8674b9fe9add9422818e69fbbbf968c`, parent `4abb1e6465effd5045533f298edfcd6cfe2fd954`. It copied Member 3/4 contributions without merging their histories. Their files are preserved. This implementation imports only Member 1's three changed files from `298e186`: preprocessing notebook, dedicated NB notebook and predictions CSV. Cleaning/export code and shared input bytes remain unchanged. Earlier standalone NB experiments remain available in Git history; the dedicated shared-feature notebook supplies the unified comparison.

The separate `member5-models-only` branch starts from reviewed `origin/main` at `4abb1e6465effd5045533f298edfcd6cfe2fd954` and adds exactly the Member 5 notebook and seven result files. It does not include the shared TF-IDF artifacts from Member 3 commit `1367ecc6843786725d35d624b627c178dd70fa24`, which its notebook and saved models require together with the frozen membership and cleaned exports already on that base. This dependency is also recorded in the Member 5 commit message. Use `integration/all-five-members` for the complete runnable project; the individual branch is an attribution-focused contribution, not a standalone training environment. No retraining is needed to use its existing predictions.

[MEMBER2_README.md](MEMBER2_README.md), [MEMBER3_README.md](MEMBER3_README.md) and [MEMBER4_README.md](MEMBER4_README.md) retain member-specific instructions. Their historical pending/provisional statuses are superseded by the executed unified evaluation.

## Project structure

```text
preprocessed/                 Cleaned training-pool and official-test TSV.gz files
shared_splits/                Frozen membership and split audit summary
shared_tfidf/                 Fitted vectorizer, four matrices, row IDs and hash summary
member1_results/              Shared-feature Multinomial NB predictions
member2_results/              LR estimator, predictions and validation records
member3_results/              SVM TF-IDF/BoW predictions, metrics and validation grid
member4_results/              DT/XGBoost models, indices, thresholds, trials and figures
Abdulla khaled results/       Seven original Member 5 files; directory retained
team_results/                 Unified metrics, figures, comparisons and provenance
scripts/                      Prediction-only notebook runner and integration verifier
tests/                        Input-contract tests and pre-integration audit counts
labr_evaluation.py            Member 4's unchanged metric definitions
labr_team_evaluation.py       Strict registry, validation and comparison helpers
team_model_evaluation.ipynb   Executed prediction-only unified evaluation
member*_*.ipynb               Member implementations; Member 5 organized for readability
```

`.gitignore` excludes `.venv/`, Python caches, notebook checkpoints, local integration snapshots and optional generated split tables containing review text. Member 5's notebook and results remain visible to Git. Evaluation and verification do not commit, merge, rebase, reset or push.

## Shared data and preprocessing

Both cleaned files contain `row_index`, `label`, and `text`. `row_index` is the zero-based source row in `reviews.tsv`, used to join membership, matrix rows and predictions.

| Data | Rows | Negative | Positive |
| --- | ---: | ---: | ---: |
| Cleaned training pool | 39,529 | 6,367 | 33,162 |
| Shared train | 31,623 | 5,094 | 26,529 |
| Shared validation | 7,906 | 1,273 | 6,633 |
| Official test | 10,211 | 1,670 | 8,541 |
| `test_no_text_overlap` | 9,314 | 1,526 | 7,788 |

Member 1's cleaning normalizes Unicode and common Arabic letter variants while keeping `ئ`, removes tashkeel and tatweel, standardizes Arabic-Indic/Persian digits and decimal values, replaces other punctuation/symbols with spaces, shortens stretched Arabic letters and collapses adjacent repeated Arabic words. Full reviews, whole words and negation are retained. The documented original export removed 1,313 extra exact training records and three empty reviews; separate records with identical cleaned wording can remain.

Member 2 selected the first fold of `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, grouped by exact cleaned text. **Use frozen `split_membership.csv`; do not regenerate folds for comparison.** Train and validation partition the cleaned pool and share no source row IDs or identical cleaned texts. Evaluation labels come directly from existing cleaned exports.

Member 3 fitted TF-IDF on shared training text only, then transformed all evaluation splits with that same vocabulary/IDF. Settings: word unigrams/bigrams, `token_pattern=r"(?u)\b\w+\b"`, `min_df=2`, `lowercase=False`, `sublinear_tf=True`, L2 normalization, no stopword filtering. Matrices have 247,204 columns. Train/validation/test/secondary contain 30/3/9/8 zero-feature rows; these remain in evaluation. BoW uses matching tokenization, n-grams, minimum frequency and training-only fitting. DT/XGBoost retain shared TF-IDF columns ranked by chi-squared on training alone.

### Official benchmark overlap

The official test is preserved in full. **897 of its 10,211 rows (8.7846%) match cleaned text in the full training pool**: 701 match train, 196 match validation. `test_no_text_overlap` excludes exactly these 897 rows without changing labels or fitting a new model. It is a subset of official test, not an independent benchmark.

The historical **620 exact source-record matches** concern matching original identifiers, rating and original text. This narrower definition must not be conflated with cleaned-text matching. Raw files are absent locally, so 620 is retained as documented historical evidence rather than independently remeasured during integration.

The cleaned pool retains 796 extra identical-text rows and 10 conflicting-label text groups (51 rows); official test retains 231 extra identical-text rows and two conflicting-label groups (14 rows). Exact-text grouping prevents training/validation group overlap. Near-duplicates and review-ID grouping cannot be fully audited from cleaned exports alone.

## Evaluated configurations

All settings were selected on validation, not test. Existing artifacts and parameters are preserved; integration does not retrain or regenerate features.

| Configuration | Selected settings | Prediction file / column |
| --- | --- | --- |
| Multinomial NB | `alpha=0.06`, equal priors (`fit_prior=False`), shared TF-IDF | `member1_results/naive_bayes_predictions.csv` / `pred_tfidf` |
| Logistic Regression | `C=10`, balanced weights, `liblinear`, shared TF-IDF | `member2_results/logistic_regression_predictions.csv` / `pred_tfidf` |
| Linear SVM - TF-IDF | `C=1`, balanced weights | `member3_results/linear_svm_predictions.csv` / `pred_tfidf` |
| Linear SVM - BoW | `C=0.01`, balanced weights | Same SVM CSV / `pred_bow` |
| Decision Tree | 2,000 train-ranked features, entropy, random splitter, `min_samples_split=109`, negative weight 1.795760; threshold **0.42** | `member4_results/member4_predictions.csv` / `pred_dt` |
| XGBoost | 20,000 train-ranked features, 1,324 trees, learning rate 0.059563, depth 8; threshold **0.65** | Same Member 4 CSV / `pred_xgb` |
| Random Forest | 60 trees, depth 120, leaf minimum 2, balanced weights, seed 42 | `Abdulla khaled results/random_forest_predictions.csv` / `pred_tfidf` |
| Complement NB | `alpha=0.1`, balanced training sample weights | `Abdulla khaled results/complement_nb_predictions.csv` / `pred_tfidf` |

Full Member 4 settings are in `member4_results/models/*_meta.json` and `*_best_params.json`. Preserve selected-feature indices and decision thresholds when loading those models; default class predictions need not reproduce the chosen configuration.

Every prediction file contains 27,431 rows: 7,906 validation, 10,211 test and 9,314 secondary-test rows. Required columns are `row_index`, `split`, `label`, and the registered prediction column. Repeated IDs across test and its subset are intentional. Each `(split, row_index)` must be unique, labels must match ground truth, predictions must be binary, and membership must exactly match every frozen split. Missing or invalid inputs stop evaluation.

## Current comparison

Recomputed from saved predictions using Member 4's unchanged metrics. Rows are ordered by official-test Macro F1; descriptive ranking does not establish statistically significant superiority.

| Configuration | Validation Macro F1 | Official-test Macro F1 | No-text-overlap Macro F1 |
| --- | ---: | ---: | ---: |
| Linear SVM - TF-IDF | 0.800669 | 0.815500 | 0.803416 |
| Logistic Regression | 0.801751 | 0.815111 | 0.802823 |
| Multinomial NB | 0.801206 | 0.798517 | 0.786533 |
| Linear SVM - BoW | 0.788495 | 0.794074 | 0.782900 |
| Complement NB | 0.789711 | 0.786537 | 0.775665 |
| XGBoost | 0.768417 | 0.769573 | 0.763619 |
| Random Forest | 0.737045 | 0.746532 | 0.738848 |
| Decision Tree | 0.692281 | 0.703231 | 0.690012 |

[all_model_results.csv](team_results/all_model_results.csv) contains all **24 configuration/split rows**: accuracy, Macro F1, macro precision/recall, both classes' precision/recall/F1/support and confusion counts. Negative performance matters because approximately 84% of reviews are positive.

Generated outputs under `team_results/`:

- `configuration_status.csv`: eight input checks, paths, row counts and prediction hashes.
- `validation_vs_test.csv`, `official_vs_no_text_overlap.csv`: all configurations' scores and signed descriptive differences.
- `negative_class_results.csv`: negative precision, recall and F1 on all three splits.
- `test_macro_f1_bootstrap_ci.csv`: descriptive 95% row-bootstrap intervals, 2,000 resamples, seed 42.
- `paired_test_macro_f1_differences.csv`: paired Macro F1 intervals for all 28 configuration pairs using identical row resamples.
- Nine PNGs in `figures/`: accuracy and Macro F1 across splits, negative-class performance, three confusion-matrix grids (24 matrices total), validation/test and official/secondary comparisons, and individual intervals.
- `evaluation_run.json`: software versions and evaluation input/output hashes.

Individual interval overlap is not a test of paired differences. Paired intervals are exploratory, unadjusted for multiple comparisons and assume independent rows despite repeated/related reviews. No significant superiority claim is made. Do not use test scores or intervals to retune models.

## Reproduce comparison without training

Run from the repository root with Python 3.12. The checked environment uses Python 3.12.10; direct dependency versions are pinned in [requirements-evaluation.txt](requirements-evaluation.txt).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-evaluation.txt
python -B scripts/run_team_evaluation.py
python -B -m unittest discover -s tests -p test_team_evaluation.py
python -B scripts/verify_integration.py
```

Create the environment only if it does not already exist. The runner uses the selected Python interpreter without modifying installed kernelspecs. It executes **only `team_model_evaluation.ipynb`**, refreshing its outputs and `team_results/`. It neither requires XGBoost/Optuna nor loads estimators, runs member training notebooks or regenerates datasets/features.

[artifact_sha256.json](team_results/artifact_sha256.json) records reference hashes of 64 preserved files, the three Member 1 imports, and Member 5's 26 retained code cells including original outputs. Default validation checks these references, prediction contracts, complete evaluated coverage, audit metrics and output provenance. It works after committing or cloning, without historical Git objects, an empty index, a fixed HEAD or local session snapshots. Binary artifact hashes remain exact. Text files may differ only by LF/CRLF line endings; numerical values and other content must remain unchanged. The stored status/provenance hashes describe the original evaluation run and are checked with that same newline-only allowance. No line-ending rewrite or `.gitattributes` migration is needed.

The stricter **temporary pre-commit preservation check** is separate:

```powershell
python -B scripts/verify_integration.py --scope preservation
```

Run it only before the first integration commit. It requires the ignored `.unlazy/labr-integration/` session snapshot, original HEAD, empty index, byte-for-byte original files and Member 1's original Git object. It intentionally expires after committing and is excluded from default validation. The historical local `integration_manifest.json` is also kept under ignored `.unlazy/labr-integration/`, not among permanent comparison results.

Member 5 cleanup removed only original one-based cells **2, 10, 13, 14 and 31**: two blanks, code-printing diagnostics, a duplicate RF fit and a diagnostic count. Fourteen Markdown sections were added. All other code and outputs remain, including class distribution, alignment/leakage checks, majority/original/balanced experiments, tuning, evaluation, plots/reports, error analysis, exports and reload checks. Its notebook was not executed during cleanup.

## Original-workflow reproduction and remaining gaps

Full training reproduction is separate from comparison reproduction and is unnecessary for integrating current results.

- **Missing raw inputs:** `reviews.tsv`, `2class-unbalanced-train.txt`, `2class-unbalanced-test.txt`, and the dataset-guide PDF referenced by EDA are absent. Obtain course-provided inputs before raw EDA/cleaning. Current comparison does not need them.
- **Optional text-bearing split tables:** `shared_splits/train.csv`, `validation.csv`, `test.csv`, `test_no_text_overlap.csv`, and `split_manifest.csv` are intentionally local and absent. Member 3's notebooks expect them. Reconstruct rows in frozen membership order from cleaned sources if needed and verify IDs; do not silently choose new folds. The evaluator does not need these tables.
- **Persistence gaps:** final fitted Multinomial NB and SVM estimators are absent. Saved predictions suffice for evaluation. Recover fitted objects from original authors if needed before considering retraining. LR, DT, XGBoost, RF and Complement NB artifacts are present.
- **Artifact environments differ:** shared metadata records Python 3.12.0, scikit-learn 1.9.1, pandas 3.0.1, scipy 1.18.1, numpy 2.5.5 and joblib 1.6.0. Checked evaluation uses pandas 3.1.1. Member 4 records Python 3.10/scikit-learn 1.6.1/XGBoost 3.2.0. Scikit-learn does not support persisted estimators across differing versions; use original environments for reliable artifact reproduction ([official guidance](https://scikit-learn.org/stable/model_persistence.html)).
- **Audited inference coverage:** saved LR/RF/Complement NB/DT reproduced all stored predictions. DT emitted a 1.6.1-to-1.9.1 version warning. XGBoost JSON, 20,000 indices and 1,324 trees were verified structurally; runtime inference was not checked because XGBoost is absent locally. XGBoost and Optuna are unnecessary for this evaluator.
- **Tuning history:** Member 4's database has 300 completed DT trials, 10 completed XGBoost trials and one unfinished XGBoost trial. Saved settings use completed trials. Do not restart searches to generate comparisons.

Source commits and original member notebooks preserve attribution. This local implementation does not generate the academic report or presentation or publish repository changes.

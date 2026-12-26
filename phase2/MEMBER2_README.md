# Member 2 — Phase 2 Logistic Regression

Copy the contents of this package into the repository's existing phase2 directory. Preserve phase2/shared_data and all Phase 1 files. The final run uses the frozen five-class data and Member 3's Phase 2 shared TF-IDF matrices.

## Reproduce
From the repository root:
    python -m pip install notebook pandas numpy scipy scikit-learn joblib
    python -m notebook

Open phase2/member2_logistic_regression.ipynb. Keep PROVISIONAL=False for the team run. The notebook validates the original dataset file hashes, row IDs, and shared matrix row order. It does not repeat cleaning or splitting. If the shared feature files are unavailable, run Member 3's feature notebook first.

The first solver attempted was SAGA, but it was stopped because higher-C balanced configurations were very slow. All final configurations are rerun consistently with L-BFGS, which implements multiclass logistic regression. Selection uses validation Macro-F1, testing C=0.01, 0.1, 1, 10 separately for unweighted and balanced class weighting. Nonconverged configurations are not selected.

The official test contains known ID/text overlaps with the development pool. The diagnostic test is the fixed 11,363-row subset without known overlaps. Neither test set is used for hyperparameter selection. The test comparisons are descriptive.

Results are in phase2/member2_results. Predictions include row_index, split, true rating, prediction, and variant for unified team evaluation.

## Final selected configuration
Balanced, C=1, validation Macro-F1=0.424000. All eight L-BFGS configurations converged. Official test: accuracy=0.482808, macro-F1=0.445580, weighted-F1=0.484716. Diagnostic test: accuracy=0.460002, macro-F1=0.420883, weighted-F1=0.461976.

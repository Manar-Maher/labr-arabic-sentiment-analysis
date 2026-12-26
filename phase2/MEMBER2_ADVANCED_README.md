# Member 2 — supplemental improved Logistic Regression

## What to copy
Copy the contents of this patch's phase2 folder into the existing repository's phase2 folder. All files are additions. Do not overwrite the shared_data or shared_tfidf directories or the original member2 notebook/results.

Open member2_logistic_regression_advanced.ipynb in VS Code from the repository root or phase2 directory. Select the kernel with numpy, pandas, scipy, scikit-learn, joblib and threadpoolctl. Run All. The notebook has already been executed against the frozen dataset. It verifies the hashes and sample ordering of shared data/features. The supplementary notebook refits the validation-selected settings and writes the advanced results into member2_advanced_results.

## What changed
- Existing word TF-IDF is unchanged.
- Auxiliary light stemming + train-fitted TF-IDF.
- Four cumulative logistic classifiers per representation (ratings 1–5).
- Partial training class weights, equal-weight blend of word and word+stem ordinal model probabilities, class-score adjustment.
- Historical validation grids included. The notebook reproduces the locked winning configuration; it does not rerun every historical trial.
- Official test and diagnostic test metrics, 5×5 confusion matrices, per-class metrics, row-indexed predictions and trained parameters.
- Keep the original multinomial Logistic Regression unweighted/balanced baselines in the team table. Report this supplementary model as another experiment because it uses unique auxiliary features.
- The original official test has known development-pool ID/text overlap. It was evaluated in earlier exploratory rounds. Validation is used to choose settings; these results should not be presented as independently blind confirmation.

## Git commands
From your repository on the member2 branch (after copying the files):
    git add -- phase2/member2_logistic_regression_advanced.ipynb phase2/MEMBER2_ADVANCED_README.md phase2/member2_advanced_results
    git status
    git commit -m "Add supplementary ordinal logistic regression with Arabic stemming"
    git push -u origin phase2-member2

Check that no shared_data, shared_tfidf or Member 3 files appear in the staged changes.

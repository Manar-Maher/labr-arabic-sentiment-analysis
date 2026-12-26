# LABR Phase 2 — Member 3

Copy the contents of this archive into the same repository root on branch phase2-multiclass. Preserve the existing phase2/shared_data directory and all Phase 1 files. Create a separate task branch before committing.

## Run from repository root
    python -m pip install notebook pandas numpy scipy scikit-learn joblib
    python -m notebook

Run phase2/member3_feature_extraction.ipynb, then phase2/member3_linear_svm.ipynb.

The feature notebook verifies the frozen shared data files and their row-index fingerprints. The TF-IDF and CountVectorizer use word unigrams/bigrams, min_df=2, no lowercasing and the Phase 1 token pattern. TF-IDF uses sublinear TF. Both fit exclusively on training text, then transform validation and official test. The matrices are sparse CSR. The diagnostic subset is selected using the official test's diagnostic_eligible flag, with no refitting.

The shared TF-IDF files go in phase2/shared_tfidf and match the Member 2 notebook's expected file names. Bag-of-Words files go in phase2/shared_bow. Each folder contains the fitted vectorizer, three compressed sparse matrices, ordered row-index CSVs, and a summary with data and feature file hashes and software versions. Only load trusted team joblib files.

The SVM notebook trains LinearSVC for each of TF-IDF and BoW, with and without balanced class weights. C is tuned over 0.01, 0.1, 1, 10 using validation Macro-F1. Nonconverged models are excluded from selection. Outputs go in phase2/member3_results (validation grid, selected models, metrics for both weighting variants, row-index predictions, per-class reports, confusion matrices, and selected settings).

Official test scores should be interpreted in light of known development-pool ID/text overlaps. Diagnostic results cover the 11,363 eligible reviews. Neither test set is used for tuning.

## Final SVM implementation

The final LinearSVC uses the primal solver (dual=False), tol=0.001, max_iter=3000, random_state=42. The initial raw-count BoW fit was stopped because it was slow; the final comparison uses L2-normalized count vectors (not TF-IDF) so the document scale matches the TF-IDF representation. Raw CountVectorizer matrices in shared_bow remain unchanged. Apply sklearn.preprocessing.normalize(matrix, norm="l2") before predicting with the BoW SVM model. All 16 final validation configurations use the same solver and tolerance. The four independent tuning groups run in parallel.

## Actual completed results
model,variant,C,split,n,selected_on_validation,accuracy,macro_f1,weighted_f1,representation
Linear SVM,balanced,0.1,validation,9807,True,0.4767003161007443,0.4211796151114443,0.464382324914955,tfidf
Linear SVM,balanced,0.1,test,12651,True,0.4985376650067188,0.4493599344873845,0.48913176062296,tfidf
Linear SVM,balanced,0.1,diagnostic_test,11363,True,0.4735545190530669,0.4216437194530671,0.4632196438210185,tfidf
Linear SVM,balanced,0.1,validation,9807,True,0.4643621902722545,0.4073625858683137,0.4536838110274984,bow
Linear SVM,balanced,0.1,test,12651,True,0.4768792980792032,0.4229613293040265,0.4680854403435942,bow
Linear SVM,balanced,0.1,diagnostic_test,11363,True,0.4607057995247733,0.4048496292348177,0.4518642930129577,bow

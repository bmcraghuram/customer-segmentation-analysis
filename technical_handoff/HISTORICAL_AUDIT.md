# Historical code audit

All six original scripts, notebook and technical_report.md are preserved unchanged. README before CustomerIQ is archived under archive/README_CAPSTONE.md. Main and research-validation branches are preserved.

01_clean_features.py drops missing income and removes high income/old birth years; CustomerIQ retains them and compares robust preprocessing. It infers age from 2015 and computes tenure relative to maximum enrollment: neither identifies outcome-time age/tenure. It adds deal purchases to channel counts, which can double count. It drops IDs/constants but retains Response, AcceptedCmp and Complain.

02_encode_pca.py carries all remaining fields, including Response, into global scaling/PCA. That would leak outcome information into any downstream response prediction. It fits preprocessing on the whole dataset and imposes an arbitrary education order. CustomerIQ excludes those outcome-adjacent fields and fits transformations inside grouped training folds; categorical features use unscaled one-hot blocks.

03_cluster_comparison.py uses internal metrics on one full-data representation. Useful geometric diagnostics, not independent evidence of natural categories. 04_stability.py calls 80% sampling without replacement bootstrap; it is subsampling, and its preprocessor is not refit. CustomerIQ distinguishes subsampling stability from statistical bootstrap and refits representations.

05_supervised_validation.py predicts globally derived cluster labels from the features used to construct them. It measures reproducibility of assignments, not independent evidence that segments are real or useful for response prediction. 06_sensitivity_check.py calls features behavioral-only while still including Income, Age, Kidhome and Teenhome. CustomerIQ separates behavioral, demographic, mixed and RFM feature sets.

Notebook narrative repeats these historical conclusions; its recorded outputs are historical and are not reused as CustomerIQ performance evidence. No client-confidential capstone dataset was accessed.

# Model cards

## Selected model

mixed_logistic, configuration 0, seed 17. Artifact registry runs/v1/registry.json, preprocessing schema v1. Mixed behavioral aggregates plus Income, Year_Birth, Kidhome, Teenhome and one-hot Education/Marital_Status. No campaign history, complaint, IDs or dates. Standardize numeric features and impute training medians; unseen categories become all-zero blocks. Coefficients and preprocessing stored in safe JSON. Fit development training subset with disjoint stopping subset reserved consistently across families. Calibration: beta, trained from seed-17 out-of-fold development probabilities; .5 classification threshold fixed.

Intended use: local, retrospective educational research and explicitly hypothetical targeting scenarios. Not validated for live campaigns, financial decisions, sensitive eligibility, causal uplift, CLV or cross-population deployment. Mixed demographic model must undergo domain/ethics review before business use. Behavioral-only baseline is available for comparison, not automatically selected on final results.

AP 0.401764, ROC-AUC 0.840187, Brier 0.101693; uncertainty intervals in STATISTICAL_ANALYSIS.json. Full per-model discrimination, calibration, confusion matrices and budgets in RESPONSE_MODEL_RESULTS.csv. Primary metrics are on one grouped public-data holdout, not an external or untouched historical dataset.

## Segment assignment

Fixed K-means k=3 on development-standardized behavioral features. Native nearest-center assignment. Geometric assignment ambiguity is a distance ratio, not a posterior probability of a true customer class. Density/hierarchical/spectral research extensions are not deployed. No natural category interpretation. AE/DEC are custom bounded exploratory representations; no novelty claim.

## Other systems and provenance

Official XGBoost, LightGBM, CatBoost, sklearn ensembles and logistic baselines; official InterpretML EBM; author packages rtdl_revisiting_models (FT-Transformer), tabm (TabM), pytabkit (RealMLP). Exact versions, licenses, URLs in runs/v1/implementation_audit.csv. DreamQuark PyTorch TabNet is a third-party reproduction and is explicitly not an evaluation of Google's original implementation. Custom residual MLP has a residual 64-unit block, dropout/weight decay, early stopping and three independent seeds; focal/weighted/balanced-sampling variants are exploratory.

TabPFN checkpoint candidate is official Prior-Labs/tabpfn_3_5/tabpfn-v3.5-20260909.safetensors. License check failed before checkpoint acquisition; no numerical comparison. Official model card states synthetic pretraining, but no independent pretraining audit or exclusion of benchmark-design overlap. Never substitute older or mirrored weights to bypass acceptance. Original Google TabNet uses missing TensorFlow 1 APIs and is excluded. RealMLP learned safetensors are saved; reconstruction is currently research-only because no adapter for its fitted object graph is implemented. Full serialization outcomes list passed/blocked per model.

# Locked protocol v1 — defined before new outcome experiments

The original analysis and public dataset have already been viewed historically. This is a newly locked holdout for a reanalysis of a familiar public dataset, not a never-observed external dataset. No forward-in-time or causal validity is asserted. Baseline commit: 7c4b5bf. Research-validation branch: 77104ed.

## Questions and directional hypotheses

RQ1/H1: segment assignments, mixture memberships or learned embeddings improve average precision (AP) over matched logistic regression on the same behavioral inputs. Primary contrast: hard K-means hybrid minus direct logistic, one fixed configuration. Secondary contrasts exploratory.
RQ2/H2: the best eligible modern architecture improves development AP over the best gradient booster. A missing official model is excluded, never assigned a synthetic score. A bounded benchmark cannot establish architecture-wide superiority.
RQ3/H3: encoding, categorical weighting, scaling and representations materially change assignments (ARI < .8 is a descriptive sensitivity flag, not a universal standard).
RQ4/H4: calibration improves Brier score. Ranking-based budget targeting need not improve under a monotonic calibration map. Hypothetical expected-value targeting is evaluated separately.
RQ5/H5: corruption reduces AP/calibration/targeting performance; compare matched observations and equal corruption draws.
RQ6/H6: uncertainty selection lowers error at reduced coverage; entropy primarily measures boundary proximity, not epistemic reliability.

## Data and partitions

SHA256 the raw TSV. Remove identical non-ID records; quarantine conflicting outcomes for identical non-ID predictors. Keep legitimate outliers; no label-informed outlier removal. Never feed IDs, Response, AcceptedCmp1–5, Complain, Z_CostContact, Z_Revenue or Dt_Customer into primary models. Product/purchase aggregates have unverified observation windows: results are retrospective associations. Enrollment dates do not time campaign outcomes. Tenure and age at outcome cannot be established; raw birth year is demographic only.

Primary holdout: first fold of shuffled stratified-group 5-fold split, seed 20261203, after deterministic deduplication. Group on identical primary behavioral and demographic covariates, even where campaign metadata differ, to prevent near-duplicate leakage. Persist opaque covariate hashes and partition. Development seeds 17, 43, 89; identical 3-fold stratified-group partitions per seed for every model. Inner selection uses each outer training partition: first fold of a 5-fold stratified-group stop/selection split; fit preprocessors only on inner training, then fixed fitted pipelines predict outer validation. Thus outer development predictions are out of sample for all transformations. Calibration selection and thresholds use development only. No test-score model selection.

Every classical family gets two prespecified capacity/regularization settings. Neural families get one small architecture and identical maximum 60 epochs, patience 8, batch 128, AdamW where applicable; TabNet/RealMLP use official training loops with capped epochs. Outer-fold AP chooses family configuration globally on development; this produces optimistically selected development summaries, not unbiased nested-CV performance estimates. Report raw per-trial/seed/fold predictions. No significance claims using development scores. Each candidate's stopping split is disjoint from outer validation. CPU threads bounded to 2. Model failures recorded verbatim. No paid services. Per neural fit soft wall budget 120 seconds (checked between epochs); TabPFN subprocess hard budget 180 seconds. Max overall planned grid: 3 seeds × 3 folds × 2 configs per conventional family; 9 fits per neural family. Record actual exceptions, convergence and durations.

## Selection, calibration and freezing

Select family/config by mean outer-development AP. Ties within .005 prefer lower development Brier, then fewer parameters or faster fit. AP = sklearn non-interpolated average precision; PR-AUC = trapezoidal integral of precision versus recall, reported separately. Class predictions use fixed .5 threshold. Compare none, sigmoid on logit probabilities (Platt), isotonic and beta (log p, -log(1-p)) using a further development split: fit calibrators on one half of saved OOF predictions, assess Brier on the other. Choose lowest validation Brier; refit calibrator on all selected OOF predictions. Its training predictions are not used to claim calibration success. Before final evaluation write selection_freeze.json with protocol hash, winning config, selected calibration, fixed threshold, splits and candidate inventory hashes. Final fit uses development only with internal stopping subset. Open holdout once for every fixed candidate; no adjustment thereafter. Extensions after that are exploratory and cannot revise the primary release selection.

## Segmentation

Train only on development predictors. Compare standard, robust, log spending, PCA (90% variance), autoencoder, denoising autoencoder, mixed categorical weight .25/1/2, demographic only, nonredundant behavior and RFM. K-means k=2/3/5; other algorithms k=3 or prespecified density settings. Full segmentation grid is descriptive, unsupervised and never selected with test outcomes. K-medoids bounded to 600 points, deterministic farthest-first/PAM swap implementation explicitly labeled custom. Spectral bounded to 600 points. Agglomerative, density and spectral models are research-only (no production assignment). K-means/GMM/BIRCH native prediction or explicit nearest-center assignment only. DEC is a custom bounded exploratory implementation, not claimed as an official architecture evaluation.

Stability: five independent 80% subsamples, refit complete preprocessing and representations, evaluate ARI/AMI on the same common development reference observations using nearest labeled training neighbor for noninductive algorithms. Distinguish this research extension from native assignment. Segment minimum size, noise, internal indices, uncertainty, demographics' explained between-segment variation, held-out profiles and response rates reported descriptively. No natural-category claim.

## Inference and decisions

Paired customer bootstrap (1,000 draws, seed 31415), common resampled indices, 95% percentile intervals. AP difference primary contrast; exploratory intervals for other models. H1 confirmatory support only if paired AP difference CI excludes 0; acknowledge one public dataset. No repeated-seed pseudo-replication. Any multiple confirmatory family uses Holm correction; otherwise explicitly exploratory.

Budgets 5/10/20/30/50%, floor(n*fraction), deterministic row-hash tie break. Random, RFM, segment rate, direct, hybrid and uncertainty-aware rankings. Expected value = p*assumed_response_value - contact_cost; this is response association, not incremental profit. Variable-cost optimization uses exact dynamic programming for integer cents on a bounded cohort or a documented fractional/greedy heuristic with no optimality claim.

Selective prediction: entropy, margin, bootstrap disagreement, split conformal with 90% nominal marginal coverage under exchangeability; use a distinct final-development calibration split for conformal and a predictor trained without it. Evaluate error/Brier risk, AP and set coverage at 100/90/75/50% coverage. No guarantees under shift.

Robustness: matched MCAR 10/30/50%; MAR high-spend missingness; MNAR value-dependent missingness explicitly simulated; standardized noise .1/.5; spend ×10 for 5% of rows; global spend units ×100; demographic relabeling; reweight high-spend customer composition; simulated prevalence .1/.3 via class reweighting; development sample sizes 25/50/100%. No refitting on corrupted test observations. Shortlist fixed pretest to direct logistic, best booster and overall winner. Report any overlapping shortlist only once.

Permutation importance and partial dependence use development assessment data; CatBoost native TreeSHAP where eligible. Subgroup labels require n≥30 and at least five positives/negatives for AUC, with denominators and bootstrap intervals. Small groups reported with suppressed unstable metrics. No causal discrimination claims. Historical scripts are evidence of prior methodology, not executed into the new pipeline.

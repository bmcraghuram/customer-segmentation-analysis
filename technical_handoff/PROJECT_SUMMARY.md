# CustomerIQ technical summary

CPU customer intelligence and decision support with preserved capstone history. Study asks whether unsupervised segmentation adds predictive and targeting value, whether modern tabular networks beat boosting, and how calibration, uncertainty and shift affect decisions.

Actual data: 2240 raw records; 182 exact non-ID duplicates removed; 38 conflicting-response rows quarantined; 2020 retained. Grouped holdout n=404, development n=1616. 306 completed outer development fits, 34 configurations, three seeds × three folds. Twelve representations × eleven clustering settings, five complete-pipeline subsamples each, plus predefined rule-based RFM. No GPU or paid resources.

Prespecified primary model: mixed_logistic, calibration beta. Holdout AP 0.401764, ROC-AUC 0.840187, Brier 0.101693. Direct behavioral logistic AP 0.368699; hard segment hybrid AP 0.370938. H1 AP difference 0.002239, grouped paired-bootstrap 95% interval [-0.007264, 0.011021]. Status: inconclusive. Configuration selection used development outcomes only. Final test comparisons are fixed; secondary analyses exploratory.

Original Google TabNet blocked by removed TensorFlow 1 APIs. DreamQuark reproduction labeled separately. TabPFN 10.3.0 blocked by human license acceptance; no weights or numerical scores fabricated. RealMLP learned tensors saved; its official fitted preprocessing object currently has no safe reconstruction adapter (research-only). See validation for actual release adapter status.

FastAPI serves verified data-only/native artifacts, a responsive research console, CSV batch scoring, constrained hypothetical targeting and controlled-shift monitoring. Local demonstration deployment, not an authenticated enterprise service. No causal inference, uplift, actual profit or CLV claims. All generated implementation and documentation are AI-assisted, requiring human scientific review.

# Research validation extension

Status: implemented with AI assistance; empirical execution and author review pending. Historical results in the original report have not been independently reproduced by this extension.

## Question
Do customer segments retain information about campaign response on held-out customers, beyond the training prevalence? How much predictive information is lost relative to direct supervised prediction?

## Protocol
Use a fixed stratified 75/25 random split (seed 42), with no Response or campaign outcome columns in clustering. Fit encoding, scaling, PCA and K-means on training rows only. Compare a two-cluster purchase/engagement representation and a five-cluster mixed demographic/behavioral representation. These choices are exploratory, motivated by previously inspected data, not a preregistered independent confirmation. Fit smoothed cluster response rates on training data. Evaluate held-out AUROC, average precision and Brier score against prevalence and direct logistic regression. Run from repository root:

```bash
python -m pip install -r requirements.txt
python research/outcome_validation.py
```

The script writes research/outcome_results.json. No new numeric outcomes are claimed until execution.

## Interpretation
The earlier random forest predicts algorithm-generated labels; this is a surrogate separability diagnostic, not external validation. High ARI measures reproducibility under the specific perturbation, not evidence of true population types. The earlier sensitivity script retains age, income and household variables; call that representation reduced-demographic, not strictly behavioral. Silhouette across different feature spaces is descriptive, not a controlled proof of improvement. The new comparison also changes k and representation jointly, so it cannot isolate their effects. Response is retrospective, and the dataset may contain behavior measured after the campaign; audit temporal provenance before interpreting predictive usefulness. Random splitting is not a prospective campaign test or causal estimate.

## Next experiments
- Factorial comparison of feature sets, scaling, categorical weighting and k with inner selection and outer evaluation.
- Refit all preprocessing within each stability resample; compare assignments on common held-out points with ARI.
- Report cluster sizes, uncertainty across splits, and paired bootstrap intervals conditional on trained models.
- Check dataset redistribution terms before further publication; keep employer/client data out of the repository.
- Record exact environment, input hash, run command and output artifacts.

## Contributions
The original capstone and retrospective analysis are historical work. This extension is a proposed AI-assisted implementation; the author should inspect, run, interpret, and document their own decisions before presenting it as completed research.

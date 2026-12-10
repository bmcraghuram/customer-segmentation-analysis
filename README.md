# CustomerIQ | Customer intelligence and decision science

**[Interactive research walkthrough](https://github.com/bmcraghuram/customer-segmentation-analysis/blob/customeriq-advanced/RESEARCH_WALKTHROUGH.ipynb)** — Start here for the scientific question, experimental design, step-by-step executable cells, result comparisons and interpretation. Open locally in JupyterLab to run the interactive controls. The notebook reanalyzes archived evidence; the original training and validation records remain authoritative.


**Research focus:** Tabular machine learning, longitudinal customer behavior, causal marketing and constrained optimization.

This is the public entry point to an extension of the original MSBA capstone-related analysis. The [advanced research implementation](https://github.com/bmcraghuram/customer-segmentation-analysis/tree/customeriq-advanced) is under review in [PR #2](https://github.com/bmcraghuram/customer-segmentation-analysis/pull/2); the original code is retained on main.

## 1. Research questions
- Does customer segmentation improve response prediction beyond direct supervised learning?
- How do modern tabular architectures compare with conventional baselines?
- Can temporal purchase histories support recommendations and finite-horizon spending forecasts?
- How do randomized marketing policies and budget constraints affect estimated decision value?

## 2. Data and methodology
1. Audit public dataset provenance, duplicate profiles, feature timing and eligible observations. The original industry client data are confidential and not included.
2. Compare RFM, clustering, conventional and modern tabular models using shared grouped development partitions and frozen selection.
3. Evaluate prediction, calibration, segmentation stability and retrospective targeting on held-out data.
4. Add separate chronological retail and randomized email studies; never join unrelated customers across datasets.
5. Compare response ranking, uplift policies and constrained optimization with appropriate uncertainty and assumptions.
6. Preserve predictions, protocols, reproducibility records and failed hypotheses; validate the local research application.

## 3. Key findings

| Study | Recorded result |
| --- | --- |
| Original response prediction | ROC-AUC 0.8402, AP 0.4018 |
| Original retrospective targeting | 2.74× prevalence lift; 32 of 59 responders captured targeting 80 of 404 customers |
| Incremental hard-segment AP | +0.0022; 95% interval crosses zero |
| Temporal recommendation | SVD minus popularity NDCG@20 +0.1020 (descriptive 95% interval 0.0962–0.1090) |
| Randomized email average effect | +7.74 pp visit probability (95% interval 6.33–9.24 pp) |
| Personalized uplift superiority | Not established at 20% budget |
| 90-day spending forecast | Selected hybrid MAE £622.12 vs historical £586.49; worse |

These are dataset-specific empirical findings, not realized commercial revenue, individual causal effects or a validated joined pipeline.

## 4. Start here
- [Advanced research README](https://github.com/bmcraghuram/customer-segmentation-analysis/blob/customeriq-advanced/README.md) — full setup and study sequence.
- [V1 evidence](https://github.com/bmcraghuram/customer-segmentation-analysis/blob/customeriq-advanced/technical_handoff/PROJECT_SUMMARY.md) · [V2 validation](https://github.com/bmcraghuram/customer-segmentation-analysis/blob/customeriq-advanced/technical_handoff/v2/FINAL_VALIDATION_REPORT.md) · [V3 handoff](https://github.com/bmcraghuram/customer-segmentation-analysis/blob/customeriq-advanced/technical_handoff/v3/HANDOFF_INDEX.md).
- [V3 protocol](https://github.com/bmcraghuram/customer-segmentation-analysis/blob/customeriq-advanced/technical_handoff/v3/RESEARCH_PROTOCOL.md) · [Reproducibility](https://github.com/bmcraghuram/customer-segmentation-analysis/blob/customeriq-advanced/technical_handoff/v3/REPRODUCIBILITY.md) · [Limitations](https://github.com/bmcraghuram/customer-segmentation-analysis/blob/customeriq-advanced/technical_handoff/v3/RESEARCH_LIMITATIONS.md) · [Contribution disclosure](https://github.com/bmcraghuram/customer-segmentation-analysis/blob/customeriq-advanced/technical_handoff/v3/CONTRIBUTION_DISCLOSURE.md).

## 5. Run the historical baseline on main
Clone this repository and install its requirements in an isolated Python environment. Open [Extended_Customer_Segmentation_Analysis.ipynb](Extended_Customer_Segmentation_Analysis.ipynb) or run the numbered scripts from the root. This is the archived initial analysis, not the advanced application; for the latter, follow the advanced README on its branch.

Historical caveats: predicting generated cluster labels is surrogate separability, not independent business validation; stability does not establish natural customer types. The earlier behavioral-only set included demographics, and silhouette across different feature spaces is not directly comparable. The advanced study corrects these interpretations. See [historical report](technical_report.md).

## 6. Research status
Unpublished empirical work. Development assistance and personal contribution boundaries are recorded in the contribution disclosure. Dataset/model rights are separate from the code license; no production deployment or independent scientific review claimed. Advanced branch remains unmerged pending rights and review checks.

# CustomerIQ
### Customer intelligence, temporal machine learning and causal marketing

This repository began with an MS Business Analytics capstone-related segmentation analysis. The extended research investigates whether segmentation adds predictive information, how to evaluate future customer behavior without leakage, and how to estimate marketing policy value under randomized treatment.

**[Explore the research implementation](https://github.com/bmcraghuram/customer-segmentation-analysis/tree/customeriq-advanced)** · [Interactive research notebook](https://github.com/bmcraghuram/customer-segmentation-analysis/blob/customeriq-advanced/RESEARCH_WALKTHROUGH.ipynb) · [Executed notebook](https://github.com/bmcraghuram/customer-segmentation-analysis/blob/customeriq-advanced/RESEARCH_WALKTHROUGH_EXECUTED.ipynb) · [Execution receipt](https://github.com/bmcraghuram/customer-segmentation-analysis/blob/customeriq-advanced/RESEARCH_EXECUTION_RECEIPT.json) · [Evidence index](https://github.com/bmcraghuram/customer-segmentation-analysis/blob/customeriq-advanced/technical_handoff/v3/HANDOFF_INDEX.md) · [Complete file map](https://github.com/bmcraghuram/customer-segmentation-analysis/blob/customeriq-advanced/REPOSITORY_MAP.md)

![Temporal recommendation results](https://github.com/bmcraghuram/customer-segmentation-analysis/blob/customeriq-advanced/technical_handoff/v3/figures/recommendation_ndcg.png?raw=true)

## Results at a glance

| Research question | Observed result |
| --- | --- |
| Campaign response ranking | 0.8402 ROC-AUC; 2.74× retrospective targeting lift |
| Incremental segmentation benefit | +0.0022 AP, interval includes zero |
| Temporal recommendations | +0.1020 NDCG@20 versus popularity |
| Randomized email average visit effect | +7.74 percentage points; 95% interval +6.33 to +9.24 |
| Personalized uplift over response ranking | Practical advantage not established |
| Advanced spending prediction | 6.1% worse MAE than history baseline |

The five datasets are separate research tasks. The recommendation result is offline ranking, and the randomized average effect does not establish individualized targeting superiority or actual profit.

## Explore the study

| Research phase | Start here |
| --- | --- |
| Original response study | [V1 evidence](https://github.com/bmcraghuram/customer-segmentation-analysis/blob/customeriq-advanced/technical_handoff/PROJECT_SUMMARY.md) |
| Robustness, modern tabular models and exact optimization | [V2 validation](https://github.com/bmcraghuram/customer-segmentation-analysis/blob/customeriq-advanced/technical_handoff/v2/FINAL_VALIDATION_REPORT.md) |
| Temporal retail, randomized treatment and policy evaluation | [V3 handoff](https://github.com/bmcraghuram/customer-segmentation-analysis/blob/customeriq-advanced/technical_handoff/v3/HANDOFF_INDEX.md) |
| Actual implementation | [Source code](https://github.com/bmcraghuram/customer-segmentation-analysis/tree/customeriq-advanced/customeriq), [reproduction guide](https://github.com/bmcraghuram/customer-segmentation-analysis/blob/customeriq-advanced/technical_handoff/v3/REPRODUCIBILITY.md) |
| Local dashboard | [Setup and screenshots](https://github.com/bmcraghuram/customer-segmentation-analysis/blob/customeriq-advanced/README.md) |

![Local retail dashboard](https://github.com/bmcraghuram/customer-segmentation-analysis/blob/customeriq-advanced/technical_handoff/v3/screenshots/retail-desktop.png?raw=true)

The advanced study remains on `customeriq-advanced` under [pull request #2](https://github.com/bmcraghuram/customer-segmentation-analysis/pull/2). It preserves the original capstone baseline and is not merged pending review of dataset/model rights and scientific limitations.

## Historical analysis on main

The original notebook and numbered Python scripts remain here for historical reproducibility. To inspect them, install the original dependencies in an isolated environment, open [Extended_Customer_Segmentation_Analysis.ipynb](Extended_Customer_Segmentation_Analysis.ipynb), or run scripts 01–06 in order. This is not the advanced application. See [the historical report](technical_report.md).

The original cluster-label classification measures surrogate separability rather than independent validation. Stability does not establish natural customer types, and silhouette scores from different feature spaces are not directly comparable. The advanced study corrects these interpretations.

[Research limitations](https://github.com/bmcraghuram/customer-segmentation-analysis/blob/customeriq-advanced/technical_handoff/v3/RESEARCH_LIMITATIONS.md) · [Contributions](https://github.com/bmcraghuram/customer-segmentation-analysis/blob/customeriq-advanced/technical_handoff/v3/CONTRIBUTION_DISCLOSURE.md)

Unpublished empirical work; no actual revenue, individualized causal effects, or fully deployed enterprise system claimed. The original industry dataset is confidential and not included.

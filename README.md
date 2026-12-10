# CustomerIQ | Reproducible customer intelligence and causal decision science

**[Interactive research walkthrough](RESEARCH_WALKTHROUGH.ipynb)** — Start here for the scientific question, experimental design, step-by-step executable cells, result comparisons and interpretation. Open locally in JupyterLab to run the interactive controls. The notebook reanalyzes archived evidence; the original training and validation records remain authoritative.


**Research focus:** Statistical learning, temporal prediction, causal inference, recommendation and constrained optimization.

## 1. Research questions
Does segmentation add predictive value, when do modern tabular models improve on conventional models, and can temporal and randomized experiments support more reliable customer decisions?

## 2. Study sequence
| Phase | Design and methods | Evidence |
| --- | --- | --- |
| V1 | Grouped campaign-response development; clustering, tabular models, calibration and budget ranking | [Summary](technical_handoff/PROJECT_SUMMARY.md) |
| V2 | Cohort-policy sensitivity; separate Bank and COIL benchmarks; official TabPFN; safe RealMLP reconstruction; exact optimization | [Validation](technical_handoff/v2/FINAL_VALIDATION_REPORT.md) |
| V3 | Chronological retail forecasting/recommendation; randomized Hillstrom policy evaluation; causal learners and exact constraints | [Handoff index](technical_handoff/v3/HANDOFF_INDEX.md) |

The historical capstone, deployed V1 response model and 1,714 frozen V1/V2 evidence files are preserved. The five datasets are distinct; no unrelated customer histories are joined.

## 3. Methodology
1. Audit sources, permissions, observation windows, duplicate groups, outcome definitions and potential leakage.
2. Define grouped development/holdout or chronological partitions; commit protocols and selection rules before final outcomes.
3. Fit training-only feature transformations and compare conventional, modern tabular and hybrid segmentation models.
4. Evaluate calibration, ranking, robustness and uncertainty; retain negative and inconclusive results.
5. Construct temporal RFM and purchase features; compare historical, direct and hybrid spending/repeat forecasts, censor-aware Cox and popularity/cosine/SVD recommendations.
6. Fit randomized-treatment S/T/X/R/DR learners and EconML causal forest; evaluate fixed policies with known assignment probabilities and grouped uncertainty.
7. Compare greedy and bounded exact budget optimization under explicit cost/value assumptions; validate model artifacts, API and local dashboards.

## 4. Results

| Study | Recorded result |
| --- | --- |
| Frozen V1 response model | AP 0.4018; ROC-AUC 0.8402; Brier 0.1017 |
| V1 targeting | 2.74× prevalence lift; 32/59 responders captured at ~20% budget |
| V1 hard-segment AP difference | +0.0022, interval −0.0073 to +0.0110; inconclusive |
| V2 exact vs greedy | Greedy suboptimal in 8/27 fixed instances; maximum assumed-objective gap 8.68% |
| V3 recommendation | SVD NDCG@20 gain +0.1020, descriptive interval [0.0962, 0.1090] |
| V3 randomized mens email vs no email | AIPW visit ATE 0.0774, interval [0.0633, 0.0924]; 8,456 held-out observations |
| V3 personalized uplift vs response ranking | Difference 0.0034 visits per eligible customer at 20% budget, interval [−0.0042, 0.0116]; prespecified meaningful benefit not established |
| V3 90-day gross spending | Hybrid MAE £622.12 vs £586.49 historical baseline on 2,768 September customers; 6.1% worse |

BG/NBD numerical failures and invalid initial Gamma-Gamma population-mean assumptions remain documented. The V3 two prespecified practical-improvement hypotheses were not supported. The separate Bank and COIL tasks are not direct external validation. The TabPFN benchmark is partial due to CPU limits.

![Dataset-specific retail application](technical_handoff/v3/screenshots/retail-desktop.png)

![Randomized policy uncertainty](technical_handoff/v3/figures/policy_uncertainty.png)

## 5. Reproduce and inspect
1. Clone the repository and check out `customeriq-advanced`. Read the [V3 protocol](technical_handoff/v3/RESEARCH_PROTOCOL.md), [reproduction instructions](technical_handoff/v3/REPRODUCIBILITY.md) and [data provenance](technical_handoff/v3/DATASET_PROVENANCE_AND_LICENSING.md).
2. Install the recorded CPU environment on Windows:
   ```powershell
   python -m venv .venv
   .venv/Scripts/python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
   .venv/Scripts/python -m pip install -r requirements-phase3.lock
   .venv/Scripts/python -m pip install . --no-deps
   ```
   On Linux use `.venv/bin/python`; consult the environment and reproduction records for compatibility.
3. Review frozen results before attempting retraining. Public retail evidence supports saved metric recomputation; Hillstrom record-level predictions and parameters require separately authorized local artifacts.
4. Launch the local research application:
   ```powershell
   .venv/Scripts/python -m customeriq.cli serve
   ```
   Open http://127.0.0.1:8000. V1 scoring remains unchanged; V3 modules are separate historical demonstrations.
5. Review [validation](technical_handoff/v3/FINAL_VALIDATION_REPORT.md) and [architecture](technical_handoff/v3/SYSTEM_ARCHITECTURE.md). Production-mode use requires [secure configuration](technical_handoff/v2/PRODUCTION_SECURITY.md) and a trusted V3 manifest pin. Local tests do not establish a live secure enterprise deployment.

## 6. Evidence and research boundaries
[Value](technical_handoff/v3/CUSTOMER_VALUE_RESULTS.csv) · [Retention](technical_handoff/v3/RETENTION_SURVIVAL_RESULTS.csv) · [Recommendations](technical_handoff/v3/RECOMMENDATION_FINAL_RESULTS.csv) · [Causal evaluation](technical_handoff/v3/CAUSAL_UPLIFT_RESULTS.csv) · [Hypotheses](technical_handoff/v3/HYPOTHESIS_STATUS.json) · [Model cards](technical_handoff/v3/MODEL_CARDS.md) · [Limitations](technical_handoff/v3/RESEARCH_LIMITATIONS.md) · [Contribution disclosure](technical_handoff/v3/CONTRIBUTION_DISCLOSURE.md).

Retail forecasts concern finite-horizon positive gross purchases, not net margin or permanent churn. Hillstrom redistribution rights remain unverified; raw records and record-level causal artifacts stay local. COIL rights conflict remains unresolved. Costs and values are assumptions, not realized profit; causal effects are average experimental contrasts, not identified individual effects. Docker runtime and independent scientific/security review remain outstanding.

Unpublished empirical research. Development assistance and personal contribution boundaries are documented in the contribution disclosure. [Code license](LICENSE); data/model terms separate. [Original capstone](archive/README_CAPSTONE.md) · [V2 README](archive/README_CUSTOMERIQ_V2.md). [PR #2](https://github.com/bmcraghuram/customer-segmentation-analysis/pull/2) remains open for review; no merge or visibility change.

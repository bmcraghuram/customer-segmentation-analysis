# CustomerIQ
### From customer segmentation to reliable marketing decisions

CustomerIQ extends a capstone-related customer segmentation analysis into a sequence of empirical studies. It asks whether clusters improve supervised learning, whether more complex tabular models outperform direct baselines, and whether temporal histories and randomized marketing data support useful decisions.

The five datasets represent distinct tasks. CustomerIQ never joins unrelated customers or treats observational response as causal uplift.

[Research notebook (live controls)](RESEARCH_WALKTHROUGH.ipynb) · [Executed notebook](RESEARCH_WALKTHROUGH_EXECUTED.ipynb) · [Execution receipt](RESEARCH_EXECUTION_RECEIPT.json) · [V3 evidence index](technical_handoff/v3/HANDOFF_INDEX.md) · [Protocol](technical_handoff/v3/RESEARCH_PROTOCOL.md) · [Repository map](REPOSITORY_MAP.md)

![Temporal recommendation ranking](technical_handoff/v3/figures/recommendation_ndcg.png)

*Offline recommendation ranking improves against popularity; this is not measured sales impact.*

## Main findings

| Question | Result |
| --- | --- |
| Response prediction | Frozen calibrated logistic ROC-AUC 0.8402; AP 0.4018 |
| Retrospective campaign ranking | 2.74× prevalence lift; 32 of 59 responders captured among 80 of 404 customers |
| Does segmentation add predictive value? | Hard hybrid AP gain +0.0022, 95% interval −0.0073 to +0.0110 |
| Temporal recommendations | SVD − popularity NDCG@20 +0.1020, descriptive 95% interval 0.0962–0.1090 |
| Randomized email average effect | +7.74 pp visits (95% interval 6.33–9.24 pp) |
| Does individualized targeting beat response ranking? | +0.344 pp at 20% budget; interval crosses zero and practical threshold not established |
| Does the advanced spending model beat history? | £622.12 vs £586.49 MAE; advanced model 6.1% worse |

![Randomized policy estimates](technical_handoff/v3/figures/policy_uncertainty.png)

The estimated average randomized effect is distinct from personalized-policy superiority. Both prespecified V3 practical-improvement hypotheses were unsupported. Invalid BG/NBD and Gamma-Gamma fits remain documented. Exact optimization improves the stated objective in some bounded cases, not actual profit.

## Research pipeline

| Stage | Method and implementation | Evidence |
| --- | --- | --- |
| V1 data preparation | Feature engineering, profile-grouped splits, leakage checks and frozen cohorts: [data.py](customeriq/data.py) | [V1 summary](technical_handoff/PROJECT_SUMMARY.md) |
| V1 model research | [Segmentation](customeriq/segmentation.py), [representation](customeriq/representation.py), [models](customeriq/models.py), [neural models](customeriq/neural.py), [evaluation](customeriq/evaluation.py) | [V1 handoff](technical_handoff/) |
| V2 robustness and model comparison | [Cohort/benchmark](customeriq/followup/benchmark.py), [TabPFN](customeriq/followup/tabpfn.py), [safe RealMLP](customeriq/followup/realmlp.py), [decision optimization](customeriq/followup/decision.py) | [V2 report](technical_handoff/v2/FINAL_VALIDATION_REPORT.md) |
| V3 temporal data | Chronological snapshots, 90-day gross-positive spending and next-purchase outcomes: [data.py](customeriq/phase3/data.py) | [Split inventory](technical_handoff/v3/TEMPORAL_SPLIT_INVENTORY.json) |
| V3 forecasting | Historical/direct/hybrid spending, repeat prediction and censor-aware Cox: [retail.py](customeriq/phase3/retail.py) | [Value results](technical_handoff/v3/CUSTOMER_VALUE_RESULTS.csv), [retention](technical_handoff/v3/RETENTION_SURVIVAL_RESULTS.csv) |
| V3 recommender | Popularity, item cosine and SVD: [recommend.py](customeriq/phase3/recommend.py) | [Ranking results](technical_handoff/v3/RECOMMENDATION_FINAL_RESULTS.csv) |
| V3 causal policy | S/T/X/R/DR learners, EconML causal forest, known randomization and AIPW policy evaluation: [causal.py](customeriq/phase3/causal.py) | [Policy results](technical_handoff/v3/CAUSAL_UPLIFT_RESULTS.csv) |
| V3 optimization | Matched greedy and exact cost/count constraints: [decision.py](customeriq/phase3/decision.py) | [Exact cases](technical_handoff/v3/CAUSAL_EXACT_VS_GREEDY.csv) |
| Application | [FastAPI](customeriq/api.py), [V3 endpoints](customeriq/phase3/service.py), [security](customeriq/security.py), [browser interface](customeriq/web/) | [Architecture](technical_handoff/v3/SYSTEM_ARCHITECTURE.md), [validation](technical_handoff/v3/FINAL_VALIDATION_REPORT.md) |

The original capstone and V1/V2 evidence are preserved; the deployed V1 predictor is unchanged. The V3 protocol and development selections preceded final outcomes.

## Explore the application

![Local retail research dashboard](technical_handoff/v3/screenshots/retail-desktop.png)

Use the recorded Python 3.14 CPU environment. From a checkout of this branch:

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install -r requirements-phase3.lock
.venv/Scripts/python -m pip install . --no-deps
.venv/Scripts/python -m customeriq.cli serve
```

Open http://127.0.0.1:8000. Linux uses `.venv/bin/python`. The retail and randomized-policy modules are separate historical demonstrations. Read [secure configuration](technical_handoff/v2/PRODUCTION_SECURITY.md) before any non-loopback deployment; the V3 endpoints also require a trusted manifest pin. Docker and live TLS deployment remain untested.

## Reproduce the studies

1. Read [data provenance and rights](technical_handoff/v3/DATASET_PROVENANCE_AND_LICENSING.md), [protocol](technical_handoff/v3/RESEARCH_PROTOCOL.md) and [reproduction guide](technical_handoff/v3/REPRODUCIBILITY.md).
2. Use the walkthrough for archived per-customer retail metric recomputation and aggregate causal analysis, without training.
3. For full V3 execution, acquire authorized data, prepare snapshots, run `customeriq.phase3.retail develop`, `customeriq.phase3.recommend develop` and `customeriq.phase3.causal develop` as Python modules, freeze selections, then evaluate. Use a new version/output root; do not overwrite frozen V3.
4. Run decision/report/validation stages using the exact commands in the reproduction guide. Hillstrom customer-level predictions and learned parameters require authorized local evidence; only aggregate results are distributed.
5. Compare [validation](technical_handoff/v3/FINAL_VALIDATION_REPORT.md), [model cards](technical_handoff/v3/MODEL_CARDS.md) and [hypothesis results](technical_handoff/v3/HYPOTHESIS_STATUS.json).

## Scope and research records

[Limitations](technical_handoff/v3/RESEARCH_LIMITATIONS.md) · [Contribution disclosure](technical_handoff/v3/CONTRIBUTION_DISCLOSURE.md) · [Historical capstone](archive/README_CAPSTONE.md) · [V2 README](archive/README_CUSTOMERIQ_V2.md)

Unpublished research. Bank and COIL are separate prediction benchmarks; COIL rights conflict and Hillstrom redistribution rights remain unresolved. TabPFN evaluation is partial. Spending is finite-horizon gross positive purchases, not lifetime value or margin. No identified individual causal effects, actual revenue or independent scientific/security review. [Pull request #2](https://github.com/bmcraghuram/customer-segmentation-analysis/pull/2) is open for review.

## Evidence verification

[Full-table numerical reanalysis](EVIDENCE_REANALYSIS.json) · [Run the source and notebook validation](RESEARCH_EXECUTION.md). The audit distinguishes recalculation from fresh training and records failure states explicitly.

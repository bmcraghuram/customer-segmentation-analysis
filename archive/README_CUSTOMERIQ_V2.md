# CustomerIQ

**CPU customer intelligence research, safe model serving and explicit decision optimization—with real experiments and preserved evidence.**

CustomerIQ studies whether segmentation improves response prediction beyond direct learning, whether modern tabular networks improve small-data prediction, and how cohort selection, calibration and uncertainty affect targeting. It extends the original MSBA capstone on a separate development branch. Main, research-validation, the original notebook/scripts and all frozen v1 models/predictions remain preserved. [PR #2](https://github.com/bmcraghuram/customer-segmentation-analysis/pull/2) is for review; nothing is merged.

## Actual findings

- **Frozen v1:** 306 development fits. The selected calibrated mixed-feature logistic achieved holdout AP **0.4018**, ROC-AUC **0.8402**, Brier **0.1017**. Hard-segment hybrid minus direct logistic AP was **+0.0022**, grouped bootstrap 95% interval **[−0.0073, +0.0110]**: incremental predictive benefit was inconclusive.
- **Cohort sensitivity:** exact duplicates, retained conflicting outcomes, full profile-group retention and historical cleaning were compared on matched partitions, two seeds and three folds. Removing conflicting outcomes changes the cohort's response prevalence; it is not evidence those records are errors. Every new original-holdout result is exploratory. [Results](technical_handoff/v2/DATASET_SENSITIVITY_RESULTS.csv).
- **Separate public benchmarks:** official UCI Bank subscription and COIL insurance ownership were evaluated with conventional, author TabM/FT-Transformer/RealMLP and segmentation-hybrid systems. Each uses the same 4,000-row capped development cohort across models. These distinct outcomes are **not direct external validation** of marketing-response probabilities.
- **RealMLP reconstruction completed:** allowlisted data-only graph plus safetensors reproduces preserved tensors exactly, with probability parity within **1e-5**. No pickle or user-supplied model loading. [Parity evidence](technical_handoff/v2/REALMLP_RECONSTRUCTION.json).
- **Exact decision optimization:** on 27 fixed 80-customer integer-cost instances, greedy was suboptimal in **8**, with maximum assumed-objective gap **8.68%**. Lift/capture have grouped bootstrap intervals. These are hypothetical response-value scenarios, not actual profit or causal uplift.

| Separate benchmark | Development-selected system | Test rows | Calibrated AP | Brier ↓ |
|---|---|---:|---:|---:|
| bank | catboost | 9,042 | 0.3631 | 0.0895 |
| coil | catboost | 4,000 | 0.1527 | 0.0540 |

Bank excludes call duration/current-campaign fields; COIL's official split is modified by training-profile overlap purging and capping. Scores are not comparable to unrestricted published leaderboards. See [protocol](technical_handoff/v2/FOLLOWUP_PROTOCOL.md), [cross-dataset results](technical_handoff/v2/CROSS_DATASET_MODEL_RESULTS.csv) and [limitations](technical_handoff/v2/RESEARCH_LIMITATIONS.md).

![Authenticated CustomerIQ application](technical_handoff/v2/screenshots/overview-desktop.png)

## Application and engineering

FastAPI, DuckDB and a responsive browser console provide segmentation, profiles, calibrated response probabilities, targeting simulation/export, calibration/lift, subgroup and drift evidence, batch CSV scoring, experiment history and follow-up benchmark comparisons. The deployed predictor remains the original frozen v1 model.

Production mode adds hashed bearer credentials, reader/analyst/administrator roles, HTTPS/host enforcement, a trusted manifest pin, role-scoped rate limiting, redacted hash-chain audit logs and security telemetry. Dashboard credentials remain only in page memory. Files stay in memory; uploads are limited to 2 MB/2,000 rows with schema/header/width/type checks. There are no embedded demo credentials or automatic license acceptance.

![Exploratory cohort-policy evidence](technical_handoff/v2/figures/cohort_policy_ap.png)

## Run

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install -r requirements-cpu.lock
.venv/Scripts/python -m pip install . --no-deps
.venv/Scripts/python -m customeriq.cli audit
.venv/Scripts/python -m customeriq.cli serve
```

Open http://127.0.0.1:8000. Default local development mode is not a network-facing production deployment. Set explicit secure configuration before deployment: [production guide](technical_handoff/v2/PRODUCTION_SECURITY.md). On Linux use `.venv/bin/python`; set `CUSTOMERIQ_ROOT` when running an installed wheel outside the checkout. Follow-up replication instructions: [reproducibility](technical_handoff/v2/REPRODUCIBILITY.md).

## Verification and evidence

The [v2 validation report](technical_handoff/v2/FINAL_VALIDATION_REPORT.md) records actual unit/integration, security/RBAC, concurrency/upload, solver, graph-parity, browser, clean-install, package, CPU and Docker statuses. [Experiment inventory](technical_handoff/v2/EXPERIMENT_INVENTORY.csv), [frozen-evidence preservation](technical_handoff/v2/V1_PRESERVATION.json), [native predictions/weights](runs/v2), [model cards](technical_handoff/v2/MODEL_CARDS.md) and [checksums](technical_handoff/v2/ARTIFACT_MANIFEST.json) support review. The complete original [v1 handoff](technical_handoff) remains intact, including its 32 requested documents, predictions, 30 figures and eight screenshots.

TabPFN license access is now verified; see the conditional comparison below and [current status](technical_handoff/v2/TABPFN_STATUS.json). Original Google TabNet was blocked by removed TensorFlow APIs; the earlier DreamQuark reproduction remains distinctly labeled. COIL has conflicting UCI/original license statements; raw acquired files are not committed or exposed in the app. No commercial-use permission is implied. Docker/real TLS, distributed controls and independent security/privacy review are not claimed passed unless explicitly recorded.

No causal uplift, actual profit, CLV, algorithmic novelty or universal model superiority is claimed. All follow-up work is [AI-assisted](technical_handoff/v2/CONTRIBUTION_RECORD.md) and requires human review. No papers, posters, presentations or interview materials are generated. Code retains the original [MIT license](LICENSE); dataset/model terms are separate. [Original capstone README](archive/README_CAPSTONE.md) · [CustomerIQ v1 README](archive/README_CUSTOMERIQ_V1.md).

## Official TabPFN conditional comparison

Human license acceptance was verified. Official TabPFN 10.3.0 executed the TabPFN-3.5 checkpoint on CPU with two estimators, matched development folds and a 180-second per-fit/inference budget. The checkpoint SHA256 exactly matches its published official LFS digest; [provenance](technical_handoff/v2/TABPFN_CHECKPOINT_PROVENANCE.json). These late-access, predeclared comparisons are exploratory; existing dataset selections and the deployed v1 model remain unchanged.

| Task | Test rows | Raw AP | ROC-AUC | Brier |
|---|---:|---:|---:|---:|
| marketing | 446 | 0.4305 | 0.8331 | 0.1040 |

[Full results](technical_handoff/v2/TABPFN_MODEL_RESULTS.csv) · [Paired uncertainty](technical_handoff/v2/FOUNDATION_PAIRED_CONTRASTS.json). Fitted contexts are reconstructed from audited data/partitions and the official checkpoint, not pickled objects; weights are not redistributed. CPU resource failures remain in the inventory and are not assigned fabricated scores.

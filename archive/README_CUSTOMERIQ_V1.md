# CustomerIQ

**CPU customer intelligence research and decision support, with auditable experiments and a working FastAPI platform.**

CustomerIQ investigates whether customer segmentation improves campaign-response prediction beyond direct supervised learning, and how modern tabular models, calibration, uncertainty and distribution shift affect targeting reliability. It extends the original MSBA capstone while preserving the notebook, scripts, technical report and history. The advanced implementation lives on `customeriq-advanced`; the existing `research-validation` branch remains intact.

## Actual research findings

- **2,020 audited customers** from 2,240 source records after 182 duplicate removals and 38 conflicting-response rows quarantined; grouped development n=1,616, locked holdout n=404. Quarantine can bias the cohort; see limitations.
- **306 development fits**, three seeds and three shared grouped folds. Official FT-Transformer, TabM, RealMLP and EBM ran on CPU alongside established baselines. Twelve representations and eleven segmentation settings include full-pipeline resampling stability.
- **Segmentation did not establish an incremental predictive benefit:** hard-segment hybrid AP minus direct behavioral logistic AP = 0.0022; grouped paired-bootstrap 95% interval [-0.0073, 0.0110]. Interpret this interval, not a natural-category claim.
- **Development-selected model: mixed_logistic + beta calibration.** Holdout AP 0.4018, ROC-AUC 0.8402, Brier 0.1017. Selection was frozen in commit e81fa79 before holdout evaluation. Neural and boosting development AP were close; no architecture-wide superiority is established.
- At a **20% contact budget**, the selected ranking captures 54.2% of observed responses, with 2.74× lift over prevalence. These are retrospective rankings, not causal uplift or actual profit.
- **Unavailable methods are visible:** TabPFN requires human license acceptance; original Google TabNet requires removed TensorFlow 1 APIs. The separately reported DreamQuark reproduction is not the original Google implementation.

| Fixed system | Holdout AP | ROC-AUC | Brier ↓ |
|---|---:|---:|---:|
| TabM | 0.4037 | 0.8101 | 0.1061 |
| catboost | 0.3819 | 0.8044 | 0.1068 |
| logistic | 0.3687 | 0.8051 | 0.1092 |
| hybrid_hard | 0.3709 | 0.8071 | 0.1091 |
| rfm | 0.2973 | 0.7144 | 0.1159 |
| prevalence | 0.1460 | 0.5000 | 0.1247 |
| primary_calibrated | 0.4018 | 0.8402 | 0.1017 |

AP is non-interpolated average precision. Trapezoidal PR-AUC, F1, MCC, confusion matrices, calibration errors, all budget metrics and uncertainty intervals are provided in [technical evidence](technical_handoff/RESPONSE_MODEL_RESULTS.csv). Test scores are shown for fixed comparisons and were never used for model selection.

![CustomerIQ research console](technical_handoff/screenshots/overview-desktop.png)

## Platform

FastAPI + responsive browser dashboard + DuckDB. Modules cover customer overview, segmentation, profile assignment, uncertainty, campaign simulation, model comparisons, calibration/lift, explanations, subgroup analysis, drift/data-quality checks, CSV batch scoring, targeting exports and experiment history. Predictions use actual trained models and frozen preprocessing.

```mermaid
flowchart LR
  Data[Audited TSV + SHA256] --> Split[Grouped locked partitions]
  Split --> Train[Fold-fitted features + CPU benchmarks]
  Train --> Freeze[Model selection freeze]
  Freeze --> Eval[Holdout predictions + statistical evidence]
  Train --> Artifacts[Safe versioned model artifacts]
  Artifacts --> API[FastAPI]
  DB[(DuckDB)] --> API
  API --> UI[CustomerIQ dashboard]
  API --> Decisions[Hypothetical constrained targeting]
```

![Observed targeting evidence](technical_handoff/figures/campaign_gains_lift.png)

## Run and verify

Validated on Python 3.14, CPU only. From the repository root:

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-cpu.lock
.venv/Scripts/python -m pip install . --no-deps
.venv/Scripts/python -m customeriq.cli audit
.venv/Scripts/python -m pytest -q
.venv/Scripts/python -m customeriq.cli verify
.venv/Scripts/python -m customeriq.cli serve
```

Open **http://127.0.0.1:8000**; API reference **/docs**; scoring template **/api/template.csv**. On Linux use `.venv/bin/python`. Set `CUSTOMERIQ_ROOT` to this checkout when serving an installed wheel elsewhere. See [full reproducibility](technical_handoff/REPRODUCIBILITY.md) for training order, immutable release safeguards and library versions. Docker configuration is included; check the validation report for engine availability.

No pickle or joblib model loading. Coefficients/native JSON or UBJ, tree arrays and safetensors are checksummed. Uploaded files stay in memory; 2 MB and 2,000-customer limits apply. Identifiers/outcomes are rejected from scoring inputs. The local platform is production-oriented research software; authentication/TLS, operational controls and validated feature availability are required before business deployment. RealMLP learned tensors are retained but its fitted object graph currently has no data-only reconstruction adapter; it is research-only.

## Evidence and limitations

- [Locked protocol](technical_handoff/MODEL_SELECTION_PROTOCOL.md), [selection freeze](runs/v1/selection_freeze.json), [dataset audit](technical_handoff/DATASET_PROVENANCE.md), [historical script audit](technical_handoff/HISTORICAL_AUDIT.md).
- [Model comparisons](technical_handoff/MODEL_COMPARISON.csv), [segmentation](technical_handoff/SEGMENTATION_RESULTS.csv), [representation sensitivity](technical_handoff/REPRESENTATION_COMPARISON.csv), [robustness](technical_handoff/ROBUSTNESS_RESULTS.csv), [statistical analysis](technical_handoff/STATISTICAL_ANALYSIS.json), [hypothesis status](technical_handoff/HYPOTHESIS_STATUS.json).
- [Final validation](technical_handoff/FINAL_VALIDATION_REPORT.md), [release checklist](technical_handoff/RELEASE_CHECKLIST.md), [model cards](technical_handoff/MODEL_CARDS.md), [architecture](technical_handoff/SYSTEM_ARCHITECTURE.md), [artifact checksums](technical_handoff/ARTIFACT_MANIFEST.json).
- [Original capstone README](archive/README_CAPSTONE.md), unchanged [notebook](Extended_Customer_Segmentation_Analysis.ipynb), historical [technical report](technical_report.md).

One familiar public dataset is not external validation. Campaign/feature observation windows and primary dataset licensing are unverified; enrollment dates do not time outcomes. Results are retrospective associations. Calibration, subgroup differences, simulated shifts and selective prediction have explicit limits; conformal guarantees do not apply under arbitrary shift. No causal inference, algorithmic novelty, CLV, incremental revenue or actual profit is claimed. Read [research limitations](technical_handoff/RESEARCH_LIMITATIONS.md).

Implementation, execution and documentation are AI-assisted; see [contribution record](technical_handoff/CONTRIBUTION_RECORD.md). No academic papers, slides or posters are included. Repository code retains the original [MIT license](LICENSE); dataset and third-party model/library terms are separate.

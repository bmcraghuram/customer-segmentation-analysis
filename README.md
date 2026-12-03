# CustomerIQ

**Reproducible CPU customer intelligence, temporal forecasting and randomized marketing evaluation.**

CustomerIQ extends the original capstone with independently audited research studies and a FastAPI/DuckDB application. Original capstone, research-validation branch, deployed V1 response model and all 1,714 frozen V1/V2 evidence files remain preserved. [PR #2](https://github.com/bmcraghuram/customer-segmentation-analysis/pull/2) is for review; main is not merged.

## Phase 3 actual findings

- **Randomized email effect:** Hillstrom mens-email versus no-email estimated visit ATE **0.0774** (95% grouped interval **[0.0633, 0.0924]**) on 8,456 held-out customers. This identifies an average randomized contrast under the experiment assumptions, not individual effects.
- **Personalization remains inconclusive:** at 20% budget, frozen uplift versus response ranking difference **0.0034** visits per eligible customer, interval **[-0.0042, 0.0116]**. The prespecified .005 improvement is not established. Both email arms remain distinct.
- **Negative value-model result:** the frozen hybrid_soft model has 90-day spending MAE **GBP 622.12**, versus historical baseline **GBP 586.49**, on 2,768 September customers. It worsened MAE by **6.1%**. No retrospective model replacement.
- **Executed temporal intelligence:** historical RFM/mixtures/density/PCA, direct and matched hybrids, Cox censor-aware repeat risk, popularity/cosine/SVD recommendations, policy cost scenarios and bounded exact optimization. Official EconML causal forest and S/T/X/R/DR ran on CPU. Invalid BG/NBD and Gamma-Gamma assumptions/numerics are documented, not turned into favorable scores.

![Actual dataset-specific retail application](technical_handoff/v3/screenshots/retail-desktop.png)

![Randomized policy uncertainty](technical_handoff/v3/figures/policy_uncertainty.png)

## Scientific boundaries

Retail II predicts strictly future **90-day positive gross GBP purchases**, not net profit or unqualified lifetime value. Hillstrom measures two-week randomized email visits/conversions/spending. **No unrelated customers or histories are joined.** Its public challenge invites analysis but provides no verified redistribution license; raw records and customer-level causal artifacts remain local, with published fingerprints. Retail is CC BY4.0. Financial scenarios use explicit assumptions and do not establish realized business profit.

The [protocol](technical_handoff/v3/RESEARCH_PROTOCOL.md) was committed before final outcomes, followed by [frozen selections](runs/v3). Primary practical-effect tests use paired/profile-clustered intervals and Holm adjustment; negative/inconclusive findings remain. [Value](technical_handoff/v3/CUSTOMER_VALUE_RESULTS.csv), [retention/survival](technical_handoff/v3/RETENTION_SURVIVAL_RESULTS.csv), [recommendations](technical_handoff/v3/RECOMMENDATION_FINAL_RESULTS.csv), [causal policy](technical_handoff/v3/CAUSAL_UPLIFT_RESULTS.csv), [limitations](technical_handoff/v3/RESEARCH_LIMITATIONS.md).

## Run on CPU

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install -r requirements-phase3.lock
.venv/Scripts/python -m pip install . --no-deps
.venv/Scripts/python -m customeriq.cli serve
```

Open http://127.0.0.1:8000. Linux uses `.venv/bin/python`. V1 scoring stays unchanged; V3 views are clearly dataset-specific historical demonstrations. Local development mode is loopback only. Production retains [V2 secure configuration](technical_handoff/v2/PRODUCTION_SECURITY.md) and additionally requires `CUSTOMERIQ_V3_MANIFEST_SHA256` for V3 evidence endpoints. Authentication/RBAC, strict inputs, request limits, audit and rate controls remain. Raw Hillstrom customers are never served. See [architecture](technical_handoff/v3/SYSTEM_ARCHITECTURE.md), [reproducibility](technical_handoff/v3/REPRODUCIBILITY.md), [model cards](technical_handoff/v3/MODEL_CARDS.md) and [actual validation](technical_handoff/v3/FINAL_VALIDATION_REPORT.md).

## Prior evidence and provenance

V1 frozen calibrated logistic: AP .4018, ROC-AUC .8402, Brier .1017. V2 includes cohort-policy sensitivity, separate Bank/COIL benchmarks, safe RealMLP reconstruction and official licensed TabPFN marketing evaluation; CPU-blocked tasks and COIL rights conflicts remain explicit. [V1 handoff](technical_handoff), [V2 handoff](technical_handoff/v2), [V2 README](archive/README_CUSTOMERIQ_V2.md), [original capstone](archive/README_CAPSTONE.md).

No paid/GPU compute, unsupported novelty or manufactured significance. [AI-assisted contributions](technical_handoff/v3/CONTRIBUTION_DISCLOSURE.md); independent review required. No manuscripts, posters, presentations or interview materials generated. Code [MIT](LICENSE); data/model rights separate.

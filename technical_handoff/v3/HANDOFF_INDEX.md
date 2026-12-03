# V3 handoff index

Protocol: RESEARCH_PROTOCOL.md; selections: runs/v3/*selection_freeze.json (committed c3dd522).
Provenance/licensing: DATASET_PROVENANCE_AND_LICENSING.md, DATASET_PROVENANCE.json, SOFTWARE_COMPATIBILITY.json.
Time/data: TEMPORAL_SPLIT_INVENTORY.json, RETAIL_DATA_QUALITY.json, TEMPORAL_DRIFT.csv.
Segmentation: SEGMENTATION_RESULTS.csv, SEGMENT_STABILITY.csv, SEGMENT_PROFILES.csv, SEGMENTATION_DOWNSTREAM_COMPARISON.csv, RETENTION_SEGMENTATION_COMPARISON.csv.
Value: CUSTOMER_VALUE_RESULTS.csv, VALUE_CALIBRATION.csv, VALUE_UNCERTAINTY.csv, TEMPORAL_COHORT_GENERALIZATION.csv.
Retention/survival: RETENTION_SURVIVAL_RESULTS.csv, RETENTION_CALIBRATION.csv, CENSORED_COHORT_SURVIVAL.json, runs/v3/retail_models/final/cox_ph_diagnostics.csv.
Recommendations: RECOMMENDATION_FINAL_RESULTS.csv, RECOMMENDATION_PAIRED_UNCERTAINTY.csv; per-customer metrics, recommendations and factors in runs/v3.
Causal: CAUSAL_UPLIFT_RESULTS.csv, CAUSAL_CURVE_UNCERTAINTY.csv, UPLIFT_CURVES.csv, RANDOMIZATION_AND_POWER_AUDIT.json, separate arm ATE/secondary outcomes.
Policy: CAUSAL_COST_CONSTRAINED_POLICY.csv, CAUSAL_EXACT_VS_GREEDY.csv, CAUSAL_EXACT_POLICY_UNCERTAINTY.csv, POLICY_VALUE_SCENARIOS.csv.
Statistics: STATISTICAL_UNCERTAINTY.json, HYPOTHESIS_STATUS.json; supplementary intervals descriptive, no selection changes.
Models/limitations/disclosure: MODEL_CARDS.md, RESEARCH_LIMITATIONS.md, CONTRIBUTION_DISCLOSURE.md.
Verification: FINAL_VALIDATION_REPORT.md, APPLICATION_TEST_RESULTS.json, BROWSER_TEST_RESULTS.json, PACKAGE_TEST_RESULTS.json, ENVIRONMENT.json, ARTIFACT_MANIFEST.json.

Six actual figure sets each PNG/SVG/PDF, four genuine browser screenshots. Raw/Hillstrom customer-level evidence remains local; published private fingerprints do not pretend to contain redistributed data. Supplementary analysis command: python runs/v3/analysis/uncertainty.py. Existing V1/V2 handoffs remain intact.

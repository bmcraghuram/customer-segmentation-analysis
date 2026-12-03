# V3 final validation

Actual checks: {'passed': 11, 'failed': 0, 'blocked': 3, 'not_run': 0}. Prior V1/V2 files checked: 1714, no differences. Source and fresh installed-wheel counts are in APPLICATION_TEST_RESULTS.json; browser results use actual Chrome and trained artifacts. Package, metrics, AIPW policy identities, data-only reconstruction, censoring, temporal leakage, authentication/RBAC, corrupted pins, malicious keys, concurrent/upload legacy tests and CPU measurements were executed where documented.

| Check | Status |
|---|---|
| V1_V2_evidence_preserved | passed |
| V3_manifest_integrity | passed |
| retail_saved_metric_recomputation | passed |
| recommendation_saved_metric_recomputation | passed |
| randomized_saved_score_policy_recomputation | passed |
| data_only_model_reconstruction_parity | passed |
| source_tests | passed |
| fresh_installed_wheel_tests | passed |
| real_browser_desktop_mobile | passed |
| fresh_environment_package_build | passed |
| probabilistic_value_models | blocked |
| docker_runtime | blocked |
| joint_causal_finite_horizon_value_validation | blocked |
| actual_cpu_inference | passed |

Hillstrom private predictions and learned parameters are retained locally and fingerprinted but not republished without formal rights. CI without those local files reports recomputation blocked, not a fresh private-model check. Complete public retail results remain numerically reproducible from saved predictions/artifacts. Synthetic unit fixtures prove software contracts, not real-data model performance.

Unsuccessful BG/NBD numerical predictions and initial invalid Gamma-Gamma parameters are preserved. Negative final spending results and inconclusive personalized uplift superiority remain. Original selections committed in c3dd522 precede final outcomes. Development treatment-column collision and dependency sequencing incident are retained; corrections occurred before valid final reporting. No test-driven model reselection.

Infrastructure/production: Docker runtime unavailable locally; no actual container launch claim. No real TLS ingress/proxy, distributed limiter, external immutable audit/rotation, customer deployment or independent penetration/privacy review. V3 production endpoints require a separate externally supplied manifest pin. No jointly validated cross-dataset causal value integration exists. Formal Hillstrom commercial/redistribution rights remain unresolved. No GPU/paid resources, unsupported individual causal effects or actual profit claims.

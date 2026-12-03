# Follow-up validation report

Actual validation summary: {'passed': 11, 'failed': 0, 'blocked': 2, 'not_run': 0}. Original evidence preservation: 927 files checked, zero changes required. No v1 results were overwritten. All original-holdout new experiments are exploratory.

| Check | Status | Evidence / limitation |
|---|---|---|
| frozen_v1_evidence | passed | See JSON and archived logs for exact evidence |
| v2_manifest_integrity | passed | See JSON and archived logs for exact evidence |
| preserved_realmlp_data_only_reconstruction | passed | See JSON and archived logs for exact evidence |
| all_followup_saved_metric_recomputation | passed | See JSON and archived logs for exact evidence |
| external_model_safe_reconstruction | passed | See JSON and archived logs for exact evidence |
| source_tests | passed | See JSON and archived logs for exact evidence |
| clean_installed_wheel_tests | passed | See JSON and archived logs for exact evidence |
| secure_browser_desktop_mobile | passed | See JSON and archived logs for exact evidence |
| package_and_clean_environment | passed | See JSON and archived logs for exact evidence |
| official_tabpfn | blocked | See JSON and archived logs for exact evidence |
| official_tabpfn_saved_metric_recomputation | passed | See JSON and archived logs for exact evidence |
| docker_runtime | blocked | Docker executable/engine unavailable |
| cpu_graph_latency_and_rss | passed | See JSON and archived logs for exact evidence |

Unit tests include exact optimization versus exhaustive enumeration, role/HTTPS/host controls, failed authentication/rate limits, redacted audit tampering, malformed CSVs, concurrent authorized calls, frozen-data preservation, graph operator/path/checksum rejection and all original API/inference contracts. Test fixtures are software evidence only; actual model-performance evidence is saved per-customer predictions.

RealMLP graph parity uses preserved trained tensors and official predictions; every exported tensor is exactly equal to its frozen counterpart. Cross-dataset artifacts are reconstructed and compared when acquired raw data are present; constructor-only checks in data-absent environments are explicitly not claimed as fresh numerical parity. All archived scalar metric rows are recomputed from saved probabilities.

Executed browser QA uses installed Chrome, secure mode, ephemeral credentials and actual trained artifacts; it covers reader navigation, sign-in/sign-out, scoring/upload/download, all modules and mobile layout. HTTPS transport is disabled only for loopback browser QA; API scheme enforcement is tested separately. No certificate/proxy deployment is claimed.

Infrastructure and incidents: no local Docker engine is installed. TabPFN status is partially_blocked; human license verified: True; completed datasets: ['marketing']. Official checkpoint provenance and per-job CPU outcomes are in the foundation inventory; no numerical score is fabricated for blocked tasks. During QA, a downloaded file's temporary extension caused a test-harness upload rejection and was corrected with an explicit CSV filename; an author CSS display rule initially overrode hidden reader navigation and was fixed, while server RBAC already denied access. Both failed logs are retained. No test-score-driven model changes were made. COIL's wider FT-Transformer inputs may hit the bounded soft epoch-wall budget; elapsed times are recorded, never hidden.

Remaining production requirements: real TLS/certificate/proxy integration, distributed limits, external audit anchoring/rotation, secret management, privacy/rights review, multi-tenancy, container runtime/hardening and independent penetration testing. Authentication tests do not establish enterprise compliance or safe commercial use of research datasets.

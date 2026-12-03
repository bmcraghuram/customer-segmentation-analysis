# Final validation report

Actual checks only. Summary: {'passed': 9, 'failed': 0, 'blocked': 5, 'not_run': 1, 'skipped': 0}. Real-data model performance is in RESPONSE_MODEL_RESULTS.csv and saved predictions, not software fixtures. The one-time final selection freeze precedes holdout evaluation. Verification does not select or retune models.

| Check | Status | Evidence / reason |
|---|---|---|
| artifact_manifest_integrity | passed | See JSON for numerical details |
| all_saved_metric_recomputation | passed | See JSON for numerical details |
| safe_model_reconstruction | passed | See JSON for numerical details |
| RealMLP_data_only_reconstruction | blocked | ValueError: Official fitted object has no implemented data-only reconstruction adapter; learned tensors saved safely; saved predictions remain auditable |
| cpu_latency_and_memory | passed | runs/v1/cpu_benchmark.json |
| repeated_real_data_training | passed | See JSON for numerical details |
| unit_integration_api_concurrency_upload_tests | passed | See JSON for numerical details |
| real_browser_desktop_mobile | passed | {'status': 'passed', 'browser': 'installed Google Chrome via Playwright', 'headless': True, 'checks': [{'view': 'overview', 'viewport': [1440, 1000], 'status': 'passed'}, {'view': 'segments', 'status': 'passed'}, {'view': 'customers', 'status': 'passed'}, {'view': 'campaign', 'status': 'passed'}, {'view': 'models', 'status': 'passed'}, {'view': 'calibration', 'status': 'passed'}, {'view': 'explain', 'status': 'passed'}, {'view': 'subgroups', 'status': 'passed'}, {'view': 'drift', 'status': 'pass |
| package_build | passed | {'status': 'passed', 'returncode': 0, 'wheel': 'customeriq-0.1.0-py3-none-any.whl', 'sha256': '7a515852ba1789b8343728aa4720413e1c7f66f8da8296bf2a5e110f6fc04dcf', 'dashboard_assets': ['customeriq/web/app.js', 'customeriq/web/index.html', 'customeriq/web/reference.html', 'customeriq/web/style.css'], 'sdist_exists': True} |
| clean_environment_installation | passed | {'status': 'passed', 'isolated_import_check': True, 'research_pythonpath_cleared': True, 'working_directory': 'C:\\Users\\RR\\customer-segmentation-analysis\\runs\\v1\\clean_work', 'checks': [{'command': ['C:\\Users\\RR\\customer-segmentation-analysis\\.cleanenv\\Scripts\\python.exe', '-m', 'pip', 'install', '--no-deps', '--force-reinstall', 'C:\\Users\\RR\\customer-segmentation-analysis\\dist\\customeriq-0.1.0-py3-none-any.whl'], 'returncode': 0, 'status': 'passed'}, {'command': ['C:\\Users\\RR |
| docker_runtime | blocked | Docker executable/engine not available |
| tabpfn_official_checkpoint | blocked | TabPFNLicenseError: TabPFN requires a one-time license acceptance to download model weights for local inference. Your datasets stay local and are never sent to Prior Labs, and TabPFN works offline once the weights are downloaded.  Browser login is disabled (TABPFN_NO_BROWSER is set).  Set the TABPFN_TOKEN environment variable with a valid API key obtained from https://ux.priorlabs.ai |
| original_google_tabnet | blocked | {'status': 'blocked', 'tensorflow_version': '2.22.0-rc0', 'missing_required_apis': ['variable_scope', 'layers', 'contrib'], 'official_source': 'https://github.com/google-research/google-research/blob/master/tabnet/tabnet_model.py', 'reproduction_is_separate': True} |
| external_or_temporal_validation | blocked | No audited compatible independent customer outcome dataset or valid campaign timestamps |
| independent_human_review | not_run | Pull request prepared for review; no claim of completed independent review |

Full details, per-model reconstruction status, timings and repeated-fit differences: APPLICATION_TEST_RESULTS.json and runs/v1/cpu_benchmark.json. Browser screenshots are actual local Chrome renders of this API serving trained artifacts; browser evidence lists every tested module and mobile width. Local runtime packages are version-pinned; clean-environment evidence identifies exact checks performed. Dockerfile presence does not count as a Docker runtime pass.

Implementation incidents retained: JSON logging initially rejected XGBoost's NaN default; TabNet History required dictionary extraction; safetensors rejected shared TabNet storage until exported tensors were cloned. Those failures occurred during development logging or final fitting before holdout opening, without changing model hyperparameters. Later postprocessing repaired pandas 3 integer-column assignment in MCAR corruption generation and decimal rounding of archived float32 predictions (largest scalar correction 6.76e-9). Frozen models, thresholds and saved holdout predictions were unchanged. A clean-install smoke-test harness escaping issue was fixed; final isolated tests are reported above. Native PowerShell stderr handling was replaced by explicit subprocess return-code capture for package validation. See runs/v1/postprocessing_repairs.json and metric_recomputation_audit.json. No unsuccessful/blocked architecture is assigned invented performance.

These checks establish local research software behavior within the recorded environment, not an authenticated production deployment, external scientific replication or causal business validation.

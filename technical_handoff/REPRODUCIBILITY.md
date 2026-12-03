# Reproducibility

Use Python 3.14 for the validated environment. Create a clean environment, install the package and pinned runtime library versions from requirements-cpu.lock, then install the local wheel/package without changing those versions. CPU threading defaults to two. Python 3.11+ declared as packaging intent; only actual tested versions are validated.

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-cpu.lock
.venv/Scripts/python -m pip install . --no-deps
.venv/Scripts/python -m customeriq.cli audit
.venv/Scripts/python -m pytest -q
.venv/Scripts/python -m customeriq.cli verify
.venv/Scripts/python -m customeriq.cli serve
```

Open http://127.0.0.1:8000. API docs /docs, feature CSV /api/template.csv. CUSTOMERIQ_ROOT may select an absolute checkout/evidence root for an installed wheel. API binds loopback by default. On Linux activate the venv or use .venv/bin/python. Docker image runs CPU and bundles the recorded artifacts; its runtime test may be blocked where Docker is absent.

The release already contains frozen predictions and learned artifacts. Do not rerun final evaluation to select new models. Verification recomputes numerical metrics and checks reconstructible models without retraining or changing selection. Regenerate handoff figures with `python -m customeriq.cli report`.

To reproduce training from scratch, use a NEW checkout/output version after copying the archived protocol and source data. The current CLI deliberately refuses development updates after selection freeze and refuses completed final evaluation. Preserve existing runs/v1 as archival evidence. A new run requires changing the configured run version and reviewing any exploratory protocol changes; do not delete the original record. Then run audit, model_audit, develop, segment, freeze, evaluate, report, verify in order. Official neural/foundation extras must be installed. TabPFN still requires the human's accepted license and full matched benchmark before numerical eligibility. Never disclose a token or load user-supplied Python serialized objects.

Per-fit resume caches require matching protocol SHA256. Development predictions have row_key/group_key, y and p per seed/fold/configuration. Saved split hashes control partition identity. Final selection is in selection_freeze.json, immutable opening timestamp in holdout_opening.json. Logs, convergence histories and timing are included. Repeated-run development model probabilities and release reconstruction are tested separately from statistical performance evidence. Clean-environment build/install and browser results are documented by exact status in FINAL_VALIDATION_REPORT.md.

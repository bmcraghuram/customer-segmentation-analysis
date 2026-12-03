# Reproduce the follow-up without changing v1

Use the recorded requirements-cpu.lock and install package 0.2.0 from this checkout. Set CUSTOMERIQ_ROOT to the checkout if using an installed wheel elsewhere. Original data and all frozen evidence must be present. New acquisitions require free network access to UCI; raw files stay local and their checksums/citations are recorded.

```
python -m customeriq.followup.acquire
python -m customeriq.followup.realmlp
python -m customeriq.followup.benchmark sensitivity
python -m customeriq.followup.benchmark external
python -m customeriq.followup.decision
python scripts/configure_tabpfn.py --check-only
python -m customeriq.followup.tabpfn benchmark
python -m pytest -q --junitxml=runs/v2/pytest.xml
python -m customeriq.followup.browser
python -m customeriq.followup.report
python -m customeriq.followup.validate
```

The v2 protocol was committed before follow-up outcomes. Cached fits can resume; preserve protocol/configuration identity when reusing them. External selection freezes precede new test predictions; after opening new holdouts do not change selection based on them. Original-holdout additions are labeled exploratory. Acquisition archives/member SHA256 values, rows/group partitions, development OOF and holdout probabilities, native weights, graph metadata, warnings, timings and failures remain auditable.

Safe RealMLP scaffold construction fits only original development data then loads and verifies original learned tensors. Original v1 serialized files are not edited. For a fresh TabPFN setup, run `python scripts/configure_tabpfn.py` interactively to verify the human-accepted license using the official authentication cache; never paste credentials into chat or commit them. An accepted smoke check alone is not a matched benchmark and must not be included as a numerical result. The benchmark resumes recorded trials without retrying resource failures or changing the frozen model selection.

The dashboard still serves the original frozen model. Development mode binds loopback via `python -m customeriq.cli serve`. Production mode requires explicit secure configuration described in PRODUCTION_SECURITY.md. Secure Chrome QA uses ephemeral in-memory credentials and HTTP loopback with the override documented; API tests independently enforce HTTPS semantics. Docker runtime is attempted only if the engine is available. No paid/GPU resources are used.

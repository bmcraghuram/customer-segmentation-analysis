# Reproduce V3 on CPU

Use Python3.14, CPU torch2.15.0, requirements-phase3.lock and install customeriq0.3.0. V1/V2 data/model artifacts are required for original serving and preservation tests. Raw acquisition and Hillstrom private evidence are intentionally not redistributed; source checksums and private artifact fingerprints are recorded.

```
python -m customeriq.phase3.acquire
python -m customeriq.phase3.data
python -m customeriq.phase3.causal develop
python -m customeriq.phase3.retail develop
python -m customeriq.phase3.recommend develop
# Protocol and original selections are already committed. For a new scientific run,
# use a separate output version and commit its selections before final evaluation.
python -m customeriq.phase3.causal evaluate
python -m customeriq.phase3.retail evaluate
python -m customeriq.phase3.recommend evaluate
python -m customeriq.phase3.decision
python -m customeriq.phase3.report
python -m pytest -q
python -m customeriq.phase3.browser
python -m customeriq.phase3.validate
```

Never invoke V1/V2 writers on archived evidence. The CLI verify/report route to V3. Final selection artifacts are not changed by final metrics. For full reruns use a new version/output root rather than overwriting archived V3 evidence; current scripts reject pre-existing final outputs. Acquisition validates schema, bounds, SHA and preserves raw local files. Known development incidents remain in runs/v3/incidents; corrected invalid treatment-score collision occurred before final outcomes.

Local overlay used in this workspace: PYTHONPATH=.phase3_deps;.deps;.neural_deps (Windows); clean installation does not need overlays. Production configuration retains V2 instructions and adds CUSTOMERIQ_V3_MANIFEST_SHA256 as the SHA256 of technical_handoff/v3/ARTIFACT_MANIFEST.json. Never put credentials in Git/chat. No human license acceptance is needed for these official dependencies; Hillstrom use is limited by the source's missing formal redistribution license.

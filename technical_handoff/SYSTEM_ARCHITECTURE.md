# System architecture

```mermaid
flowchart LR
  TSV[Fingerprinted marketing TSV] --> Audit[Schema, range, duplicates, group keys]
  Audit --> DB[(DuckDB local analytical store)]
  Audit --> Splits[Locked grouped partitions]
  Splits --> Dev[Training-only transforms, representations, model fits]
  Dev --> OOF[Out-of-fold predictions and calibration assessment]
  OOF --> Freeze[Immutable selection freeze]
  Freeze --> Eval[Final holdout and predefined stress tests]
  Eval --> Evidence[Predictions, statistics, figures, model cards]
  Dev --> Registry[Checksummed data-only model registry]
  Registry --> API[FastAPI, validation, inference lock]
  DB --> API
  API --> Console[Responsive intelligence dashboard]
  API --> Target[Constrained hypothetical targeting]
```

Package modules: data (schema, audit, deterministic features, SQL), representation (fold-fitted scaling/PCA/AE), models/neural (official adapters), research (resumable development ledger), segmentation (factorial grid), calibration, evaluation (frozen final evaluation), artifacts (native JSON/text/UBJ, safetensors, coefficients, pure tree arrays), optimization, metrics, API and browser console.

Never deserialize pickle/joblib or uploaded models. Registry metadata and files must both be protected read-only; checksums detect accidental corruption but are not cryptographic authenticity signatures. Reconstruct only built-in adapters, version-gated numerical dependencies and safe tensors. A single inference lock prevents unsafe concurrent framework access. DuckDB opens per request in read-only mode. CSV data is held in memory, never saved under uploaded filenames. Requests limited to 2 MB and scoring batches to 2,000. Logs exclude payloads and source identifiers. Content security headers prevent third-party scripts. Local loopback is default; authentication, TLS, authorization, request throttling and tenant isolation must be added before network-facing production use.

Resource budgets are bounded CPU configurations, not equalized CPU seconds. Original architecture defaults may be stronger at larger budgets. Dockerfile is provided; runtime availability is separately documented. Dataset database rebuild is deterministic via the audit command, not distributed as an opaque binary.

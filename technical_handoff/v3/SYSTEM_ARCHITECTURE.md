# Dataset-specific architecture

Official-source ingestion -> source SHA256/dictionaries/quality -> isolated DuckDB/Parquet retail layer and local Hillstrom CSV -> time-indexed or profile-group partitions -> committed protocol/selection freezes -> development-only preprocessing/representations/nuisance cross-fitting -> independent final prediction files -> numerical/statistical validation -> signed-by-configuration SHA256 manifest -> FastAPI research views.

The unchanged V1 response predictor continues serving original API scoring. V3 retail endpoints expose retrospective opaque profiles, finite-horizon predictions and recommendations to analyst/admin only. Aggregate retail/causal modules are readable by authenticated readers. Production V3 data require CUSTOMERIQ_V3_MANIFEST_SHA256 supplied through trusted configuration in addition to the V1 manifest pin. No arbitrary artifacts, paths or Hillstrom customer records are accepted/served. Model files use data-only/native formats; no pickle loader. Raw source data and local licensed-restricted causal evidence are ignored by Git.

Budget optimization consumes benefit scores, values, costs and resource caps within a compatible dataset. It never joins Hillstrom to Retail II or presents transferred GBP forecasts as experimentally validated. Every UI view names its dataset, horizon and research-only scope.

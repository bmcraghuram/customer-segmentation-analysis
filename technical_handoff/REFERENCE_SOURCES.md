# Primary reference sources

Verified 2026-12-03. Local installed version metadata is authoritative for execution; current upstream documentation may change after this snapshot.

| Component | Primary source | Usage |
|---|---|---|
| Historical public-data mirror | https://github.com/andhikaw789/Customer-Personality-Analysis | Historical README attribution; source license and observation windows unverified |
| TabPFN | https://github.com/PriorLabs/TabPFN | Official package, CPU guidance, separately licensed weights |
| TabPFN human license check | https://github.com/PriorLabs/TabPFN/blob/main/SKILL.md | No bypass; unavailable accepted license recorded as blocker |
| TabPFN model card | https://huggingface.co/Prior-Labs/tabpfn_3_5 | Official safetensors names, synthetic pretraining statement |
| FT-Transformer | https://github.com/yandex-research/rtdl-revisiting-models | Author implementation; Apache-2.0 |
| TabM | https://github.com/yandex-research/tabm | Author implementation; Apache-2.0 |
| RealMLP | https://github.com/dholzmueller/pytabkit | Author implementation; Apache-2.0 |
| Original TabNet | https://github.com/google-research/google-research/tree/master/tabnet | Requires legacy tf.layers/tf.contrib; blocked |
| DreamQuark reproduction | https://github.com/dreamquark-ai/tabnet | Third-party PyTorch implementation, MIT; separate label |
| EBM | https://github.com/interpretml/interpret | Official InterpretML, MIT |
| XGBoost | https://xgboost.readthedocs.io/ | Official package/native safe format |
| LightGBM | https://lightgbm.readthedocs.io/ | Official package/text format |
| CatBoost | https://catboost.ai/docs/ | Official package/native JSON and TreeSHAP |
| sklearn | https://scikit-learn.org/stable/ | Metrics, grouped folds, clustering and conventional models |
| PyTorch | https://pytorch.org/docs/stable/ | CPU neural training and safe tensor adapters |
| DuckDB | https://duckdb.org/docs/ | SQL data layer |
| FastAPI | https://fastapi.tiangolo.com/ | Input validation and API framework |

No third-party architecture implementation is silently substituted for an official model. Installation/compatibility diagnostics and exact upstream URLs are also recorded in runs/v1/implementation_audit.csv.

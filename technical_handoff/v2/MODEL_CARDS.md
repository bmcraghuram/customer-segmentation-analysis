# Follow-up model and reconstruction cards

The deployed model remains the frozen v1 mixed-feature logistic with its original beta calibration. No new cohort or external benchmark model replaces it. Follow-up Bank and COIL winners are {'bank': 'catboost', 'coil': 'catboost'}; their native/data-only artifacts, feature transformations, calibration maps, partitions and pretest freezes are in runs/v2/external/<dataset>.

All conventional and neural configurations are inherited fixed settings, with common capped data and matched development partitions. Official author implementations: tabm 0.0.3, rtdl_revisiting_models 0.0.2, pytabkit 1.8.0. TabM is the efficient ensemble neural comparison; FT-Transformer tests attention costs; RealMLP tests an author-tuned numerical network. Adding more names without matched evidence was not treated as a research contribution. No pretrained weights are used by these three models. Public-bank/COIL tasks may overlap architecture/default development benchmarks, even though local fits and splits are new.

RealMLP reconstruction: original safetensors are read only. An official deterministic development-only fit reconstructs the architecture/preprocessor scaffold; preserved weights are then loaded, all tensors checked for exact equality, and supported operators exported as JSON with safe tensors. Loader allowlists numerical PLR, bias/scale/weight, SELU parametric activation, sequential/parallel/filter/rename and inference no-op label/dropout operators. Unknown functions/operators/paths, oversized graphs and checksum errors are rejected. This is not a generic serializer for arbitrary pytabkit configurations. No pickle/joblib or graph-supplied code is executed. Production manifest pinning is distinct from checksum-only corruption detection.

TabPFN package/checkpoint metadata and repository revision are in TABPFN_STATUS.json. Do not reinterpret a license-blocked entry as an evaluated zero score. Never accept a license for the user, use an unofficial checkpoint or bypass CPU limits. Model-card synthetic-pretraining statements are not an independent audit of all benchmark-design overlap.

All financial and targeting claims remain hypothetical associations. COIL ownership scores are not campaign-response probabilities. Model artifacts are research evidence and are not approved for sensitive individual eligibility or live commercial targeting.

## Official foundation extension

Predeclared conditional comparison executed after initial holdout inspection; exploratory, original selections unchanged. Official checkpoint/license/CPU execution are verified. The checkpoint matches the published SHA256; two estimators, 5000 observed CPU training-sample limit, no override and no paid inference. Separate metric/paired-bootstrap tables and model configurations are preserved. No original model is promoted or overwritten. Completed tasks: marketing.

"""Follow-up handoff from executed studies; v1 evidence is read-only."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import time
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from ..config import ROOT,RUN,HANDOFF
from ..io import read,dump,csv,sha
from ..metrics import metrics,paired_bootstrap
from .common import OUT,DOC,verify_preservation

def write(name,text): (DOC/name).write_text(text.strip()+'\n',encoding='utf-8')

def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'figure.dpi':140,'savefig.bbox':'tight','axes.spines.top':False,'axes.spines.right':False})
    figs=DOC/'figures';figs.mkdir(exist_ok=True)
    def save(fig,name):
        for ext in ['png','svg','pdf']:fig.savefig(figs/f'{name}.{ext}')
        plt.close(fig)
    sensitivity=pd.read_csv(DOC/'DATASET_SENSITIVITY_RESULTS.csv');external=pd.read_csv(DOC/'CROSS_DATASET_MODEL_RESULTS.csv');cohorts=pd.read_csv(DOC/'COHORT_INVENTORY.csv')
    uncertainty=pd.read_csv(DOC/'TARGETING_UNCERTAINTY.csv');optimization=pd.read_csv(DOC/'EXACT_VS_GREEDY_OPTIMIZATION.csv');replication=read(DOC/'REPLICATION_CONTRASTS.json')
    figures=[]
    sub=sensitivity[(sensitivity.panel=='shared_unfiltered')&(~sensitivity.calibrated)]
    pivot=sub.groupby(['policy','model']).average_precision.mean().unstack()
    fig,ax=plt.subplots(figsize=(10,5));pivot.T.plot.bar(ax=ax);ax.set(xlabel='Fixed model',ylabel='Mean AP across two seeds',title='Exploratory cohort policy sensitivity: same unfiltered test panel');ax.legend(fontsize=7);save(fig,'cohort_policy_ap')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,dataset in zip(axes,['bank','coil']):
        d=external[(external.dataset==dataset)&(~external.calibrated)].sort_values('average_precision')
        ax.barh(d.model,d.average_precision,color=['#087f81' if n=='logistic' else '#78a7ba' for n in d.model]);ax.set(xlabel='Holdout average precision',title=dataset+' (distinct outcome)')
    fig.tight_layout();save(fig,'cross_dataset_models')
    fig,ax=plt.subplots(figsize=(7,4))
    for strategy,g in uncertainty.groupby('strategy'):
        ax.plot(g.budget,g.recall_at_k,'o-',label=strategy);ax.fill_between(g.budget,g.capture_lower,g.capture_upper,alpha=.12)
    ax.set(xlabel='Contact budget fraction',ylabel='Observed response capture',title='Exploratory original-holdout targeting: grouped bootstrap intervals');ax.legend(fontsize=8);save(fig,'targeting_uncertainty')
    fig,ax=plt.subplots(figsize=(7,4));ax.scatter(optimization.exact_objective_cents/100,optimization.greedy_objective_cents/100,c=optimization.contact_cap,cmap='viridis');limit=float(optimization.exact_objective_cents.max()/100);ax.plot([0,limit],[0,limit],ls='--',color='grey');ax.set(xlabel='Exact assumed expected net value ($)',ylabel='Greedy assumed expected net value ($)',title='Fixed 80-customer instances: assumptions, not actual profit');save(fig,'exact_vs_greedy')
    grid=pd.read_csv(DOC/'DECISION_COST_VALUE_SENSITIVITY.csv');slice_=grid[(grid.budget==.2)&(grid.strategy=='cost_sensitive')].pivot(index='assumed_contact_cost',columns='assumed_response_value',values='response_capture')
    fig,ax=plt.subplots(figsize=(6,4));im=ax.imshow(slice_,vmin=0,vmax=1,cmap='YlGnBu');ax.set_xticks(range(len(slice_.columns)),slice_.columns);ax.set_yticks(range(len(slice_)),slice_.index);ax.set(xlabel='Assumed response value ($)',ylabel='Assumed contact cost ($)',title='Cost-sensitive response capture, maximum 20% contacts');fig.colorbar(im,ax=ax);save(fig,'cost_value_sensitivity')
    # Independent seeds are not independent customer populations.
    seedrows=[]
    for dataset in ['bank','coil']:
        for model in external[external.dataset==dataset].model.unique():
            for seed in [17,43]:
                p=pd.concat([pd.read_csv(OUT/'external'/dataset/f'{model}__{seed}__{fold}.csv') for fold in range(3)])
                seedrows.append({'dataset':dataset,'model':model,'seed':seed,**metrics(p.y,p.p)})
    csv(DOC/'DEVELOPMENT_SEED_VARIABILITY.csv',seedrows)
    fits=pd.concat([pd.read_csv(OUT/'sensitivity_fits.csv'),pd.read_csv(OUT/'external_fits.csv')],ignore_index=True)
    csv(DOC/'EXPERIMENT_INVENTORY.csv',fits)
    # Paired policy comparisons use one prediction per source row within seed.
    comparisons=[]
    for policy in cohorts.policy:
        if policy=='v1_quarantine':continue
        for model in sensitivity.model.unique():
            for seed in [17,43]:
                p=pd.read_csv(OUT/'sensitivity'/f'{policy}__{model}__{seed}'/'predictions.csv').sort_values('record_key')
                b=pd.read_csv(OUT/'sensitivity'/f'v1_quarantine__{model}__{seed}'/'predictions.csv').sort_values('record_key')
                comparisons.append({'policy':policy,'model':model,'seed':seed,'panel':'shared_unfiltered','scope':'exploratory, condition on fitted models, no seed pooling',**paired_bootstrap(p.y,p.p,b.p,groups=p.group_key)})
    csv(DOC/'SENSITIVITY_PAIRED_CONTRASTS.csv',comparisons)
    dump(DOC/'STATISTICAL_ANALYSIS.json',{'original_holdout_analysis':'exploratory','replication_contrasts':replication,'cohort_contrasts_file':'SENSITIVITY_PAIRED_CONTRASTS.csv','targeting_bootstrap_file':'TARGETING_UNCERTAINTY.csv','bootstrap_unit':'identical primary predictor profile group','draws':1000,'seed_policy':'report each seed separately; no repeated-customer pseudo-replication','multiple_comparisons':'All follow-up intervals descriptive/exploratory; no new confirmatory significance declarations','exact_solver_cases':len(optimization),'greedy_suboptimal_cases':int((optimization.relative_gap>1e-8).sum()),'maximum_greedy_relative_gap':float(optimization.relative_gap.max())})
    dump(DOC/'HYPOTHESIS_STATUS.json',{'segmentation_incremental_benefit':{'status':'inconclusive_across_these_bounded_benchmarks','reason':'Both separate benchmark hybrid-minus-logistic AP intervals contain zero; distinct targets, descriptive replication only'},'modern_neural_superiority':{'status':'not_established','reason':'Development selected CatBoost on both additional datasets; fixed small CPU networks do not establish a general architecture ordering'},'cohort_selection_sensitivity':{'status':'observed_descriptively','reason':'Policy prevalence, same-panel AP/Brier/targeting and segment ARI differ; no causal bias quantity identified'},'greedy_exact_equivalence':{'status':'not_supported_on_all_instances','suboptimal_cases':int((optimization.relative_gap>1e-8).sum()),'tested_instances':len(optimization)},'foundation_model_comparison':read(DOC/'TABPFN_STATUS.json')['status']})
    csv(DOC/'DATA_QUALITY_REPORT.csv',cohorts)
    registry=[]
    for dataset in ['bank','coil']:
        audit=read(OUT/f'{dataset}_audit.json')
        for col in audit['all_columns']:registry.append({'dataset':dataset,'feature':col,'role':'predictor','semantics':'precontact static/financial or prior-campaign field' if dataset=='bank' else 'postal-area demographic/product ordinal code; ownership benchmark only','categorical':'yes' if col in ['job','marital','education','default','housing','loan','poutcome','feature_01','feature_05'] else 'no'})
        for col in audit['excluded_fields']:registry.append({'dataset':dataset,'feature':col,'role':'excluded','semantics':'target or inappropriate current-campaign availability'})
    csv(DOC/'FEATURE_REGISTRY.csv',registry)
    dedup=cohorts[cohorts.policy=='exact_dedup_retain_conflicts'].iloc[0];quarantine=cohorts[cohorts.policy=='v1_quarantine'].iloc[0]
    removed_n=int(dedup.n-quarantine.n);removed_pos=int(round(dedup.n*dedup.response_prevalence-quarantine.n*quarantine.response_prevalence))
    dump(DOC/'COHORT_SELECTION_BIAS_REPORT.json',{'additional_conflict_quarantine_rows':removed_n,'positive_outcomes_in_additional_quarantine':removed_pos,'quarantined_response_rate':removed_pos/removed_n,'interpretation':'The consistency rule uses outcomes to condition inclusion. Equal predictors can legitimately have different outcomes. Same-panel paired policy contrasts estimate descriptive sensitivity, not a causal selection-bias effect. Exact duplicate removal also changes observation weights.'})
    # Explicitly verify all original parameter tensors, not only probabilities.
    from safetensors.torch import load_file
    import torch
    frozen=load_file(str(RUN/'models'/'RealMLP'/'weights.safetensors'));graph=load_file(str(OUT/'models'/'RealMLP_v1_reconstructed'/'weights.safetensors'))
    realmlp=read(DOC/'REALMLP_RECONSTRUCTION.json');realmlp['frozen_tensor_values_exactly_preserved']=all(torch.equal(v,frozen['model.'+k]) for k,v in graph.items());dump(DOC/'REALMLP_RECONSTRUCTION.json',realmlp)
    if not realmlp['frozen_tensor_values_exactly_preserved']:raise RuntimeError('RealMLP tensors changed')
    winners={d:read(OUT/'external'/d/'selection_freeze.json')['winner'] for d in ['bank','coil']}
    summary=[]
    for d in ['bank','coil']:
        s=external[(external.dataset==d)&(external.model==winners[d])&(external.calibrated)].iloc[0]
        summary.append({'dataset':d,'selected_model':winners[d],'test_n':int(s.n),'ap':float(s.average_precision),'roc_auc':float(s.roc_auc),'brier':float(s.brier)})
    write('PROJECT_SUMMARY.md',f'''# CustomerIQ follow-up release v2

The original v1 selected model and its holdout predictions remain unchanged. All original-holdout sensitivity and decision results below are exploratory. Full preservation is checked by SHA256, not inferred from unchanged filenames.

Executed {len(fits)} development fits across cohort-policy and separate cross-dataset comparisons. Four cohort policies use shared profile-group partitions, two seeds and three development folds. Six fixed systems per policy; each is assessed on its policy-specific test cohort, a common intersection and the same 446-row unfiltered test panel. Retaining conflicting labels does not assume those labels erroneous. Cohort inventories show v1 response prevalence {cohorts.loc[cohorts.policy=='v1_quarantine','response_prevalence'].iloc[0]:.4f} versus exact-dedup retained-conflict prevalence {cohorts.loc[cohorts.policy=='exact_dedup_retain_conflicts','response_prevalence'].iloc[0]:.4f}; these differences demonstrate outcome conditioning, not a causal bias effect.

Separate benchmark selections (new dataset selection freezes precede test predictions): {json.dumps(summary)}. Bank is deposit subscription, COIL is existing caravan ownership. They are not external validation of Customer Personality response probabilities. Each uses a common bounded 4,000-row development cohort; Bank excludes duration/current-campaign fields. COIL uses the published test set but purges matching training profiles and exact duplicates, so scores are not directly comparable with unmodified published COIL leaderboards.

Matched hybrid-minus-direct AP replication contrasts: {json.dumps(replication)}. All intervals are descriptive; no multiple uncorrected confirmatory claims or universal superiority claims. Neural defaults may have been developed on common public benchmarks; there is no claim of architecture-development dataset independence.

Safe RealMLP inference now reproduces the actual preserved weights through an allowlisted JSON graph plus safetensors; maximum official-prediction difference {max(c['max_abs_error'] for c in realmlp['cases']):.3g}, predefined tolerance 1e-5. Every exported tensor exactly equals its frozen counterpart. No original model artifact was edited. TabPFN remains conditional on human license acceptance; see TABPFN_STATUS.json for actual status.

Decision uncertainty uses 1,000 profile-group bootstrap draws. Greedy allocation is strictly suboptimal in {int((optimization.relative_gap>1e-8).sum())}/{len(optimization)} bounded exact instances, maximum relative objective gap {optimization.relative_gap.max():.2%}. Objectives are assumed associational expected values, not actual profit or uplift. Exact solver correctness is checked against exhaustive tiny instances.

Production-mode authentication, reader/analyst/admin authorization, credential-hash configuration, trusted artifact-manifest pinning, audit chains, role-scoped rate limiting, input controls, telemetry and in-memory dashboard sign-in are executed in tests. Secure browser QA uses actual trained v1 model artifacts. Distributed controls, real TLS/reverse proxy, live customer deployment and Docker runtime remain separately documented limits.
''')
    write('DATASET_PROVENANCE.md','''# Follow-up dataset provenance and permissions

See INDEPENDENT_DATASET_PROVENANCE.json for exact original UCI archive URLs, SHA256 hashes, extracted member hashes and citations. Acquisition only extracts allowlisted members with compressed/expanded size bounds; raw acquisitions remain local and ignored by Git.

Bank Marketing: official UCI dataset 222, https://archive.ics.uci.edu/dataset/222/bank+marketing, DOI 10.24432/C5K306. UCI currently declares CC BY 4.0; bank-names.txt requests citation to Moro, Laureano and Cortez (2011), Using Data Mining for Bank Direct Marketing. bank-full has 45,211 records. Use pre-contact static/financial and prior-campaign variables, excluding duration, contact, day, month and cumulative campaign count. No customer identifier or exact year is available; profile grouping cannot eliminate unknown repeated-client dependence. This is a grouped random split, not a time-forward deployment estimate.

COIL 2000: official UCI dataset 125, https://archive.ics.uci.edu/dataset/125/insurance+company+benchmark+coil+2000, DOI 10.24432/C5630S, van der Putten/van Someren (2000). Published train 5,822 rows, evaluation 4,000 rows, target file separate. Attribute 86 CARAVAN is the target and is excluded from predictors. It measures existing policy ownership, not observed campaign response or purchase intent. Product and postal-area demographic variables have different semantics from spending and campaign response.

LICENSE CONFLICT: the current UCI page says CC BY 4.0; the enclosed TicDataDescr.txt states noncommercial research/education only and prohibits commercial education/demonstration. No legal resolution is asserted. This study uses only noncommercial research; raw COIL archives/tables are not committed or served in the application. Commercial deployment and redistribution rights remain unresolved and require confirmation from the rights holder. Public aggregate research metrics do not imply permission for business deployment.

COIL demographic variables describe postal areas, including religion and socioeconomic distributions; they are not verified personal attributes. Type codes MOSTYPE/MOSHOOFD are nominal; other coded variables are used as ordinal inputs with limitations. Training profiles overlapping evaluation predictors are purged using no test outcomes. The combined purge/duplicate count and 4,000-row cap are in coil_audit.json. Shared geography may still induce dependence; no geographical independence guarantee.

Original marketing source bytes are unchanged. Cohort selection compares exact duplicates, conflicting-label retention, full grouped retention and original cleaning. Identical predictors with opposing outcomes are legitimate possibilities, not automatically data errors. Source-row keys are opaque hashes of source position; profile hashes group duplicate predictors. Neither is an anonymization guarantee.
''')
    write('MODEL_CARDS.md',f'''# Follow-up model and reconstruction cards

The deployed model remains the frozen v1 mixed-feature logistic with its original beta calibration. No new cohort or external benchmark model replaces it. Follow-up Bank and COIL winners are {winners}; their native/data-only artifacts, feature transformations, calibration maps, partitions and pretest freezes are in runs/v2/external/<dataset>.

All conventional and neural configurations are inherited fixed settings, with common capped data and matched development partitions. Official author implementations: tabm 0.0.3, rtdl_revisiting_models 0.0.2, pytabkit 1.8.0. TabM is the efficient ensemble neural comparison; FT-Transformer tests attention costs; RealMLP tests an author-tuned numerical network. Adding more names without matched evidence was not treated as a research contribution. No pretrained weights are used by these three models. Public-bank/COIL tasks may overlap architecture/default development benchmarks, even though local fits and splits are new.

RealMLP reconstruction: original safetensors are read only. An official deterministic development-only fit reconstructs the architecture/preprocessor scaffold; preserved weights are then loaded, all tensors checked for exact equality, and supported operators exported as JSON with safe tensors. Loader allowlists numerical PLR, bias/scale/weight, SELU parametric activation, sequential/parallel/filter/rename and inference no-op label/dropout operators. Unknown functions/operators/paths, oversized graphs and checksum errors are rejected. This is not a generic serializer for arbitrary pytabkit configurations. No pickle/joblib or graph-supplied code is executed. Production manifest pinning is distinct from checksum-only corruption detection.

TabPFN package/checkpoint metadata and repository revision are in TABPFN_STATUS.json. Do not reinterpret a license-blocked entry as an evaluated zero score. Never accept a license for the user, use an unofficial checkpoint or bypass CPU limits. Model-card synthetic-pretraining statements are not an independent audit of all benchmark-design overlap.

All financial and targeting claims remain hypothetical associations. COIL ownership scores are not campaign-response probabilities. Model artifacts are research evidence and are not approved for sensitive individual eligibility or live commercial targeting.
''')
    write('PRODUCTION_SECURITY.md','''# Production-mode operations and tested boundaries

Set CUSTOMERIQ_MODE=production. Configuration requires CUSTOMERIQ_PRINCIPALS as a JSON list of {id, role, token_sha256}; allowed roles are reader, analyst and admin. Issue at least 32-byte random bearer credentials locally (for example secrets.token_urlsafe(40)), distribute them outside Git/chat/logs, and configure only their SHA256 digests. There is no built-in demo credential or token issuance endpoint. Rotate/revoke credentials by changing deployment configuration and restarting. Protect environment/configuration access.

Set CUSTOMERIQ_MANIFEST_SHA256 to the SHA256 of the preserved technical_handoff/ARTIFACT_MANIFEST.json, taken from a trusted release channel. Startup verifies that pinned manifest and its registry, calibrator, segment and model artifact entries before model loading. The trust anchor must not be writable by the service or supplied by upload. Protect application code/image separately; hashes do not authenticate a compromised trust configuration. v1 source-code hashes remain historical evidence; startup pins native artifacts rather than treating changed v2 code as v1 code.

Set CUSTOMERIQ_AUDIT_LOG to a writable protected audit destination; configure CUSTOMERIQ_ALLOWED_HOSTS to actual deployment hosts. HTTPS is required by default (except the nonsensitive health endpoint). Use a tested TLS termination proxy and explicitly configured trusted proxy addresses; do not blindly trust X-Forwarded-* headers. Browser QA deliberately disables HTTPS only on loopback and does not validate certificates or proxy integration. Start the ASGI service with access logging disabled; application audit logs redact profile identifiers, tokens, query strings and payloads. The dashboard holds credentials in page memory only, clearing them on sign-out/reload. No localStorage/sessionStorage/cookie credential persistence.

Reader can access aggregate evidence, not customer profiles, local explanations or writes. Analyst can score, inspect admitted profiles, simulate/export targeting and inspect explanations. Administrator additionally reads security telemetry. Dataset research endpoints expose aggregate benchmark results only; no COIL rows or raw customer files are served. Existing pseudonyms are not anonymous identities. Data retention, lawful basis, rights-holder permissions and organizational policies require human review.

CUSTOMERIQ_RATE_LIMIT controls a bounded per-principal token bucket (default 120 per minute); failed authentication is separately limited by socket peer, ignoring spoofed forwarding headers. Counters and correlation request IDs support monitoring. The limiter is single process and is NOT a distributed or persistent cluster-wide guarantee. Use a shared external limiter and ingress limits before multi-worker deployment. Request limit 2 MB and scoring limit 2,000 rows; CSV headers/width/encoding/NULs/types are validated. No uploaded paths or executable model objects are used.

Audit events form a SHA256 chain and are validated on restart. This detects unrecomputed alteration, not an administrator who rewrites the whole chain or truncates all logs. Anchor events externally, enforce append-only storage, rotate logs and define retention before enterprise operation. Threat model does not include a fully compromised host/configuration administrator.

Dockerfile defaults to production mode and a nonroot user. Supply configuration/mounts for trusted manifest, hashed principals and audit output; use a read-only image/artifact filesystem and separate writable analytical/audit volumes where practical. The audit command rebuilds DuckDB without changing frozen evidence. No Docker engine is currently installed here; no Docker runtime pass is claimed. Real TLS proxy integration, certificate renewal, distributed limiting, persistent log rotation, multi-tenant isolation, secret-manager integration, container runtime/hardening and external penetration testing remain untested production requirements. No compliance certification or production SLA is asserted.
''')
    write('RESEARCH_LIMITATIONS.md','''# Follow-up limitations

Original marketing holdout data were inspected in v1: every new cohort, decision and original-customer graph-parity analysis is exploratory, not a fresh confirmatory test. v1 selection/predictions remain unchanged. Label-consistency quarantine can condition on outcomes; descriptive policy contrasts on common observations isolate some cohort effects but do not identify a causal selection-bias quantity. Removing exact duplicates changes sample weights and may remove genuine repeated people; raw grouping does not establish identity.

Average precision is sklearn's noninterpolated AP. Trapezoidal PR-AUC is separately reported and can be large for a constant predictor because of endpoint interpolation; do not substitute it for AP. Shared numerical/one-hot preprocessing does not evaluate every model's native categorical capabilities. Follow-up fit records retain configurations, wall durations and predictions; per-epoch loss curves were not retained for these new fits. Do not infer convergence solely from their final metrics.

Bank and COIL are different outcomes and feature systems. COIL ownership is not response. Bank duration/current-campaign variables are excluded. No full customer identifiers, validated temporal cutoff or geographic-independent splits exist. COIL training is purged of matching evaluation profiles, then all cross-dataset training is capped at 4,000; this limits population claims and comparability with published leaderboards. Prior-campaign fields and snapshot semantics remain imperfect deployment proxies.

Two development seeds and three folds per fixed configuration provide limited spread estimates; repeated seeds share customers. No seed pooling into artificially large statistical n. Conditional grouped bootstrap intervals do not include full retraining uncertainty. All cross-dataset replication intervals are descriptive, not multiple uncorrected confirmatory significance claims. Common public benchmarks may have influenced upstream architecture/default choices. Only a few fixed configurations were tested; no universal ranking or novelty claim.

Neural training is CPU bounded: maximum 60 epochs, internal early stopping, soft 120-second checks between epochs for custom author adapters. FT-Transformer may hit wall budgets on wide one-hot COIL features and can overshoot one epoch. Wall times were measured on a shared local CPU and are not isolated hardware speed benchmarks. All models use the same eligible cohorts but equal configuration counts do not imply equal compute effort. Safe graph support is limited to verified numerical RealMLP operators and does not support every categorical or ensemble option in pytabkit.

COIL license statements conflict; raw acquisitions are not committed or exposed in the app. This study is noncommercial research, not permission for commercial demonstrations, redistribution or live decisions. TabPFN cannot be numerically evaluated without the human's accepted license; no bypass or invented result is acceptable.

Decision values/costs are assumptions, not causal uplift, incremental revenue, CLV or profit. Exact optimization is bounded to fixed 80-customer integer-cent instances, not proof of scalability to every production cohort. Bootstrap lift/capture depends on the observed retrospective cohort. Entropy/disagreement penalties are heuristics, not automatically reliable epistemic posteriors.

Security tests establish local behavior with ephemeral test credentials, not a deployed enterprise security guarantee. Real TLS/ingress, distributed limiting, protected trust-anchor management, immutable external audit anchoring, log rotation, container runtime, secret management, multi-tenancy and independent penetration/privacy review remain explicitly untested. SHA256 chains/checksums alone are not cryptographic authenticity signatures or anonymization.
''')
    write('REPRODUCIBILITY.md','''# Reproduce the follow-up without changing v1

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
''')
    write('CONTRIBUTION_RECORD.md','''# Follow-up contribution record

The user defined research priorities and authorized independent execution, branch updates and PR #2 updates. OpenAI Codex AI assistant authored the follow-up protocol, performed official-source/license audits, implemented/reviewed code, executed CPU experiments, developed safe RealMLP inference, security controls, tests, figures and technical documentation. No human independent scientific/security/legal validation or algorithmic novelty is claimed. Human license acceptance is never delegated to the assistant. Original capstone and frozen v1 work remain preserved. No papers, posters, presentations or interview preparation were generated.
''')
    write('REFERENCE_SOURCES.md','''# Follow-up primary sources

Verified 2026-12-03. Installed versions: requirements-cpu.lock; v1 implementation_audit.csv retained.

- UCI Bank Marketing: https://archive.ics.uci.edu/dataset/222/bank+marketing — dataset, current CC BY statement, outcome; original archive bank-names.txt supplies older citation and semantics.
- UCI COIL 2000: https://archive.ics.uci.edu/dataset/125/insurance+company+benchmark+coil+2000 — current license declaration; enclosed TicDataDescr.txt supplies conflicting noncommercial restrictions and ownership/ZIP semantics.
- Original COIL files/description: https://ics.uci.edu/~kdd/databases/tic/tic.html — official benchmark documentation and public target-file availability.
- RealMLP author source: https://github.com/dholzmueller/pytabkit — 1.8.0 layer semantics inspected directly in installed source. No arbitrary serialized Python loading.
- TabM author source: https://github.com/yandex-research/tabm — efficient small neural architecture.
- FT-Transformer author source: https://github.com/yandex-research/rtdl-revisiting-models — attention tabular architecture.
- Official TabPFN: https://github.com/PriorLabs/TabPFN and https://huggingface.co/Prior-Labs/tabpfn_3_5 — checkpoint names, license and repository revision. Access not bypassed.
- Official CPU PyTorch wheels: https://download.pytorch.org/whl/cpu/torch/ — CPU dependency source.
- FastAPI/Starlette APIs: https://fastapi.tiangolo.com/ and https://www.starlette.io/ — ASGI framework; controls are implemented/tested here without claims of audited enterprise compliance.
''')
    # Replace only the current project README; preserve both original capstone
    # and prior CustomerIQ README alongside the immutable technical evidence.
    previous=ROOT/'archive'/'README_CUSTOMERIQ_V1.md'
    if not previous.exists():shutil.copyfile(ROOT/'README.md',previous)
    lines='\n'.join(f"| {s['dataset']} | {s['selected_model']} | {s['test_n']:,} | {s['ap']:.4f} | {s['brier']:.4f} |" for s in summary)
    (ROOT/'README.md').write_text(f'''# CustomerIQ

**CPU customer intelligence research, safe model serving and explicit decision optimization—with real experiments and preserved evidence.**

CustomerIQ studies whether segmentation improves response prediction beyond direct learning, whether modern tabular networks improve small-data prediction, and how cohort selection, calibration and uncertainty affect targeting. It extends the original MSBA capstone on a separate development branch. Main, research-validation, the original notebook/scripts and all frozen v1 models/predictions remain preserved. [PR #2](https://github.com/bmcraghuram/customer-segmentation-analysis/pull/2) is for review; nothing is merged.

## Actual findings

- **Frozen v1:** 306 development fits. The selected calibrated mixed-feature logistic achieved holdout AP **0.4018**, ROC-AUC **0.8402**, Brier **0.1017**. Hard-segment hybrid minus direct logistic AP was **+0.0022**, grouped bootstrap 95% interval **[−0.0073, +0.0110]**: incremental predictive benefit was inconclusive.
- **Cohort sensitivity:** exact duplicates, retained conflicting outcomes, full profile-group retention and historical cleaning were compared on matched partitions, two seeds and three folds. Removing conflicting outcomes changes the cohort's response prevalence; it is not evidence those records are errors. Every new original-holdout result is exploratory. [Results](technical_handoff/v2/DATASET_SENSITIVITY_RESULTS.csv).
- **Separate public benchmarks:** official UCI Bank subscription and COIL insurance ownership were evaluated with conventional, author TabM/FT-Transformer/RealMLP and segmentation-hybrid systems. Each uses the same 4,000-row capped development cohort across models. These distinct outcomes are **not direct external validation** of marketing-response probabilities.
- **RealMLP reconstruction completed:** allowlisted data-only graph plus safetensors reproduces preserved tensors exactly, with probability parity within **1e-5**. No pickle or user-supplied model loading. [Parity evidence](technical_handoff/v2/REALMLP_RECONSTRUCTION.json).
- **Exact decision optimization:** on 27 fixed 80-customer integer-cost instances, greedy was suboptimal in **{int((optimization.relative_gap>1e-8).sum())}**, with maximum assumed-objective gap **{optimization.relative_gap.max():.2%}**. Lift/capture have grouped bootstrap intervals. These are hypothetical response-value scenarios, not actual profit or causal uplift.

| Separate benchmark | Development-selected system | Test rows | Calibrated AP | Brier ↓ |
|---|---|---:|---:|---:|
{lines}

Bank excludes call duration/current-campaign fields; COIL's official split is modified by training-profile overlap purging and capping. Scores are not comparable to unrestricted published leaderboards. See [protocol](technical_handoff/v2/FOLLOWUP_PROTOCOL.md), [cross-dataset results](technical_handoff/v2/CROSS_DATASET_MODEL_RESULTS.csv) and [limitations](technical_handoff/v2/RESEARCH_LIMITATIONS.md).

![Authenticated CustomerIQ application](technical_handoff/v2/screenshots/overview-desktop.png)

## Application and engineering

FastAPI, DuckDB and a responsive browser console provide segmentation, profiles, calibrated response probabilities, targeting simulation/export, calibration/lift, subgroup and drift evidence, batch CSV scoring, experiment history and follow-up benchmark comparisons. The deployed predictor remains the original frozen v1 model.

Production mode adds hashed bearer credentials, reader/analyst/administrator roles, HTTPS/host enforcement, a trusted manifest pin, role-scoped rate limiting, redacted hash-chain audit logs and security telemetry. Dashboard credentials remain only in page memory. Files stay in memory; uploads are limited to 2 MB/2,000 rows with schema/header/width/type checks. There are no embedded demo credentials or automatic license acceptance.

![Exploratory cohort-policy evidence](technical_handoff/v2/figures/cohort_policy_ap.png)

## Run

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install -r requirements-cpu.lock
.venv/Scripts/python -m pip install . --no-deps
.venv/Scripts/python -m customeriq.cli audit
.venv/Scripts/python -m customeriq.cli serve
```

Open http://127.0.0.1:8000. Default local development mode is not a network-facing production deployment. Set explicit secure configuration before deployment: [production guide](technical_handoff/v2/PRODUCTION_SECURITY.md). On Linux use `.venv/bin/python`; set `CUSTOMERIQ_ROOT` when running an installed wheel outside the checkout. Follow-up replication instructions: [reproducibility](technical_handoff/v2/REPRODUCIBILITY.md).

## Verification and evidence

The [v2 validation report](technical_handoff/v2/FINAL_VALIDATION_REPORT.md) records actual unit/integration, security/RBAC, concurrency/upload, solver, graph-parity, browser, clean-install, package, CPU and Docker statuses. [Experiment inventory](technical_handoff/v2/EXPERIMENT_INVENTORY.csv), [frozen-evidence preservation](technical_handoff/v2/V1_PRESERVATION.json), [native predictions/weights](runs/v2), [model cards](technical_handoff/v2/MODEL_CARDS.md) and [checksums](technical_handoff/v2/ARTIFACT_MANIFEST.json) support review. The complete original [v1 handoff](technical_handoff) remains intact, including its 32 requested documents, predictions, 30 figures and eight screenshots.

TabPFN remains gated by human license acceptance: [current status](technical_handoff/v2/TABPFN_STATUS.json). Original Google TabNet was blocked by removed TensorFlow APIs; the earlier DreamQuark reproduction remains distinctly labeled. COIL has conflicting UCI/original license statements; raw acquired files are not committed or exposed in the app. No commercial-use permission is implied. Docker/real TLS, distributed controls and independent security/privacy review are not claimed passed unless explicitly recorded.

No causal uplift, actual profit, CLV, algorithmic novelty or universal model superiority is claimed. All follow-up work is [AI-assisted](technical_handoff/v2/CONTRIBUTION_RECORD.md) and requires human review. No papers, posters, presentations or interview materials are generated. Code retains the original [MIT license](LICENSE); dataset/model terms are separate. [Original capstone README](archive/README_CAPSTONE.md) · [CustomerIQ v1 README](archive/README_CUSTOMERIQ_V1.md).
''',encoding='utf-8')
    if (DOC/'TABPFN_MODEL_RESULTS.csv').exists():
        from .foundation_report import update
        update()
    verify_preservation();manifest()
    print('follow-up handoff and figures generated',len(fits),flush=True)

def manifest():
    entries=[]
    for directory in [OUT,DOC,ROOT/'customeriq',ROOT/'tests']:
        for p in sorted(directory.rglob('*')):
            if not p.is_file() or any(s in p.parts for s in ['__pycache__','data','tabpfn_cache']) or p.name=='ARTIFACT_MANIFEST.json' or p.suffix in ['.log','.pyc','.duckdb','.wal','.tmp','.lock']:continue
            entries.append({'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)})
    for name in ['README.md','pyproject.toml','requirements-cpu.lock','Dockerfile','.github/workflows/ci.yml','.gitignore','.gitattributes','scripts/configure_tabpfn.py']:
        p=ROOT/name;entries.append({'path':name,'bytes':p.stat().st_size,'sha256':sha(p)})
    dump(DOC/'ARTIFACT_MANIFEST.json',{'version':2,'self_excluded':True,'v1_manifest_untouched':sha(HANDOFF/'ARTIFACT_MANIFEST.json'),'artifacts':entries})

if __name__=='__main__':report()

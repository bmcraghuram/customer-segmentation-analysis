"""V3 evidence and communication, including unsupported business hypotheses."""
import json,shutil,subprocess,importlib.metadata
import numpy as np
import pandas as pd
from .common import OUT,DOC,preserve
from .statistics import select,cluster_draws,interval
from ..config import ROOT
from ..io import read,dump,csv,sha

def write(name,text):(DOC/name).write_text(text.strip()+'\n',encoding='utf-8')

def manifest():
    entries=[]
    for directory in [OUT,DOC,ROOT/'customeriq',ROOT/'tests']:
        for p in sorted(directory.rglob('*')):
            if not p.is_file() or any(t in p.parts for t in ['data','hillstrom_private','runtime','__pycache__']) or p.name=='ARTIFACT_MANIFEST.json' or p.suffix in ['.log','.pyc','.duckdb','.wal','.part']:continue
            entries.append({'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)})
    for name in ['README.md','pyproject.toml','requirements-phase3.lock','.github/workflows/ci.yml','Dockerfile','.gitignore']:
        p=ROOT/name
        if p.exists():entries.append({'path':name,'bytes':p.stat().st_size,'sha256':sha(p)})
    dump(DOC/'ARTIFACT_MANIFEST.json',{'version':3,'artifacts':entries,'self_excluded':True,'prior_snapshot_sha256':sha(OUT/'prior_evidence_snapshot.json')})

def report():
    preservation=preserve();value=pd.read_csv(DOC/'CUSTOMER_VALUE_RESULTS.csv');retention=pd.read_csv(DOC/'RETENTION_SURVIVAL_RESULTS.csv');rec=pd.read_csv(DOC/'RECOMMENDATION_FINAL_RESULTS.csv');uplift=pd.read_csv(DOC/'CAUSAL_UPLIFT_RESULTS.csv');curves=pd.read_csv(DOC/'UPLIFT_CURVES.csv')
    retail=pd.read_csv(OUT/'retail_final_predictions.csv');freeze=read(OUT/'retail_selection_freeze.json');causal=read(OUT/'causal_selection_freeze.json');h1=read(DOC/'CAUSAL_PRIMARY_HYPOTHESIS.json');h2=read(DOC/'VALUE_PRIMARY_HYPOTHESIS.json')
    # Practical nulls are prespecified .005 policy visits and 5% MAE reduction.
    private=OUT/'hillstrom_private/mens_evaluation.csv'
    if private.exists():
        p=pd.read_csv(private);delta=(select(p.chosen_score,.2,p.customer)-select(p.response,.2,p.customer))*p.aipw_visit.to_numpy();d=[float(delta[i].mean()) for i in cluster_draws(p.group)];h1['bootstrap_p_meaningful_null']=float((1+np.sum(np.asarray(d)<=.005))/(len(d)+1))
    else:h1['bootstrap_p_meaningful_null']=read(DOC/'STATISTICAL_UNCERTAINTY.json')['primary_hypotheses'][0]['bootstrap_p_meaningful_null']
    selected=freeze['winners']['spend'];base=np.abs(retail.future_spend-retail.spend__historical).to_numpy();error=np.abs(retail.future_spend-retail['spend__'+selected]).to_numpy();delta=base-error-.05*base;d=[float(delta[i].mean()) for i in cluster_draws(retail.customer)];h2['bootstrap_p_meaningful_null']=float((1+np.sum(np.asarray(d)<=0))/(len(d)+1))
    hypotheses=[h1,h2];pvalues=np.array([h['bootstrap_p_meaningful_null'] for h in hypotheses]);order=np.argsort(pvalues);adjusted=np.zeros(2);running=0.
    for rank,index in enumerate(order):running=max(running,min(1.,(2-rank)*pvalues[index]));adjusted[index]=running
    for index,h in enumerate(hypotheses):h['holm_adjusted_p_meaningful_null']=float(adjusted[index]);h['status']='supported_within_this_locked_study' if adjusted[index]<.05 else 'not_supported';h['p_value_caveat']='Approximate percentile-bootstrap tail inversion, not exact randomization p; intervals conditional on fitted policies/models and population observed.'
    dump(DOC/'STATISTICAL_UNCERTAINTY.json',{'primary_hypotheses':hypotheses,'bootstrap_draws':1000,'unit':'source customer or identical baseline predictor profile','seed':31415,'multiplicity':'Holm across two prespecified primary meaningful-effect tests; all other comparisons descriptive','scope':'No individual-effect identification or retraining/population-shift uncertainty guarantee'})
    dump(DOC/'HYPOTHESIS_STATUS.json',{'H1_policy_vs_response':hypotheses[0],'H2_value_vs_history':hypotheses[1],'H3_segmentation':'Secondary descriptive matched results; see SEGMENTATION_DOWNSTREAM_COMPARISON.csv; no confirmatory multiple model claim'})
    # Temporal drift is genuine observed cohort movement; thresholds are contextual.
    from ..metrics import drift
    previous=pd.read_csv(OUT/'retail_2011-06-01.csv');current=pd.read_csv(OUT/'retail_2011-09-01.csv');driftrows=[]
    for feature in ['recency','purchase_days','spending','products','interval_mean']:
        d=drift(previous[feature],current[feature]);driftrows.append({'feature':feature,**d,'alert_contextual':bool(d['psi'] is not None and d['psi']>.2),'threshold_note':'.2 PSI is a demonstration threshold, not a universal cutoff; population and seasonal effects coexist'})
    csv(DOC/'TEMPORAL_DRIFT.csv',driftrows)
    calibration=[]
    for name in ['logistic','hist','hybrid_hard','hybrid_soft','cox','rfm_rate']:
        col='repeat__'+name
        if col not in retail:continue
        for j,idx in enumerate(np.array_split(np.argsort(retail[col]),10)):calibration.append({'model':name,'bin':j,'n':len(idx),'predicted_repeat':float(retail[col].iloc[idx].mean()),'observed_repeat':float(retail.repeat.iloc[idx].mean())})
    csv(DOC/'RETENTION_CALIBRATION.csv',calibration)
    from ..metrics import paired_bootstrap
    csv(DOC/'RETENTION_SEGMENTATION_COMPARISON.csv',[{'model':name,'contrast':'hybrid minus direct HistGB average precision','scope':'secondary descriptive',**paired_bootstrap(retail.repeat,retail['repeat__'+name],retail.repeat__hist,groups=retail.customer)} for name in ['hybrid_hard','hybrid_soft']])
    from .statistics import value_metrics,binary_metrics
    earlier=set(pd.concat([pd.read_csv(OUT/('retail_'+date+'.csv')) for date in ['2010-09-01','2010-12-01','2011-03-01','2011-06-01']]).customer)
    cohortrows=[]
    for name,mask in [('previous_training_customer',retail.customer.isin(earlier)),('not_in_training_landmarks',~retail.customer.isin(earlier))]:
        g=retail[mask]
        if len(g):cohortrows.append({'cohort':name,**value_metrics(g.future_spend,g['spend__'+selected]),**{'repeat_'+k:v for k,v in binary_metrics(g.repeat,g['repeat__'+freeze['winners']['repeat']]).items()}})
    csv(DOC/'TEMPORAL_COHORT_GENERALIZATION.csv',cohortrows)
    inventory=[]
    for p in (OUT/'retail_models').glob('*/fit_record.json'):inventory.append(read(p)|{'study':'retail','model_state':p.parent.relative_to(OUT).as_posix()})
    for filename in ['causal_development_inventory.json','causal_final_inventory.json']:inventory.extend(read(OUT/filename))
    for tag in ['selection','final']:inventory.append(read(OUT/('recommend_'+tag+'_config.json'))|{'study':'recommendation','tag':tag})
    dump(DOC/'EXPERIMENT_INVENTORY.json',inventory)
    # Numerical customer-level randomized evidence retained locally, not republished.
    files=[{'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted((OUT/'hillstrom_private').rglob('*')) if p.is_file() and p.suffix not in ['.log','.pyc']]
    dump(DOC/'PRIVATE_CAUSAL_EVIDENCE_FINGERPRINTS.json',{'redistribution':'withheld; local research evidence retained; original data rights unresolved','files':files})
    dump(DOC/'PRIOR_EVIDENCE_PRESERVATION.json',preservation)
    quality=read(DOC/'RETAIL_DATA_QUALITY.json');ate=read(DOC/'MENS_ATE.json');selectedrow=value[(value.endpoint=='spend')&(value.model==selected)].iloc[0];historical=value[(value.endpoint=='spend')&(value.model=='historical')].iloc[0]
    write('PROJECT_SUMMARY.md',f'''# Phase 3 actual findings

Final selections were committed in c3dd522 before final outcomes. {preservation['checked_files']} V1/V2 evidence files remain byte-identical to 254f354. V1 remains deployed. Online Retail II and Hillstrom are separate studies with no customer/value join.

Retail: {quality['raw_lines']:,} original lines; {quality['eligible_positive_product_lines']:,} eligible positive product lines. September 2011 final cohort {len(retail):,} customers. The frozen {selected} spending model MAE is GBP {selectedrow.mae:.3f}; historical baseline GBP {historical.mae:.3f}. Relative MAE reduction {h2['relative_mae_reduction']:.2%}, so the model worsened this criterion. No final-based reselection. The primary 5% improvement hypothesis is {hypotheses[1]['status']}. Forecasts refer to 90-day gross positive purchases; not net return-adjusted revenue, margin, CLV or lifetime spending.

Hillstrom primary mens-email versus no-email final N={ate['n']:,}: estimated randomized AIPW visit ATE {ate['visit_aipw']:.4f}, 95% clustered interval [{ate['lower']:.4f}, {ate['upper']:.4f}]. At a 20% contact budget, selected uplift versus response-ranking incremental-visit difference {h1['difference_incremental_visit_policy_value']:.4f}, interval [{h1['lower']:.4f}, {h1['upper']:.4f}]. This does not establish the prespecified .005 gain. The overall randomized effect is not evidence that personalized uplift ranking beats response ranking. Women's email is a distinct secondary contrast. No individual causal effects or actual profit are identified.

Official EconML causal forests executed, along with S/T/X/R/DR learners. Official BG/NBD boundary predictions failed numerical validity under the fixed penalty; invalid results were excluded rather than changing penalties or cohorts. Gamma-Gamma's initial q<=1 additionally invalidated a finite population mean. Failures and development software corrections remain documented. Causal artifacts/predictions are retained locally with published checksums, not redistributed under an invented license.
''')
    write('MODEL_CARDS.md',f'''# V3 model cards

Retail value/count: fixed Ridge, HistGradientBoosting, CatBoost, historical rate and RFM segment means. Inputs: logged 180-day historical behavioral features, no IDs/targets. Training: earlier landmarks; June selection; September final. Selected spending/count {freeze['winners']}; poor final MAE is retained. Native CatBoost JSON and data-only linear/tree adapters have executed parity checks. BG/NBD uses official lifetimes .11.3, all-prior purchase-day histories, fixed .01 penalty; its numerical boundary failure is not a numerical benchmark score. Gamma-Gamma requires positive repeat value, weak frequency/value association and finite population mean; cannot be presented as successful when invalid.

Retention: logistic, HistGB, RFM training-derived rate and Cox PH. Outcome is observed 90-day repeat/inactivity, not permanent churn. Cox uses latest earlier cohort and administrative censoring; PH diagnostics archived, assumption violations require caution. November cohort has partial followup; no fabricated 90-day label. Chosen {freeze['winners']['repeat']} remains a research model, not a replacement for V1.

Segmentation: log-standardized behavior, raw/PCA K-means and diagonal GMM, RFM and DBSCAN with nearest-core-within-eps assignment. Outcome-independent k selection, shared-customer temporal ARI/AMI, minimum size and noise rates. These are operational summaries, not natural customer kinds. Soft/hard hybrids compare the same underlying input cohort/features.

Recommendations: popularity, sparse cosine item neighbours and rank24 truncated SVD on prior purchase-day interactions. Repeat items allowed, future unknown items retained in relevance denominator, no random interaction splits. Factors and similarity matrices retained. Selection is frozen on June NDCG@20.

Causal: separate randomized pair contrasts, known e=.5 for evaluation; S/T/X/R/DR learners with grouped cross-fitting. Official econml .17.1 CausalForestDML ran with honest trees, fixed100 estimators/depth8/min_leaf50, grouped nuisance folds, two development seeds. Forest nuisance treatment model estimates arm proportion; AIPW policy evaluation still uses documented known .5. Restricted numerical tree-state arrays retained locally; no unverified live forest reconstruction/serving is claimed. Selected mens {causal['arms']['mens']['winner']}, womens {causal['arms']['womens']['winner']}. These are conditional-average modeling devices, not identifiable individual effects. API serves aggregate causal evidence only.

Every result refers to the recorded source population, outcome horizon and costs. Shared-customer bootstrap intervals condition on fitted models and cannot guarantee external transportability. Neither model family nor positive ATE establishes personalized policy superiority.
''')
    write('DATASET_PROVENANCE_AND_LICENSING.md','''# Dataset provenance and rights

See DATASET_PROVENANCE.json for original URLs, dictionary, timestamps, archive/member hashes and treatment semantics. Online Retail II: Daqing Chen (2012), UCI, DOI10.24432/C5CG6D, CC BY4.0. Original workbook spans Dec2009-Dec2011. Data are transactions from a UK non-store giftware retailer, including wholesalers. No campaign assignment/channel field. Positive-sale processing excludes returns/cancellations/missing customer IDs/non-product administrative codes. These exclusions define gross-purchase estimands and limit representativeness.

Hillstrom: Kevin Hillstrom/MineThatData, March2008 public challenge; the original author explicitly invites analysis and reporting. Formal data redistribution/commercial license not found. TensorFlow documentation CC BY is not a data license. Raw features, record assignments, fitted models and per-customer prediction evidence remain local in ignored hillstrom_private/data directories; only aggregate research results and numerical fingerprints are published. No commercial or redistribution rights implied. HTTPS primary endpoints fail certificate verification; the public original HTTP file was used without disabling TLS verification. Its fingerprint detects later change but cannot authenticate a first HTTP download. Treatment arms and two-week visit/conversion/spend definitions come from the primary author's documentation.

Criteo optional source/license investigated: CC BY-NC-SA4.0, 25M rows, privacy subsampling changes original incrementality. Not acquired because it adds cost without answering a necessary new primary question. Olist, Retailrocket and Instacart not needed. No fabricated joined histories or customer identities.
''')
    write('RESEARCH_LIMITATIONS.md','''# Scientific and production limits

Single retrospective retailer, wholesalers and seasonal movement; missing-ID transactions excluded, positive transactions are not net sales, exact line deduplication may remove legitimate repeated lines. First observed purchase need not be customer acquisition. Repeated customers across historical landmarks support existing-population temporal forecasting, not new-person independence. Customer bootstrap captures matched-customer variation, not refitting or new-retailer uncertainty. One final landmark, two development stochastic seeds and fixed small model budgets limit generality. Negative spending results and invalid probabilistic fits are not replaced. No convergence claim follows from a finite fit alone.

The March/June rolling development and September final origins have ordered non-overlapping future windows. Survival durations are next-purchase time, right-censored administratively; inactivity is not permanent churn. PH diagnostic violations may limit the Cox model. Horizon discrimination excludes people censored before that horizon when needed, not an IPCW estimator. Historical residual intervals have no arbitrary temporal-shift coverage guarantee. PCA is a learned linear representation, not deep learning; new neural value/recommendation models were deferred because existing V2 architecture comparisons and these bounded baselines already address the necessary evidence.

Hillstrom design is documented randomized but there are no original identity keys or full assignment logs. Profile grouping cannot prove independence of individuals; .5 conditional propensity is based on documented design. Policy estimates evaluate a fixed ranked policy conditional on held-out covariates; bootstrap does not refit policies or reselect thresholds. Primary tests use approximate bootstrap tails and Holm; all secondary arms/endpoints/models are descriptive. Visits are the primary endpoint, not purchased revenue. Secondary conversion is sparse; weak power and wide spending intervals prevent strong monetary claims. Randomized average effect does not prove individual-effect identification or uplift-ranking superiority. Interference, measurement validity and transportability remain assumptions.

No formal Hillstrom redistribution license; raw/customer-level artifacts retained locally with published hashes. HTTP first-download provenance is weaker than authenticated TLS. Independent rights review is required for commercial use. Retail and randomized models are not a validated joint pipeline. Any cross-dataset treatment/value integration remains unsupported without shared observed randomized transaction data.

Single-process authentication/rates/audit controls from V2 remain, with an additional trusted V3 evidence pin for production endpoints. Real TLS/proxy, distributed limiting, audit external anchoring/rotation, production secret management, Docker runtime (if unavailable), penetration/privacy review and multi-tenancy are not claimed validated. Published Retail hashes are pseudonyms, not a guarantee of anonymization. No paid/GPU resources, actual profit, causal uplift from observational retail data, or unsupported novelty claims.
''')
    write('SYSTEM_ARCHITECTURE.md','''# Dataset-specific architecture

Official-source ingestion -> source SHA256/dictionaries/quality -> isolated DuckDB/Parquet retail layer and local Hillstrom CSV -> time-indexed or profile-group partitions -> committed protocol/selection freezes -> development-only preprocessing/representations/nuisance cross-fitting -> independent final prediction files -> numerical/statistical validation -> signed-by-configuration SHA256 manifest -> FastAPI research views.

The unchanged V1 response predictor continues serving original API scoring. V3 retail endpoints expose retrospective opaque profiles, finite-horizon predictions and recommendations to analyst/admin only. Aggregate retail/causal modules are readable by authenticated readers. Production V3 data require CUSTOMERIQ_V3_MANIFEST_SHA256 supplied through trusted configuration in addition to the V1 manifest pin. No arbitrary artifacts, paths or Hillstrom customer records are accepted/served. Model files use data-only/native formats; no pickle loader. Raw source data and local licensed-restricted causal evidence are ignored by Git.

Budget optimization consumes benefit scores, values, costs and resource caps within a compatible dataset. It never joins Hillstrom to Retail II or presents transferred GBP forecasts as experimentally validated. Every UI view names its dataset, horizon and research-only scope.
''')
    write('REPRODUCIBILITY.md','''# Reproduce V3 on CPU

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
''')
    write('CONTRIBUTION_DISCLOSURE.md','''# AI-assisted contributions

The user specified the scientific objectives, preservation constraints and authorized research execution, branch pushes and PR updates. OpenAI Codex designed the locked protocol, audited primary sources and licenses, implemented ingestion/features/learners/optimization/security/UI, ran CPU experiments and tests, identified and corrected development bugs, and generated actual numerical evidence/figures and technical handoff. No independent human scientific/security/legal review is implied. Model architecture names refer to established methods; no unsupported novelty. No academic manuscripts, presentations, posters or interview materials generated. No paid or GPU computing used.
''')
    write('REFERENCE_SOURCES.md','''# Primary references verified for V3

- UCI/Chen Online Retail II: https://archive.ics.uci.edu/dataset/502/online+retail+ii ; DOI10.24432/C5CG6D. Data dictionary/license and observation window.
- Hillstrom original randomized challenge: https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html . Assignment probabilities, three arms, two-week outcomes and public analysis invitation; no formal redistribution license inferred.
- TensorFlow official dataset description: https://www.tensorflow.org/datasets/catalog/hillstrom . Corroborating schema, not a license for the underlying data.
- Criteo publisher: https://ailab.criteo.com/criteo-uplift-prediction-dataset/ . CC BY-NC-SA and privacy subsampling; optional benchmark not acquired.
- Lifetimes official implementation/docs: https://github.com/CamDavidsonPilon/lifetimes ; https://lifetimes.readthedocs.io/en/latest/Quickstart.html . MIT software license; BG/NBD/Gamma-Gamma .11.3.
- Lifelines official implementation/docs: https://github.com/CamDavidsonPilon/lifelines ; https://lifelines.readthedocs.io/en/latest/fitters/regression/CoxPHFitter.html . MIT software, .30.3.
- EconML official implementation/docs: https://github.com/py-why/EconML ; https://www.pywhy.org/EconML/_autosummary/econml.dml.CausalForestDML.html . Official .17.1 wheel compatibility verified; MIT software license.
- scikit-learn official estimator definitions: https://scikit-learn.org/stable/ . HistGB, linear, clustering, SVD and preprocessing.

Installed versions and package metadata are in ENVIRONMENT.json/requirements-phase3.lock. Software licenses do not confer data commercial rights.
''')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures=DOC/'figures';figures.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout()
        for ext in ['png','svg','pdf']:fig.savefig(figures/(name+'.'+ext),bbox_inches='tight')
        plt.close(fig)
    v=value[value.endpoint=='spend'].sort_values('mae');fig,ax=plt.subplots(figsize=(9,4));ax.barh(v.model,v.mae,color=['#087f81' if m==selected else '#7d9db1' for m in v.model]);ax.set(xlabel='90-day gross spending MAE (GBP)',title='Frozen selection retained despite worse final MAE');save(fig,'future_value_mae')
    fig,ax=plt.subplots(figsize=(7,4));rr=retention[retention.endpoint=='repeat'];ax.bar(rr.model,rr.ap,color='#087f81');ax.set(ylabel='Average precision',title='Strictly future 90-day repeat prediction');ax.tick_params(axis='x',rotation=25);save(fig,'retention_ap')
    fig,ax=plt.subplots(figsize=(7,4));r=rec[rec.k==20];ax.bar(r.model,r.ndcg,color='#087f81');ax.set(ylabel='NDCG@20',title='Temporal recommendation backtest, repeat items allowed');save(fig,'recommendation_ndcg')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,arm in zip(axes,['Mens E-Mail','Womens E-Mail']):
        for name in ['response',causal['arms'][arm.split()[0].lower()]['winner'],'random']:
            c=curves[(curves.arm==arm)&(curves.model==name)];ax.plot(c.fraction,c.incremental_ipw_gain,label=name)
        ax.set(title=arm+' vs No E-Mail',xlabel='Targeted population fraction',ylabel='IPW incremental visits / eligible customer');ax.legend()
    save(fig,'randomized_uplift_curves')
    fig,ax=plt.subplots(figsize=(8,4));u=uplift[(uplift.arm=='Mens E-Mail')&(uplift.budget==.2)];ax.errorbar(u.model,u.incremental_visits_per_eligible_customer,yerr=[u.incremental_visits_per_eligible_customer-u.lower,u.upper-u.incremental_visits_per_eligible_customer],fmt='o',capsize=3);ax.set(ylabel='AIPW incremental visits per eligible customer',title='20% budget; descriptive 95% profile-group intervals');ax.tick_params(axis='x',rotation=30);save(fig,'policy_uncertainty')
    fig,ax=plt.subplots(figsize=(8,4));st=pd.read_csv(DOC/'SEGMENT_STABILITY.csv');ax.barh(st.model,st.ari,color='#087f81');ax.set(xlabel='Adjusted Rand index',title='Shared-customer segment assignments June to September');save(fig,'temporal_segment_stability')
    archive=ROOT/'archive/README_CUSTOMERIQ_V2.md'
    if not archive.exists():shutil.copyfile(ROOT/'README.md',archive)
    readme=f'''# CustomerIQ

**Reproducible CPU customer intelligence, temporal forecasting and randomized marketing evaluation.**

CustomerIQ extends the original capstone with independently audited research studies and a FastAPI/DuckDB application. Original capstone, research-validation branch, deployed V1 response model and all {preservation['checked_files']:,} frozen V1/V2 evidence files remain preserved. [PR #2](https://github.com/bmcraghuram/customer-segmentation-analysis/pull/2) is for review; main is not merged.

## Phase 3 actual findings

- **Randomized email effect:** Hillstrom mens-email versus no-email estimated visit ATE **{ate['visit_aipw']:.4f}** (95% grouped interval **[{ate['lower']:.4f}, {ate['upper']:.4f}]**) on {ate['n']:,} held-out customers. This identifies an average randomized contrast under the experiment assumptions, not individual effects.
- **Personalization remains inconclusive:** at 20% budget, frozen uplift versus response ranking difference **{h1['difference_incremental_visit_policy_value']:.4f}** visits per eligible customer, interval **[{h1['lower']:.4f}, {h1['upper']:.4f}]**. The prespecified .005 improvement is not established. Both email arms remain distinct.
- **Negative value-model result:** the frozen {selected} model has 90-day spending MAE **GBP {selectedrow.mae:.2f}**, versus historical baseline **GBP {historical.mae:.2f}**, on {len(retail):,} September customers. It worsened MAE by **{-h2['relative_mae_reduction']:.1%}**. No retrospective model replacement.
- **Executed temporal intelligence:** historical RFM/mixtures/density/PCA, direct and matched hybrids, Cox censor-aware repeat risk, popularity/cosine/SVD recommendations, policy cost scenarios and bounded exact optimization. Official EconML causal forest and S/T/X/R/DR ran on CPU. Invalid BG/NBD and Gamma-Gamma assumptions/numerics are documented, not turned into favorable scores.

![Actual dataset-specific retail application](technical_handoff/v3/screenshots/retail-desktop.png)

![Randomized policy uncertainty](technical_handoff/v3/figures/policy_uncertainty.png)

## Scientific boundaries

Retail II predicts strictly future **90-day positive gross GBP purchases**, not net profit or unqualified lifetime value. Hillstrom measures two-week randomized email visits/conversions/spending. **No unrelated customers or histories are joined.** Its public challenge invites analysis but provides no verified redistribution license; raw records and customer-level causal artifacts remain local, with published fingerprints. Retail is CC BY4.0. Financial scenarios use explicit assumptions and do not establish realized business profit.

The [protocol](technical_handoff/v3/RESEARCH_PROTOCOL.md) was committed before final outcomes, followed by [frozen selections](runs/v3). Primary practical-effect tests use paired/profile-clustered intervals and Holm adjustment; negative/inconclusive findings remain. [Value](technical_handoff/v3/CUSTOMER_VALUE_RESULTS.csv), [retention/survival](technical_handoff/v3/RETENTION_SURVIVAL_RESULTS.csv), [recommendations](technical_handoff/v3/RECOMMENDATION_FINAL_RESULTS.csv), [causal policy](technical_handoff/v3/CAUSAL_UPLIFT_RESULTS.csv), [limitations](technical_handoff/v3/RESEARCH_LIMITATIONS.md).

## Run on CPU

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install -r requirements-phase3.lock
.venv/Scripts/python -m pip install . --no-deps
.venv/Scripts/python -m customeriq.cli serve
```

Open http://127.0.0.1:8000. Linux uses `.venv/bin/python`. V1 scoring stays unchanged; V3 views are clearly dataset-specific historical demonstrations. Local development mode is loopback only. Production retains [V2 secure configuration](technical_handoff/v2/PRODUCTION_SECURITY.md) and additionally requires `CUSTOMERIQ_V3_MANIFEST_SHA256` for V3 evidence endpoints. Authentication/RBAC, strict inputs, request limits, audit and rate controls remain. Raw Hillstrom customers are never served. See [architecture](technical_handoff/v3/SYSTEM_ARCHITECTURE.md), [reproducibility](technical_handoff/v3/REPRODUCIBILITY.md), [model cards](technical_handoff/v3/MODEL_CARDS.md) and [actual validation](technical_handoff/v3/FINAL_VALIDATION_REPORT.md).

## Prior evidence and provenance

V1 frozen calibrated logistic: AP .4018, ROC-AUC .8402, Brier .1017. V2 includes cohort-policy sensitivity, separate Bank/COIL benchmarks, safe RealMLP reconstruction and official licensed TabPFN marketing evaluation; CPU-blocked tasks and COIL rights conflicts remain explicit. [V1 handoff](technical_handoff), [V2 handoff](technical_handoff/v2), [V2 README](archive/README_CUSTOMERIQ_V2.md), [original capstone](archive/README_CAPSTONE.md).

No paid/GPU compute, unsupported novelty or manufactured significance. [AI-assisted contributions](technical_handoff/v3/CONTRIBUTION_DISCLOSURE.md); independent review required. No manuscripts, posters, presentations or interview materials generated. Code [MIT](LICENSE); data/model rights separate.
'''
    (ROOT/'README.md').write_text(readme,encoding='utf-8');manifest();print('V3 handoff and six figure sets generated',flush=True)

if __name__=='__main__':report()

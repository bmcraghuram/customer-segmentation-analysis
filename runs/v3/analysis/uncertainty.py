"""Reproducible supplementary intervals; no model fitting or reselection.

Run from the checkout: python runs/v3/analysis/uncertainty.py
All intervals are descriptive, conditional on frozen models and held-out ranks.
"""
import importlib.metadata
import numpy as np
import pandas as pd
from customeriq.phase3.common import OUT,DOC,preserve
from customeriq.phase3.statistics import cluster_draws,interval
from customeriq.followup.decision import exact
from customeriq.io import csv,dump,read

preserve();recommendation=[]
r=pd.read_csv(OUT/'recommend_final_customer_metrics.csv');chosen=read(OUT/'recommendation_selection_freeze.json')['winner']
for k in [10,20]:
    a=r[(r.model==chosen)&(r.k==k)].set_index('customer').sort_index()
    for other in ['popularity','item_cosine']:
        b=r[(r.model==other)&(r.k==k)].set_index('customer').loc[a.index]
        draws=list(cluster_draws(a.index))
        for metric in ['recall','ndcg']:
            d=(a[metric]-b[metric]).to_numpy();recommendation.append({'selected_model':chosen,'comparator':other,'k':k,'metric':metric,'paired_difference':float(d.mean()),**interval([float(d[i].mean()) for i in draws]),'scope':'descriptive paired customer bootstrap; future-empty customers included'})
csv(DOC/'RECOMMENDATION_PAIRED_UNCERTAINTY.csv',recommendation)

curve=[];optimization=[]
for arm in ['mens','womens']:
    path=OUT/'hillstrom_private'/f'{arm}_evaluation.csv'
    if not path.exists():continue
    p=pd.read_csv(path);draws=list(cluster_draws(p.group));n=len(p);fractions=np.linspace(0,1,101)
    rankweights=np.trapezoid(np.arange(n)[None,:]<np.floor(n*fractions[:,None]),fractions,axis=0)
    names=['s','t_learner','x','r','dr','causal_forest','response','random','uncertainty_aware']
    for name in names:
        score=p.customer.map(lambda x:int(x[:12],16)/16**12).to_numpy() if name=='random' else p.uncertainty_score.to_numpy() if name=='uncertainty_aware' else p[name].to_numpy()
        order=np.lexsort((p.customer,-score));weights=np.zeros(n);weights[order]=rankweights
        auuc=weights*p.ipw_visit.to_numpy();qini=(weights-.5)*p.ipw_visit.to_numpy()
        for metric,influence in [('auuc_ipw',auuc),('qini_ipw',qini)]:curve.append({'arm':arm,'model':name,'metric':metric,'estimate':float(influence.mean()),**interval([float(influence[i].mean()) for i in draws]),'scope':'descriptive fixed held-out covariate-rank bootstrap; no population transport/retraining guarantee'})
    small=pd.read_csv(OUT/'hillstrom_private'/f'{arm}_exact_instance.csv');indices=list(cluster_draws(small.group));cases=pd.read_csv(DOC/'CAUSAL_EXACT_VS_GREEDY.csv');cases=cases[cases.arm==arm]
    for _,row in cases.iterrows():
        selected=exact(np.clip(small.chosen_score.to_numpy(),0,1),small.cost_cents.to_numpy(int),int(row.assumed_value_cents),int(row.budget_cents),int(row.count_cap));mask=np.zeros(len(small));mask[selected]=1;v=mask*small.ipw_visit.to_numpy()
        optimization.append({'arm':arm,'assumed_value_cents':row.assumed_value_cents,'budget_cents':row.budget_cents,'count_cap':row.count_cap,'heldout_incremental_ipw':float(v.mean()),**interval([float(v[i].mean()) for i in indices]),'scope':'80 fixed customers; typically very wide interval; no observed individual effect/profit'})
csv(DOC/'CAUSAL_CURVE_UNCERTAINTY.csv',curve);csv(DOC/'CAUSAL_EXACT_POLICY_UNCERTAINTY.csv',optimization)
packages=['lifetimes','lifelines','econml','openpyxl','scikit-learn','catboost']
dump(DOC/'SOFTWARE_COMPATIBILITY.json',{name:{'version':importlib.metadata.version(name),'license_metadata':importlib.metadata.metadata(name).get('License-Expression') or importlib.metadata.metadata(name).get('License'),'python_requires':importlib.metadata.metadata(name).get('Requires-Python'),'dependency_constraints':importlib.metadata.requires(name),'execution':'CPU executed; see model records/parity and recorded failures'} for name in packages})
(DOC/'HANDOFF_INDEX.md').write_text('''# V3 handoff index

Protocol: RESEARCH_PROTOCOL.md; selections: runs/v3/*selection_freeze.json (committed c3dd522).
Provenance/licensing: DATASET_PROVENANCE_AND_LICENSING.md, DATASET_PROVENANCE.json, SOFTWARE_COMPATIBILITY.json.
Time/data: TEMPORAL_SPLIT_INVENTORY.json, RETAIL_DATA_QUALITY.json, TEMPORAL_DRIFT.csv.
Segmentation: SEGMENTATION_RESULTS.csv, SEGMENT_STABILITY.csv, SEGMENT_PROFILES.csv, SEGMENTATION_DOWNSTREAM_COMPARISON.csv, RETENTION_SEGMENTATION_COMPARISON.csv.
Value: CUSTOMER_VALUE_RESULTS.csv, VALUE_CALIBRATION.csv, VALUE_UNCERTAINTY.csv, TEMPORAL_COHORT_GENERALIZATION.csv.
Retention/survival: RETENTION_SURVIVAL_RESULTS.csv, RETENTION_CALIBRATION.csv, CENSORED_COHORT_SURVIVAL.json, runs/v3/retail_models/final/cox_ph_diagnostics.csv.
Recommendations: RECOMMENDATION_FINAL_RESULTS.csv, RECOMMENDATION_PAIRED_UNCERTAINTY.csv; per-customer metrics, recommendations and factors in runs/v3.
Causal: CAUSAL_UPLIFT_RESULTS.csv, CAUSAL_CURVE_UNCERTAINTY.csv, UPLIFT_CURVES.csv, RANDOMIZATION_AND_POWER_AUDIT.json, separate arm ATE/secondary outcomes.
Policy: CAUSAL_COST_CONSTRAINED_POLICY.csv, CAUSAL_EXACT_VS_GREEDY.csv, CAUSAL_EXACT_POLICY_UNCERTAINTY.csv, POLICY_VALUE_SCENARIOS.csv.
Statistics: STATISTICAL_UNCERTAINTY.json, HYPOTHESIS_STATUS.json; supplementary intervals descriptive, no selection changes.
Models/limitations/disclosure: MODEL_CARDS.md, RESEARCH_LIMITATIONS.md, CONTRIBUTION_DISCLOSURE.md.
Verification: FINAL_VALIDATION_REPORT.md, APPLICATION_TEST_RESULTS.json, BROWSER_TEST_RESULTS.json, PACKAGE_TEST_RESULTS.json, ENVIRONMENT.json, ARTIFACT_MANIFEST.json.

Six actual figure sets each PNG/SVG/PDF, four genuine browser screenshots. Raw/Hillstrom customer-level evidence remains local; published private fingerprints do not pretend to contain redistributed data. Supplementary analysis command: python runs/v3/analysis/uncertainty.py. Existing V1/V2 handoffs remain intact.
''',encoding='utf-8')
print('Supplementary paired and randomized uncertainty complete',len(recommendation),len(curve),len(optimization),flush=True)

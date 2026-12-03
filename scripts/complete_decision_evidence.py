"""Complete predefined calibrated robustness and budget comparisons.

All selection and thresholds remain frozen. No outcome-based new tuning.
"""
import numpy as np
import pandas as pd
from customeriq.config import RUN,HANDOFF
from customeriq.io import csv,read,dump
from customeriq.data import audit_and_split
from customeriq.evaluation import perturbations
from customeriq.artifacts import PortableSystem
from customeriq.calibration import Calibrator
from customeriq.metrics import metrics,targeting,BUDGETS

registry=read(RUN/'registry.json')
for entry in registry['models'].values():entry['directory']=entry['directory'].replace('\\','/')
dump(RUN/'registry.json',registry)
entry=registry['models'][registry['primary_model']];model=PortableSystem(RUN/entry['directory'],entry['system_sha256']);cal=Calibrator.restore(read(RUN/'calibrator.json'))
df=audit_and_split();test=df[df.partition=='holdout'].reset_index(drop=True)
rows=pd.read_csv(HANDOFF/'ROBUSTNESS_RESULTS.csv').drop_duplicates(['model','perturbation']);rows=rows[rows.model!='primary_calibrated']
extra=[]
for shift,x in perturbations(test):
    base=rows[rows.perturbation==shift].iloc[0]
    extra.append({'model':'primary_calibrated','perturbation':shift,'evidence_type':'predefined_simulated_matched; frozen calibration','segment_ari':base.segment_ari,**metrics(test.Response,cal.predict(model.predict(x)))})
csv(HANDOFF/'ROBUSTNESS_RESULTS.csv',pd.concat([rows,pd.DataFrame(extra)],ignore_index=True))
campaign=pd.read_csv(HANDOFF/'CAMPAIGN_OPTIMIZATION_RESULTS.csv');campaign=campaign[~campaign.strategy.isin(['primary_raw','beta_expected_value','raw_expected_value'])]
raw=pd.read_csv(RUN/'predictions'/(registry['primary_model']+'.csv')).set_index('row_key').loc[test.row_key].p.to_numpy();calibrated=cal.predict(raw);y=test.Response.to_numpy()
campaign_extra=[]
for f in BUDGETS:
    campaign_extra.append({'strategy':'primary_raw',**targeting(y,raw,f,test.row_key)})
    for name,p in [('raw_expected_value',raw),('beta_expected_value',calibrated)]:
        # Fixed hypothetical p*25 - 2 > 0 filter, then ranking to count budget.
        candidates=np.flatnonzero(p*25-2>0);order=candidates[np.lexsort((test.row_key.to_numpy()[candidates],-p[candidates]))];idx=order[:int(len(test)*f)]
        k=len(idx);precision=float(y[idx].mean()) if k else 0.
        campaign_extra.append({'strategy':name,'budget':f,'k':k,'precision_at_k':precision,'recall_at_k':float(y[idx].sum()/y.sum()),'lift_at_k':float(precision/y.mean()),'response_capture':int(y[idx].sum()),'budget_utilization':k/len(y),'assumed_response_value':25,'contact_cost':2,'scenario':'hypothetical EV positivity filter plus fixed budget; no causal profit'})
csv(HANDOFF/'CAMPAIGN_OPTIMIZATION_RESULTS.csv',pd.concat([campaign,pd.DataFrame(campaign_extra)],ignore_index=True))
dump(RUN/'postprocessing_repairs.json',{'software_repairs':['Pandas 3 MCAR float columns assigned as replacement columns','float32 CSV scalar precision reconciled; maximum difference < 1e-8','Registry directory separators normalized to POSIX for cross-platform packaging','Duplicate raw selected-model robustness rows removed'], 'predefined_evidence_completion':['Rule-based RFM assignments and resampling thresholds','Frozen primary calibration under matched corruptions','Raw vs calibrated budget and fixed hypothetical EV-filter targeting'], 'model_selection_changed':False,'thresholds_changed':False,'holdout_predictions_retrained':False,'calibration_note':'Beta logistic coefficients unconstrained; monotonicity not guaranteed; calibration can alter ranking'})
print('calibrated robustness and targeting complete')

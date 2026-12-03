"""Read-only dataset-specific research views protected by existing API security."""
import os,re
import pandas as pd
from fastapi import HTTPException,Request
from .common import OUT,DOC
from ..config import ROOT
from ..io import read,sha

def verified(path,request):
    manifest=DOC/'ARTIFACT_MANIFEST.json'
    if not manifest.exists():raise HTTPException(503,'Phase 3 evidence not sealed')
    if request.app.state.security.production:
        expected=os.getenv('CUSTOMERIQ_V3_MANIFEST_SHA256','')
        if not re.fullmatch('[0-9a-f]{64}',expected) or sha(manifest)!=expected:raise HTTPException(503,'Trusted Phase 3 manifest pin required')
    metadata=read(manifest);entries={e['path']:e['sha256'] for e in metadata['artifacts']};name=path.relative_to(ROOT).as_posix()
    if name not in entries or not path.exists() or sha(path)!=entries[name]:raise HTTPException(503,'Phase 3 evidence integrity failure')
    return path

def records(path,request):
    frame=pd.read_csv(verified(path,request));return frame.astype(object).where(pd.notnull(frame),None).to_dict('records')

def install(app):
    @app.get('/api/phase3/retail')
    def retail_overview(request:Request):
        return {'dataset':'Online Retail II','scope':'Retrospective 2011-09-01 snapshot; 90-day gross positive GBP purchases, not net margin or lifetime value. Separate from Hillstrom and the deployed V1 response model.','value':records(DOC/'CUSTOMER_VALUE_RESULTS.csv',request),'retention':records(DOC/'RETENTION_SURVIVAL_RESULTS.csv',request),'recommendation':records(DOC/'RECOMMENDATION_FINAL_RESULTS.csv',request),'segments':records(DOC/'SEGMENT_STABILITY.csv',request),'uncertainty':records(DOC/'VALUE_UNCERTAINTY.csv',request),'quality':read(verified(DOC/'RETAIL_DATA_QUALITY.json',request)),'drift':records(DOC/'TEMPORAL_DRIFT.csv',request),'selection':read(verified(OUT/'retail_selection_freeze.json',request))}

    @app.get('/api/phase3/causal')
    def causal_overview(request:Request):
        return {'dataset':'Hillstrom randomized email experiment','scope':'Aggregate noncommercial research demonstration only. Mens and Womens email retain distinct randomized contrasts with No E-Mail. Effects are population/policy estimates, not identifiable individual effects or realized profit. No Retail II customer linkage.','results':records(DOC/'CAUSAL_UPLIFT_RESULTS.csv',request),'cost_policy':records(DOC/'CAUSAL_COST_CONSTRAINED_POLICY.csv',request),'exact':records(DOC/'CAUSAL_EXACT_VS_GREEDY.csv',request),'randomization':read(verified(DOC/'RANDOMIZATION_AND_POWER_AUDIT.json',request)),'hypotheses':read(verified(DOC/'HYPOTHESIS_STATUS.json',request)),'selection':read(verified(OUT/'causal_selection_freeze.json',request))}

    @app.get('/api/customer/retail-v3/index')
    def retail_index(request:Request,limit:int=25):
        if not 1<=limit<=100:raise HTTPException(422,'Limit must be 1..100')
        f=pd.read_csv(verified(OUT/'retail_2011-09-01.csv',request));return {'customers':f.customer.sort_values().head(limit).tolist(),'total':len(f),'opaque_keys':True}

    @app.get('/api/customer/retail-v3/profile/{customer_key}')
    def retail_profile(customer_key:str,request:Request):
        if not re.fullmatch('[0-9a-f]{24}',customer_key):raise HTTPException(422,'Invalid opaque customer key')
        f=pd.read_csv(verified(OUT/'retail_2011-09-01.csv',request));f=f[f.customer==customer_key]
        if f.empty:raise HTTPException(404,'Customer not found')
        p=pd.read_csv(verified(OUT/'retail_final_predictions.csv',request));p=p[p.customer==customer_key]
        if p.empty:raise HTTPException(503,'Forecast missing')
        selection=read(verified(OUT/'retail_selection_freeze.json',request))['winners'];recommendation=read(verified(OUT/'recommendation_selection_freeze.json',request))['winner'];r=pd.read_csv(verified(OUT/'recommend_final_lists.csv',request));r=r[(r.customer==customer_key)&(r.model==recommendation)]
        return {'dataset':'Online Retail II','cutoff':'2011-09-01','horizon_days':90,'customer_key':customer_key,'historical':{k:float(f.iloc[0][k]) for k in ['recency','purchase_days','spending','products','interval_mean']},'future_gross_spending_gbp':float(p.iloc[0]['spend__'+selection['spend']]),'future_purchase_days':float(p.iloc[0]['count__'+selection['count']]),'repeat_probability':float(p.iloc[0]['repeat__'+selection['repeat']]),'inactivity_probability':1-float(p.iloc[0]['repeat__'+selection['repeat']]),'spending_interval_90':[float(p.iloc[0]['spend__lower90']),float(p.iloc[0]['spend__upper90'])],'recommended_item_codes':r.iloc[0]['items'].split('|')[:20] if not r.empty else [],'scope':'Historical backtest, not a live connected customer pipeline. Uncertainty intervals do not guarantee coverage under temporal shift.'}

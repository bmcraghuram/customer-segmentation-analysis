import hashlib,json,secrets
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from customeriq.phase3.common import preserve,OUT,DOC
from customeriq.phase3.data import snapshot,attach_labels,FEATURES
from customeriq.phase3.statistics import aipw,select
from customeriq.phase3.portable import checked_export,predict
from customeriq.io import sha,read
from customeriq.config import HANDOFF

def test_prior_v1_v2_evidence_unchanged():assert preserve()['status']=='passed'

def test_features_do_not_depend_on_future_transactions():
    f=pd.DataFrame({'customer':['c1']*4,'date':pd.to_datetime(['2011-01-01','2011-02-01','2011-03-02','2011-05-01']),'quantity':[1,2,3,4],'sales':[5.,6.,700.,800.],'item':['a1','b2','c3','d4']});f['day']=f.date.dt.floor('D')
    a=snapshot(f,'2011-03-01',labels=False);g=f.copy();g.loc[g.date>=pd.Timestamp('2011-03-01'),'sales']*=1000;b=snapshot(g,'2011-03-01',labels=False)
    pd.testing.assert_frame_equal(a,b);assert a.purchase_days.iloc[0]==2;assert a.spending.iloc[0]==11
    labeled=attach_labels(f,a);assert labeled.future_spend.iloc[0]==1500

def test_censoring_does_not_create_fully_observed_inactivity():
    f=pd.DataFrame({'customer':['c1','c2'],'date':pd.to_datetime(['2011-10-01','2011-11-09']),'quantity':[1,1],'sales':[1.,1.],'item':['a1','a1']});f['day']=f.date.dt.floor('D');s=snapshot(f,'2011-11-01',labels=False);r=attach_labels(f,s)
    assert r.followup_days.iloc[0]==9;assert r.event.iloc[0]==0;assert r.duration.iloc[0]==9

def test_aipw_known_randomization_identity_and_treatment_rejection():
    y=np.array([0.,1.,0.,1.]);t=np.array([0,1,0,1]);z=aipw(y,t,np.zeros(4),np.zeros(4));np.testing.assert_array_equal(z,[0,2,0,2])
    with pytest.raises(ValueError):aipw(y,np.array([0,.2,1,0]),y,y)
    with pytest.raises(ValueError):aipw(y,t,y,y,e=0)
    ids=np.array(['b','a','c','d']);mask=select(np.ones(4),.25,ids);assert mask.sum()==1 and mask[1]==1

def test_final_models_cannot_be_reselected_or_overwritten(monkeypatch):
    from customeriq.phase3 import retail,causal
    def refuse_refit(*args,**kwargs):raise AssertionError('Guard must run before any refit or artifact write')
    monkeypatch.setattr(retail,'fit_models',refuse_refit);monkeypatch.setattr(causal,'fit',refuse_refit)
    for fn in [retail.develop,retail.evaluate,causal.develop,causal.evaluate]:
        with pytest.raises(RuntimeError,match='V3'):fn()

def test_data_only_regression_and_classification_parity(tmp_path):
    from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
    rng=np.random.default_rng(17);x=rng.normal(size=(80,4));y=x[:,0]**2+x[:,1]
    for name,m in [('reg',HistGradientBoostingRegressor(max_iter=5).fit(x,y)),('cls',HistGradientBoostingClassifier(max_iter=5).fit(x,y>np.median(y)))]:
        r=checked_export(m,tmp_path/(name+'.json'),x);assert r['maximum_parity_error']<1e-6

def test_final_cohort_and_recommendation_denominators():
    f=pd.read_csv(OUT/'retail_2011-09-01.csv');p=pd.read_csv(OUT/'retail_final_predictions.csv');assert set(f.customer)==set(p.customer);assert not any(c.startswith('future_') for c in f)
    r=pd.read_csv(OUT/'recommend_final_customer_metrics.csv');assert set(r.customer)==set(f.customer);assert r.recall.between(0,1).all();assert r.ndcg.between(0,1).all()
    assert read(OUT/'retail_selection_freeze.json')['winners']['spend']=='hybrid_soft'

def test_phase3_authorization_integrity_and_malicious_keys(monkeypatch,tmp_path):
    from customeriq.api import app
    tokens={role:secrets.token_urlsafe(40) for role in ['reader','analyst','admin']}
    monkeypatch.setenv('CUSTOMERIQ_MODE','production');monkeypatch.setenv('CUSTOMERIQ_PRINCIPALS',json.dumps([{'id':r,'role':r,'token_sha256':hashlib.sha256(t.encode()).hexdigest()} for r,t in tokens.items()]));monkeypatch.setenv('CUSTOMERIQ_AUDIT_LOG',str(tmp_path/'audit.jsonl'));monkeypatch.setenv('CUSTOMERIQ_MANIFEST_SHA256',sha(HANDOFF/'ARTIFACT_MANIFEST.json'));monkeypatch.setenv('CUSTOMERIQ_V3_MANIFEST_SHA256',sha(DOC/'ARTIFACT_MANIFEST.json'))
    headers=lambda r:{'Authorization':'Bearer '+tokens[r]}
    with TestClient(app,base_url='https://testserver') as c:
        assert c.get('/api/phase3/retail').status_code==401
        assert c.get('/api/customer/retail-v3/index',headers=headers('reader')).status_code==403
        assert c.get('/api/phase3/retail',headers=headers('reader')).status_code==200
        assert c.get('/api/phase3/causal',headers=headers('reader')).status_code==200
        r=c.get('/api/customer/retail-v3/index',headers=headers('analyst'));assert r.status_code==200;customer=r.json()['customers'][0]
        assert c.get('/api/customer/retail-v3/profile/'+customer,headers=headers('analyst')).status_code==200
        assert c.get('/api/customer/retail-v3/profile/SQL_DROP_TABLE',headers=headers('analyst')).status_code==422
        assert c.get('/api/customer/retail-v3/index?limit=100000',headers=headers('analyst')).status_code==422
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            statuses=list(pool.map(lambda _:c.get('/api/customer/retail-v3/profile/'+customer,headers=headers('analyst')).status_code,range(8)))
        assert statuses==[200]*8
        monkeypatch.setenv('CUSTOMERIQ_V3_MANIFEST_SHA256','0'*64);assert c.get('/api/phase3/retail',headers=headers('reader')).status_code==503

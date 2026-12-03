"""Contract, leakage, numerical, artifact and API tests on real release evidence."""
import concurrent.futures
import json
import shutil
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from customeriq.config import RUN,HANDOFF
from customeriq.data import audit_and_split,engineer,BEHAVIOR,DEMOGRAPHIC,FEATURE_SETS,EXCLUDED
from customeriq.research import grouped_split
from customeriq.representation import Representation
from customeriq.metrics import metrics,drift,targeting
from customeriq.io import read,sha
from customeriq.calibration import Calibrator
from customeriq.artifacts import PortableSystem
from customeriq.optimization import Scenario,optimize

@pytest.fixture(scope="session")
def data():return audit_and_split()

def test_primary_covariates_cannot_cross_holdout(data):
    a=set(data.loc[data.partition=="development","group_key"]);b=set(data.loc[data.partition=="holdout","group_key"])
    assert not a&b
    assert not set(EXCLUDED)&set(FEATURE_SETS["behavioral"]+FEATURE_SETS["mixed"])

def test_frozen_audit_preserves_archived_bytes(release):
    paths=[RUN/'splits.csv',RUN/'dataset_version.json',HANDOFF/'DATA_QUALITY_REPORT.json',HANDOFF/'FEATURE_REGISTRY.csv']
    before={str(p):sha(p) for p in paths}
    audit_and_split()
    assert before=={str(p):sha(p) for p in paths}

def test_nested_group_boundaries(data):
    dev=data[data.partition=="development"]
    a,b=grouped_split(dev)
    assert not set(dev.iloc[a].group_key)&set(dev.iloc[b].group_key)

def test_frequency_does_not_double_count_deals(data):
    assert np.array_equal(data.purchase_frequency,data[["NumWebPurchases","NumCatalogPurchases","NumStorePurchases"]].sum(axis=1))

def test_preprocessing_uses_only_training_data(data):
    train=data[data.partition=="development"].iloc[:100]
    rep=Representation().fit(train);before=rep.center.copy();changed=data.iloc[:10].copy();changed["MntWines"]=1e8
    rep.transform(engineer(changed));assert np.array_equal(before,rep.center)
    restored=Representation.restore(json.loads(json.dumps(rep.state(),default=lambda x:x.tolist())))
    assert np.allclose(rep.transform(train),restored.transform(train))

def test_drift_alerts_and_missingness(data):
    ref=data.MntWines.to_numpy(float)
    assert drift(ref,ref)["psi"]==pytest.approx(0)
    assert drift(ref,ref*100)["psi"]>.2
    current=ref.copy();current[::2]=np.nan
    assert drift(ref,current)["missing_delta"]>.4

def test_calibrators_never_generate_invalid_probabilities():
    rng=np.random.default_rng(17);p=rng.uniform(0,1,200);y=rng.binomial(1,p)
    for method in ["none","platt","isotonic","beta"]:
        cal=Calibrator(method).fit(p,y);restored=Calibrator.restore(json.loads(json.dumps(cal.state(),default=lambda x:x.tolist())))
        result=restored.predict(p)
        assert np.allclose(cal.predict(p),result)
        assert np.isfinite(result).all() and ((result>=0)&(result<=1)).all()

def test_constraints_and_zero_budget():
    p=np.array([.9,.8,.4,.2]);keys=np.array(["a","b","c","d"])
    result=optimize(p,keys,Scenario(budget_fraction=.5,total_budget=3,contact_cost=2))
    assert result["contacts"]<=2 and result["contact_spend"]<=3
    assert result["selected_indices"]==[0]
    assert optimize(p,keys,Scenario(total_budget=0))["contacts"]==0
    assert len(optimize(p,keys,Scenario(budget_fraction=.01))["selected_indices"])==0

@pytest.fixture(scope="session")
def release():
    if not (RUN/"evaluation_complete.json").exists():pytest.skip("Real-data release artifacts have not been generated")
    return read(RUN/"registry.json")

def test_saved_holdout_metrics_recompute(release):
    report=pd.read_csv(HANDOFF/"RESPONSE_MODEL_RESULTS.csv")
    for row in report.to_dict("records"):
        pred=pd.read_csv(RUN/"predictions"/(row["name"]+".csv"));computed=metrics(pred.y,pred.p)
        for key in ["roc_auc","average_precision","pr_auc_trapezoid","brier","log_loss","mcc","macro_f1","weighted_f1","precision","recall","balanced_accuracy","ece_10_equal_width"]:
            assert computed[key]==pytest.approx(row[key],abs=1e-10)

def test_real_model_reconstruction(release,data):
    test=data[data.partition=="holdout"].sort_values("row_key")
    entries=read(RUN/"serialization_results.json")
    for name,entry in release["models"].items():
        status=next(r for r in entries if r["model"]==name)
        if status["status"]!="passed":continue
        model=PortableSystem(RUN/entry["directory"],entry["system_sha256"])
        saved=pd.read_csv(RUN/"predictions"/(name+".csv")).sort_values("row_key")
        assert np.allclose(model.predict(test),saved.p,atol=1e-5),name

def test_corrupted_artifact_is_rejected(release,tmp_path):
    entry=release["models"][release["primary_model"]]
    source=RUN/entry["directory"];destination=tmp_path/"model";shutil.copytree(source,destination)
    (destination/"system.json").write_text('{"malicious":true}')
    with pytest.raises(ValueError,match="checksum"):PortableSystem(destination,entry["system_sha256"])

@pytest.fixture(scope="session")
def client(release):
    from customeriq.api import app
    with TestClient(app) as c:yield c

@pytest.fixture
def sample(data):
    return data[BEHAVIOR+DEMOGRAPHIC].iloc[:3].astype(object).where(pd.notnull(data[BEHAVIOR+DEMOGRAPHIC].iloc[:3]),None).to_dict("records")

def test_health_and_evidence_endpoints(client):
    assert client.get('/health').json()["status"]=="ready"
    for endpoint in ['/','/docs','/openapi.json','/assets/app.js','/assets/style.css','/api/overview','/api/research/models','/api/monitoring','/api/explainability','/api/customers','/api/template.csv']:
        assert client.get(endpoint).status_code==200,endpoint
    assert client.get('/assets/secrets').status_code==404
    assert client.get('/api/research/unknown').status_code==404
    assert client.get('/api/customers?limit=9999').status_code==422

def test_single_batch_and_concurrent_scoring(client,sample):
    expected=client.post('/api/score',json={"customers":sample}).json()["predictions"]
    assert len(expected)==3
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        responses=list(pool.map(lambda _:client.post('/api/score',json={"customers":sample}),range(12)))
    for response in responses:
        assert response.status_code==200
        assert response.json()["predictions"]==expected
    content=pd.DataFrame(sample).to_csv(index=False).encode()
    batch=client.post('/api/batch',files={"file":('customers.csv',content,'text/csv')})
    assert batch.status_code==200
    assert batch.json()["predictions"]==expected

def test_invalid_inputs_and_uploads(client,sample):
    assert client.post('/api/score',json={"customers":[]}).status_code==422
    assert client.post('/api/score',json={"customers":[{"Income":20}]}).status_code==422
    row=sample[0].copy();row['Response']=1
    assert client.post('/api/score',json={"customers":[row]}).status_code==422
    row=sample[0].copy();row['MntWines']=-1
    assert client.post('/api/score',json={"customers":[row]}).status_code==422
    row=sample[0].copy();row['MntWines']=True
    assert client.post('/api/score',json={"customers":[row]}).status_code==422
    assert client.post('/api/score',json={"customers":sample*668}).status_code==422
    assert client.post('/api/batch',files={"file":('evil.pkl',b'not a model','application/octet-stream')}).status_code==422
    assert client.post('/api/batch',files={"file":('evil.csv',b'\xff\xfe','text/csv')}).status_code==422
    assert client.post('/api/batch',files={"file":('big.csv',b'a'*2_000_001,'text/csv')}).status_code==413
    assert client.post('/api/batch',files={"file":('large.csv',pd.DataFrame(sample*668).to_csv(index=False).encode(),'text/csv')}).status_code==422

def test_targeting_and_export(client):
    result=client.post('/api/targeting',json={"budget_fraction":.2,"contact_cost":2,"response_value":25,"total_budget":40})
    assert result.status_code==200
    assert result.json()["contact_spend"]<=40
    assert all('customer_key' in r for r in result.json()["recommendations"])
    assert client.post('/api/targeting/export',json={"budget_fraction":.1}).status_code==200
    assert client.post('/api/targeting',json={"budget_fraction":-1}).status_code==422

def test_customer_explanation_and_drift(client,sample):
    rows=client.get('/api/customers?limit=2').json();key=rows[0]["customer_key"]
    r=client.get('/api/customer/'+key)
    assert r.status_code==200 and len(r.json()["local_sensitivity"])==4
    assert client.get('/api/customer/invalid').status_code==422
    assert client.post('/api/drift',json={"customers":sample}).status_code==200

def test_graceful_artifact_failure(client):
    from customeriq.api import state
    state["ready"]=False
    try:
        assert client.get('/health').json()["status"]=="unavailable"
        assert client.get('/api/overview').status_code==503
    finally:state["ready"]=True

import hashlib
import itertools
import json
import secrets
import concurrent.futures
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from customeriq.followup.common import OUT,DOC,verify_preservation
from customeriq.followup.decision import exact,greedy
from customeriq.security import Security,TokenBuckets
from customeriq.io import sha,read,dump
from customeriq.config import HANDOFF,RUN

def secure_env(monkeypatch,tmp_path,limit=120):
    tokens={role:secrets.token_urlsafe(40) for role in ['reader','analyst','admin']}
    monkeypatch.setenv('CUSTOMERIQ_MODE','production')
    monkeypatch.setenv('CUSTOMERIQ_PRINCIPALS',json.dumps([{'id':role,'role':role,'token_sha256':hashlib.sha256(token.encode()).hexdigest()} for role,token in tokens.items()]))
    monkeypatch.setenv('CUSTOMERIQ_AUDIT_LOG',str(tmp_path/'events.audit.jsonl'))
    monkeypatch.setenv('CUSTOMERIQ_MANIFEST_SHA256',sha(HANDOFF/'ARTIFACT_MANIFEST.json'))
    monkeypatch.setenv('CUSTOMERIQ_RATE_LIMIT',str(limit))
    return tokens

def test_original_evidence_preserved():assert verify_preservation()['status']=='passed'

def test_exact_solver_matches_exhaustive_and_constraints():
    rng=np.random.default_rng(71)
    for _ in range(12):
        p=rng.uniform(0,1,9);cost=rng.integers(0,9,9);budget=15;cap=4;value=13
        chosen=exact(p,cost,value,budget,cap)
        feasible=[s for n in range(cap+1) for s in itertools.combinations(range(9),n) if sum(cost[list(s)])<=budget]
        objective=lambda s:float(np.sum(p[list(s)]*value-cost[list(s)]))
        best=max(objective(s) for s in feasible)
        assert objective(chosen)==pytest.approx(best,abs=1e-8)
        assert objective(greedy(p,cost,value,budget,cap))<=best+1e-8
        assert len(chosen)<=cap and cost[chosen].sum()<=budget
    with pytest.raises(ValueError):exact(np.ones(101),np.ones(101,dtype=int),100,100,10)

def test_production_fails_without_credentials(monkeypatch,tmp_path):
    monkeypatch.setenv('CUSTOMERIQ_MODE','production');monkeypatch.delenv('CUSTOMERIQ_PRINCIPALS',raising=False)
    with pytest.raises(ValueError,match='requires'):Security()

def test_rbac_https_hosts_and_audit(monkeypatch,tmp_path):
    from customeriq.api import app
    tokens=secure_env(monkeypatch,tmp_path)
    hdr=lambda role:{'Authorization':'Bearer '+tokens[role]}
    with TestClient(app,base_url='https://testserver') as client:
        assert client.get('/api/overview').status_code==401
        assert client.get('/api/overview',headers={'Authorization':'Bearer invalid','X-Forwarded-For':'trusted-admin'}).status_code==401
        assert client.get('/api/overview',headers=hdr('reader')).status_code==200
        assert client.get('/api/customers',headers=hdr('reader')).status_code==403
        assert client.get('/api/explainability',headers=hdr('reader')).status_code==403
        assert client.post('/api/targeting',headers=hdr('reader'),json={}).status_code==403
        assert client.get('/api/admin/security-status',headers=hdr('analyst')).status_code==403
        assert client.get('/api/admin/security-status',headers=hdr('admin')).status_code==200
        assert client.get('/openapi.json').json()['components']['securitySchemes']['BearerAuth']['scheme']=='bearer'
        assert client.get('/api/session',headers=hdr('analyst')).json()['role']=='analyst'
        assert client.get('/api/overview',headers={**hdr('admin'),'Host':'malicious.example'}).status_code==400
        assert client.get('http://testserver/api/overview',headers=hdr('admin')).status_code==400
        # Credential material is never written to the audit stream.
        text=(tmp_path/'events.audit.jsonl').read_text()
        assert all(t not in text for t in tokens.values())
        assert 'previous_hash' in text
    Security() # verify persisted audit chain on restart
    audit=tmp_path/'events.audit.jsonl';audit.write_text(audit.read_text().replace('authentication_denied','tampered',1))
    with pytest.raises(ValueError,match='chain'):Security()

def test_role_scoped_concurrency_limits_and_malicious_uploads(monkeypatch,tmp_path):
    from customeriq.api import app
    tokens=secure_env(monkeypatch,tmp_path);headers={'Authorization':'Bearer '+tokens['analyst']}
    with TestClient(app,base_url='https://testserver') as client:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            responses=list(pool.map(lambda _:client.get('/api/session',headers=headers),range(12)))
        assert all(r.status_code==200 for r in responses)
        for content in [b'MntWines,MntWines\n1,2',b'MntWines\x00Response\n1',b'"unterminated',b'../../model.pkl\nmalicious']:
            assert client.post('/api/batch',headers=headers,files={'file':('payload.csv',content,'text/csv')}).status_code==422
        assert client.post('/api/batch',headers=headers,files={'file':('../../artifact.pkl',b'payload','application/octet-stream')}).status_code==422
        assert client.post('/api/score',headers={**headers,'Content-Length':'-1'},json={'customers':[]}).status_code==400
        assert client.post('/api/score',headers=headers,content=b'x'*2_000_001).status_code==413
    monkeypatch.setenv('CUSTOMERIQ_RATE_LIMIT','2')
    with TestClient(app,base_url='https://testserver') as client:
        assert client.get('/api/session',headers=headers).status_code==200
        assert client.get('/api/session',headers=headers).status_code==200
        r=client.get('/api/session',headers=headers);assert r.status_code==429 and r.headers['Retry-After']=='60'

def test_untrusted_manifest_and_configuration_rejected(monkeypatch,tmp_path):
    secure_env(monkeypatch,tmp_path);monkeypatch.setenv('CUSTOMERIQ_MANIFEST_SHA256','0'*64)
    with pytest.raises(ValueError,match='manifest'):Security()
    monkeypatch.setenv('CUSTOMERIQ_MODE','unrecognized')
    with pytest.raises(ValueError):Security()

def test_realmlp_safe_graph_parity_and_rejection(tmp_path):
    import shutil
    from customeriq.realmlp_graph import RealMLPGraph
    result=read(DOC/'REALMLP_RECONSTRUCTION.json');source=OUT/'models'/'RealMLP_v1_reconstructed'
    graph=RealMLPGraph(source,result['graph_sha256']);assert result['status']=='passed'
    assert max(r['max_abs_error'] for r in result['cases'])<1e-5
    from customeriq.data import audit_and_split
    from customeriq.representation import Representation
    data=audit_and_split();test=data[data.partition=='holdout']
    representation=Representation.restore(read(source/'representation.json'))
    saved=pd.read_csv(RUN/'predictions/RealMLP.csv').set_index('row_key').loc[test.row_key].p.to_numpy()
    assert np.max(np.abs(graph.predict_proba(representation.transform(test))[:,1]-saved))<1e-5
    destination=tmp_path/'graph';shutil.copytree(source,destination)
    spec=read(destination/'graph.json');spec['graph']['op']='exec';dump(destination/'graph.json',spec)
    with pytest.raises(ValueError,match='operator'):RealMLPGraph(destination,sha(destination/'graph.json'))
    spec['graph']['op']='SequentialLayer';spec['weights']='../../malicious';dump(destination/'graph.json',spec)
    with pytest.raises(ValueError,match='path'):RealMLPGraph(destination,sha(destination/'graph.json'))
    with pytest.raises(ValueError):RealMLPGraph(source,'0'*64)

def test_every_followup_partition_groups_profiles():
    for path in [OUT/'sensitivity_partitions.csv',OUT/'bank_splits.csv',OUT/'coil_splits.csv']:
        if not path.exists():continue
        frame=pd.read_csv(path,dtype=str)
        assert frame.groupby('group_key').partition.nunique().max()==1

def test_followup_evidence_endpoint_exposes_aggregates_only():
    from customeriq.api import app
    with TestClient(app) as client:
        result=client.get('/api/followup');assert result.status_code==200
        body=result.json();assert 'cross_dataset' in body and 'scope' in body
        assert 'ticdata2000' not in result.text and 'credential' not in result.text

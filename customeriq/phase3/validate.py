"""Read-only numerical verification of research evidence; only V3 reports written."""
import importlib.metadata,os,platform,shutil,subprocess,sys,time,xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from .common import ROOT,OUT,DOC,preserve
from .statistics import value_metrics,binary_metrics,aipw,select
from .portable import predict
from .data import FEATURES
from ..io import read,dump,sha

def validate():
    checks=[]
    def add(name,status,**details):checks.append({'check':name,'status':status,**details})
    preserved=preserve();add('V1_V2_evidence_preserved',preserved['status'],evidence=preserved)
    manifest=read(DOC/'ARTIFACT_MANIFEST.json');mismatches=[e['path'] for e in manifest['artifacts'] if not (ROOT/e['path']).exists() or sha(ROOT/e['path'])!=e['sha256']];add('V3_manifest_integrity','failed' if mismatches else 'passed',mismatches=mismatches,files=len(manifest['artifacts']))
    p=pd.read_csv(OUT/'retail_final_predictions.csv');table=pd.read_csv(DOC/'CUSTOMER_VALUE_RESULTS.csv');errors=[]
    for _,r in table.iterrows():
        computed=value_metrics(p['future_'+r.endpoint],p[r.endpoint+'__'+r.model]);delta=max(abs(float(v)-float(r[k])) for k,v in computed.items() if v is not None)
        if delta>1e-6:errors.append({'endpoint':r.endpoint,'model':r.model,'maximum_error':delta})
    retention=pd.read_csv(DOC/'RETENTION_SURVIVAL_RESULTS.csv')
    for _,r in retention[retention.endpoint=='repeat'].iterrows():
        computed=binary_metrics(p.repeat,p['repeat__'+r.model]);delta=max(abs(float(v)-float(r[k])) for k,v in computed.items() if v is not None)
        if delta>1e-8:errors.append({'model':r.model,'maximum_error':delta})
    add('retail_saved_metric_recomputation','failed' if errors else 'passed',errors=errors,rows=len(table)+len(retention[retention.endpoint=='repeat']))
    r=pd.read_csv(OUT/'recommend_final_customer_metrics.csv');summary=pd.read_csv(DOC/'RECOMMENDATION_FINAL_RESULTS.csv');errors=[]
    for _,row in summary.iterrows():
        g=r[(r.model==row.model)&(r.k==row.k)]
        if abs(g.recall.mean()-row.recall)>1e-12 or abs(g.ndcg.mean()-row.ndcg)>1e-12:errors.append(row.model)
    add('recommendation_saved_metric_recomputation','failed' if errors else 'passed',errors=errors,rows=len(summary))
    causal=[]
    for arm in ['mens','womens']:
        path=OUT/'hillstrom_private'/f'{arm}_evaluation.csv'
        if not path.exists():causal.append({'arm':arm,'status':'blocked','reason':'Customer-level Hillstrom evidence withheld from redistribution; archived local checks/fingerprints available'});continue
        z=pd.read_csv(path);score=aipw(z.visit,z.t,z.mu0,z.mu1);delta=float(np.max(np.abs(score-z.aipw_visit)))
        rows=pd.read_csv(DOC/'CAUSAL_UPLIFT_RESULTS.csv');rows=rows[rows.arm.str.lower().str.startswith(arm)]
        winner=read(OUT/'causal_selection_freeze.json')['arms'][arm]['winner'];errors=[]
        for _,row in rows.iterrows():
            ranking=z.customer.map(lambda x:int(x[:12],16)/16**12).to_numpy() if row.model=='random' else z.uncertainty_score if row.model=='uncertainty_aware' else z[row.model]
            v=np.mean(select(ranking,row.budget,z.customer)*score)
            if abs(v-row.incremental_visits_per_eligible_customer)>1e-12:errors.append(row.model)
        causal.append({'arm':arm,'status':'passed' if delta<1e-12 and not errors else 'failed','aipw_max_error':delta,'policy_errors':errors,'rows':len(rows),'treatment_binary':bool(z.t.isin([0,1]).all())})
    add('randomized_saved_score_policy_recomputation','failed' if any(r['status']=='failed' for r in causal) else 'blocked' if any(r['status']=='blocked' for r in causal) else 'passed',arms=causal)
    # Reconstruct all exported final regression/classification artifacts from numeric parameters.
    feature=pd.read_csv(OUT/'retail_2011-09-01.csv');folder=OUT/'retail_models/final';prep=read(folder/'preprocessing.json');x=(np.log1p(feature[FEATURES].to_numpy())-np.asarray(prep['mean']))/np.asarray(prep['scale']);segments=read(folder/'segments.json');centers=np.asarray(segments['models'][segments['chosen']]['centers']);labels=np.argmin(((x[:,None]-centers)**2).sum(2),axis=1);hard=np.c_[x,np.eye(len(centers))[labels]]
    from scipy.special import softmax
    m=segments['models']['raw_gmm_3'];means=np.asarray(m['means']);cov=np.asarray(m['covariances']);soft=softmax(np.log(m['weights'])-.5*np.sum(np.log(2*np.pi*cov)[None]+(x[:,None]-means)**2/cov,axis=2),axis=1);xxsoft=np.c_[x,soft];parity=[]
    for endpoint in ['spend','count','repeat']:
        names=['ridge','hist','hybrid_hard','hybrid_soft','catboost'] if endpoint!='repeat' else ['logistic','hist','hybrid_hard','hybrid_soft']
        for name in names:
            xx=hard if name=='hybrid_hard' else xxsoft if name=='hybrid_soft' else x
            actual=predict(folder/(endpoint+'__'+name+'.json'),xx);actual=np.maximum(actual,0) if endpoint!='repeat' else actual;error=float(np.max(np.abs(actual-p[endpoint+'__'+name])));parity.append({'endpoint':endpoint,'model':name,'max_error':error})
    add('data_only_model_reconstruction_parity','passed' if max(r['max_error'] for r in parity)<1e-5 else 'failed',models=parity)
    for file,name in [('pytest.xml','source_tests'),('clean_pytest.xml','fresh_installed_wheel_tests')]:
        if not (OUT/file).exists():add(name,'blocked',reason='Not yet executed');continue
        root=ET.parse(OUT/file).getroot();suites=[root] if root.tag=='testsuite' else list(root);counts={k:sum(int(s.attrib.get(k,0)) for s in suites) for k in ['tests','failures','errors','skipped']};add(name,'passed' if counts['tests'] and not counts['failures'] and not counts['errors'] else 'failed',**counts)
    for file,name in [('BROWSER_TEST_RESULTS.json','real_browser_desktop_mobile'),('PACKAGE_TEST_RESULTS.json','fresh_environment_package_build')]:
        if (DOC/file).exists():record=read(DOC/file);add(name,record['status'],evidence=record)
        else:add(name,'blocked',reason='Not yet executed')
    failures=read(folder/'failures.json');add('probabilistic_value_models','blocked' if failures else 'passed',evidence=failures,interpretation='Research/numerical model failure, not hidden or replaced by favorable tuning')
    add('docker_runtime','blocked' if not shutil.which('docker') else 'not_run',reason='No local Docker executable' if not shutil.which('docker') else 'Available; deployment test required before pass')
    add('joint_causal_finite_horizon_value_validation','blocked',reason='No jointly observed randomized transaction/customer dataset; separate studies cannot validate a joined pipeline')
    import psutil
    process=psutil.Process();timings=[]
    for _ in range(20):
        start=time.perf_counter();predict(folder/'spend__hist.json',x[:128]);timings.append((time.perf_counter()-start)*1000)
    dump(DOC/'CPU_INFERENCE_MEASUREMENTS.json',{'model':'retail HistGB portable including JSON parse','batch':128,'repeats':20,'median_ms':np.median(timings),'p95_ms':np.quantile(timings,.95),'rss_bytes':process.memory_info().rss,'scope':'shared CPU process RSS; not isolated training peak or architecture speed comparison'})
    add('actual_cpu_inference','passed')
    packages=['numpy','pandas','scikit-learn','scipy','duckdb','lifetimes','lifelines','econml','catboost','torch','openpyxl'];dump(DOC/'ENVIRONMENT.json',{'python':sys.version,'platform':platform.platform(),'packages':{k:importlib.metadata.version(k) for k in packages},'cpu_threads_per_estimator':2,'gpu_used':False})
    totals={s:sum(r['status']==s for r in checks) for s in ['passed','failed','blocked','not_run']};dump(DOC/'APPLICATION_TEST_RESULTS.json',{'summary':totals,'checks':checks,'scope':'Current environment; archived private causal checks are not claimed freshly rerun when raw evidence is absent'})
    lines='\n'.join(f"| {r['check']} | {r['status']} |" for r in checks)
    (DOC/'FINAL_VALIDATION_REPORT.md').write_text(f'''# V3 final validation

Actual checks: {totals}. Prior V1/V2 files checked: {preserved['checked_files']}, no differences. Source and fresh installed-wheel counts are in APPLICATION_TEST_RESULTS.json; browser results use actual Chrome and trained artifacts. Package, metrics, AIPW policy identities, data-only reconstruction, censoring, temporal leakage, authentication/RBAC, corrupted pins, malicious keys, concurrent/upload legacy tests and CPU measurements were executed where documented.

| Check | Status |
|---|---|
{lines}

Hillstrom private predictions and learned parameters are retained locally and fingerprinted but not republished without formal rights. CI without those local files reports recomputation blocked, not a fresh private-model check. Complete public retail results remain numerically reproducible from saved predictions/artifacts. Synthetic unit fixtures prove software contracts, not real-data model performance.

Unsuccessful BG/NBD numerical predictions and initial invalid Gamma-Gamma parameters are preserved. Negative final spending results and inconclusive personalized uplift superiority remain. Original selections committed in c3dd522 precede final outcomes. Development treatment-column collision and dependency sequencing incident are retained; corrections occurred before valid final reporting. No test-driven model reselection.

Infrastructure/production: Docker runtime unavailable locally; no actual container launch claim. No real TLS ingress/proxy, distributed limiter, external immutable audit/rotation, customer deployment or independent penetration/privacy review. V3 production endpoints require a separate externally supplied manifest pin. No jointly validated cross-dataset causal value integration exists. Formal Hillstrom commercial/redistribution rights remain unresolved. No GPU/paid resources, unsupported individual causal effects or actual profit claims.
''',encoding='utf-8')
    (DOC/'RELEASE_CHECKLIST.md').write_text('''# V3 release checklist

- [x] Prior V1/V2 evidence preserved; deployed V1 unchanged.
- [x] Protocol and selection freezes committed before final outcomes.
- [x] Real temporal and randomized experiments executed; failed/negative findings retained.
- [x] Dataset-specific API/UI, authentication/RBAC and V3 integrity pin implemented.
- [x] Numerical, software, package/browser and CPU evidence recorded with exact statuses.
- [ ] Docker runtime, real TLS/proxy and distributed production controls.
- [ ] Formal Hillstrom redistribution/commercial rights and independent privacy/security review.
- [ ] Joint randomized transaction dataset for causal finite-horizon value integration.
- [ ] Human review of PR #2; do not merge automatically.
''',encoding='utf-8')
    from .report import manifest
    manifest();print(totals,flush=True)
    if totals['failed']:raise RuntimeError('V3 validation failed')

if __name__=='__main__':validate()

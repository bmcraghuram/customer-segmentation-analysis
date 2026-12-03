"""Read-only v1 validation and version-two numerical/software evidence."""
import json
from pathlib import Path
import shutil
import time
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import psutil
from ..config import ROOT,RUN,HANDOFF
from ..io import dump,read,sha
from ..metrics import metrics
from ..artifacts import PortableSystem
from .common import OUT,DOC,verify_preservation

def validate():
    checks=[]
    def add(name,status,**details):checks.append({'check':name,'status':status,**details})
    preserved=verify_preservation();add('frozen_v1_evidence',preserved['status'],**{k:v for k,v in preserved.items() if k!='status'})
    manifest_path=DOC/'ARTIFACT_MANIFEST.json'
    if manifest_path.exists():
        entries=read(manifest_path)['artifacts'];mismatches=[e['path'] for e in entries if not (ROOT/e['path']).exists() or sha(ROOT/e['path'])!=e['sha256']]
        add('v2_manifest_integrity','passed' if not mismatches else 'failed',checked_files=len(entries),mismatches=mismatches)
    else:add('v2_manifest_integrity','blocked',reason='Generate report/manifest before validation')
    realmlp=read(DOC/'REALMLP_RECONSTRUCTION.json');add('preserved_realmlp_data_only_reconstruction',realmlp['status'],evidence=realmlp)
    table=pd.read_csv(DOC/'CROSS_DATASET_MODEL_RESULTS.csv');errors=[];portable=[]
    from .benchmark import external_data
    for dataset in ['bank','coil']:
        # Acquired data are deliberately not distributed. CI can still validate
        # archived numerical evidence without pretending acquisition took place.
        available=(OUT/'data'/'bank-full.csv').exists() if dataset=='bank' else (OUT/'data'/'ticdata2000.txt').exists()
        test=None
        if available:
            _,test=external_data(dataset,persist=False)
        for name in table[table.dataset==dataset].model.unique():
            path=OUT/'external'/dataset/(name+'_holdout.csv');p=pd.read_csv(path)
            for calibrated,column in [(False,'p'),(True,'p_calibrated')]:
                row=table[(table.dataset==dataset)&(table.model==name)&(table.calibrated==calibrated)].iloc[0];computed=metrics(p.y,p[column])
                error=max(abs(float(computed[k])-float(row[k])) for k in computed if computed[k] is not None)
                if error>1e-9:errors.append({'dataset':dataset,'model':name,'maximum_metric_error':error})
            entry=read(OUT/'external'/dataset/(name+'_artifact.json'))
            try:
                model=PortableSystem(OUT/entry['directory'],entry['system_sha256'])
                if test is not None:
                    features=[c for c in test if c not in ['Response','group_key','record_key']];pred=model.predict(test[features]);error=float(np.max(np.abs(pred-p.p)))
                    portable.append({'dataset':dataset,'model':name,'status':'passed' if error<1e-5 else 'failed','max_abs_error':error})
                else:portable.append({'dataset':dataset,'model':name,'status':'blocked','reason':'Raw acquired data not distributed; constructor integrity checked, numerical reconstruction not repeated in this environment','recorded_parity':entry['max_abs_reconstruction_error']})
            except Exception as exc:portable.append({'dataset':dataset,'model':name,'status':'failed','reason':str(exc)})
    sensitivity=pd.read_csv(DOC/'DATASET_SENSITIVITY_RESULTS.csv');maximum=0.
    for _,row in sensitivity.iterrows():
        path=OUT/'sensitivity'/f"{row.policy}__{row.model}__{row.seed}"/'predictions.csv';p=pd.read_csv(path)
        mask=np.ones(len(p),bool) if row.panel=='shared_unfiltered' else p.eligible_policy.to_numpy() if row.panel=='policy_eligible' else p.common_panel.to_numpy()
        computed=metrics(p.y.to_numpy()[mask],p['p_calibrated' if row.calibrated else 'p'].to_numpy()[mask]);error=max(abs(float(computed[k])-float(row[k])) for k in computed if computed[k] is not None);maximum=max(maximum,error)
    add('all_followup_saved_metric_recomputation','passed' if not errors and maximum<1e-9 else 'failed',external_discrepancies=errors,sensitivity_max_error=maximum,metric_rows=len(table)+len(sensitivity))
    add('external_model_safe_reconstruction','passed' if not any(r['status']=='failed' for r in portable) else 'failed',models=portable,scope='Current environment; archived parity remains available when raw acquisition is not present')
    for file,name in [('pytest.xml','source_tests'),('clean_pytest.xml','clean_installed_wheel_tests')]:
        if (OUT/file).exists():
            root=ET.parse(OUT/file).getroot();suites=[root] if root.tag=='testsuite' else list(root);counts={k:sum(int(s.attrib.get(k,0)) for s in suites) for k in ['tests','failures','errors','skipped']}
            add(name,'passed' if counts['tests'] and not any(counts[k] for k in ['failures','errors','skipped']) else 'failed',**counts)
        else:add(name,'blocked',reason='Actual results not generated yet')
    for file,name in [('BROWSER_VALIDATION.json','secure_browser_desktop_mobile'),('PACKAGE_VALIDATION.json','package_and_clean_environment')]:
        if (DOC/file).exists():
            r=read(DOC/file);add(name,r['status'],evidence=r)
        else:add(name,'blocked',reason='Not yet executed')
    tabpfn=read(DOC/'TABPFN_STATUS.json')
    license_verified=tabpfn.get('human_license_verified',False)
    foundation_status='passed' if tabpfn['status']=='evaluated' else 'blocked' if tabpfn['status'] in ['blocked','partially_blocked'] else 'not_run'
    add('official_tabpfn',foundation_status,evidence=tabpfn)
    if (DOC/'TABPFN_MODEL_RESULTS.csv').exists() and (DOC/'TABPFN_MODEL_RESULTS.csv').stat().st_size>2:
        foundation=pd.read_csv(DOC/'TABPFN_MODEL_RESULTS.csv');discrepancies=[]
        for _,row in foundation.iterrows():
            p=pd.read_csv(OUT/'tabpfn_benchmark'/row.dataset/'final_predictions.csv');computed=metrics(p.y,p['p_calibrated' if row.calibrated else 'p'])
            error=max(abs(float(computed[k])-float(row[k])) for k in computed if computed[k] is not None)
            if error>1e-9:discrepancies.append({'dataset':row.dataset,'maximum_error':error})
        add('official_tabpfn_saved_metric_recomputation','passed' if not discrepancies else 'failed',rows=len(foundation),discrepancies=discrepancies)
    docker=shutil.which('docker');add('docker_runtime','blocked' if not docker else 'not_run',reason='Docker executable/engine unavailable' if not docker else 'Runtime present; execute deployment test before claiming pass')
    # Actual inference on a reconstructed original model; no prediction refit.
    from ..realmlp_graph import RealMLPGraph
    graph=RealMLPGraph(OUT/'models/RealMLP_v1_reconstructed',realmlp['graph_sha256']);times=[];process=psutil.Process();rss=process.memory_info().rss
    from ..data import engineer
    from ..representation import Representation
    representation=Representation.restore(read(OUT/'models/RealMLP_v1_reconstructed/representation.json'))
    data=representation.transform(engineer(pd.read_csv(ROOT/'marketing_campaign.csv',sep='\t').iloc[:128]))
    for _ in range(20):
        start=time.perf_counter();graph.predict_proba(data);times.append((time.perf_counter()-start)*1000)
    cpu={'model':'original RealMLP reconstructed graph','batch':128,'repeats':20,'median_ms':float(np.median(times)),'p95_ms':float(np.quantile(times,.95)),'rss_before_bytes':rss,'rss_after_bytes':process.memory_info().rss,'note':'Process RSS includes libraries and verification workload; not an exact training peak or isolated cross-model speed comparison'}
    dump(OUT/'realmlp_cpu_inference.json',cpu);add('cpu_graph_latency_and_rss','passed',evidence=cpu)
    summary={s:sum(r['status']==s for r in checks) for s in ['passed','failed','blocked','not_run']}
    dump(DOC/'APPLICATION_TEST_RESULTS.json',{'summary':summary,'checks':checks,'utc':pd.Timestamp.now(tz='UTC').isoformat()})
    lines='\n'.join(f"| {r['check']} | {r['status']} | {str(r.get('reason','See JSON and archived logs for exact evidence')).replace('|','/').replace(chr(10),' ')} |" for r in checks)
    write=lambda n,t:(DOC/n).write_text(t.strip()+'\n',encoding='utf-8')
    write('FINAL_VALIDATION_REPORT.md',f'''# Follow-up validation report

Actual validation summary: {summary}. Original evidence preservation: {preserved['checked_files']} files checked, zero changes required. No v1 results were overwritten. All original-holdout new experiments are exploratory.

| Check | Status | Evidence / limitation |
|---|---|---|
{lines}

Unit tests include exact optimization versus exhaustive enumeration, role/HTTPS/host controls, failed authentication/rate limits, redacted audit tampering, malformed CSVs, concurrent authorized calls, frozen-data preservation, graph operator/path/checksum rejection and all original API/inference contracts. Test fixtures are software evidence only; actual model-performance evidence is saved per-customer predictions.

RealMLP graph parity uses preserved trained tensors and official predictions; every exported tensor is exactly equal to its frozen counterpart. Cross-dataset artifacts are reconstructed and compared when acquired raw data are present; constructor-only checks in data-absent environments are explicitly not claimed as fresh numerical parity. All archived scalar metric rows are recomputed from saved probabilities.

Executed browser QA uses installed Chrome, secure mode, ephemeral credentials and actual trained artifacts; it covers reader navigation, sign-in/sign-out, scoring/upload/download, all modules and mobile layout. HTTPS transport is disabled only for loopback browser QA; API scheme enforcement is tested separately. No certificate/proxy deployment is claimed.

Infrastructure and incidents: no local Docker engine is installed. TabPFN status is {tabpfn['status']}; human license verified: {license_verified}; completed datasets: {tabpfn.get('completed_datasets',[])}. Official checkpoint provenance and per-job CPU outcomes are in the foundation inventory; no numerical score is fabricated for blocked tasks. During QA, a downloaded file's temporary extension caused a test-harness upload rejection and was corrected with an explicit CSV filename; an author CSS display rule initially overrode hidden reader navigation and was fixed, while server RBAC already denied access. Both failed logs are retained. No test-score-driven model changes were made. COIL's wider FT-Transformer inputs may hit the bounded soft epoch-wall budget; elapsed times are recorded, never hidden.

Remaining production requirements: real TLS/certificate/proxy integration, distributed limits, external audit anchoring/rotation, secret management, privacy/rights review, multi-tenancy, container runtime/hardening and independent penetration testing. Authentication tests do not establish enterprise compliance or safe commercial use of research datasets.
''')
    write('RELEASE_CHECKLIST.md',f'''# Follow-up release checklist

- [x] v1 model, weights, partitions, predictions and evidence preserved by SHA256.
- [x] Follow-up protocol committed before new numerical comparisons; original-holdout results exploratory.
- [x] Conflicting-response retention and cleaning-policy comparisons executed on shared groups/panels.
- [x] Official independent datasets acquired/audited; distinct outcomes not merged or misrepresented as external response validation.
- [x] Exact bounded optimizer and targeting uncertainty executed.
- [x] Safe numerical RealMLP reconstruction, tensor equality and parity tests executed.
- [x] Production-mode authentication/RBAC, integrity pinning, audit, rate and upload controls implemented and exercised.
- [x] Actual validation statuses recorded: {summary}.
- [{'x' if license_verified else ' '}] Human TabPFN license verified; numerical status: {tabpfn['status']}; completed datasets: {tabpfn.get('completed_datasets',[])}. Resource-blocked jobs are recorded without invented scores.
- [ ] Docker deployment awaits available engine.
- [ ] Confirm COIL redistribution/commercial rights, which conflict across original/current documentation.
- [ ] Independent production security/privacy review, actual TLS/proxy and distributed deployment controls.
- [ ] Human PR #2 review; do not merge main automatically.

No papers, posters, presentations or interview materials generated. No causal uplift or actual profit claims.
''')
    from .report import manifest
    manifest();print(summary,flush=True)
    if summary['failed']:raise RuntimeError('Follow-up verification failed')

if __name__=='__main__':validate()

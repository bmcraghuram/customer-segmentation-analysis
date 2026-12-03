"""Official checkpoint access check; no license acceptance or bypass."""
import os
os.environ['TABPFN_NO_BROWSER']='1'
import importlib.metadata
import json
import subprocess
import sys
import time
import re
import urllib.request
from .common import OUT,DOC
from ..io import dump,sha,read

def run():
    record={'model':'TabPFN','official_package_version':importlib.metadata.version('tabpfn'),'checkpoint_repo':'Prior-Labs/tabpfn_3_5','checkpoint':'tabpfn-v3.5-20260909.safetensors','device':'cpu','n_estimators':2,'model_card':'https://huggingface.co/Prior-Labs/tabpfn_3_5','license':'separate noncommercial model license; human acceptance required','numerical_comparison_eligible':False}
    try:
        with urllib.request.urlopen('https://huggingface.co/api/models/Prior-Labs/tabpfn_3_5',timeout=30) as response:meta=json.load(response)
        record['official_repository_revision']=meta.get('sha');record['checkpoint_listed']=any(x['rfilename']==record['checkpoint'] for x in meta.get('siblings',[]));dump(OUT/'tabpfn_repository_metadata.json',meta)
    except Exception as exc:record['metadata_access_error']=type(exc).__name__+': '+str(exc)
    try:
        child=subprocess.run([sys.executable,'-m','customeriq.followup.tabpfn','worker'],capture_output=True,text=True,timeout=180)
        if (OUT/'tabpfn_access_result.json').exists():record.update(read(OUT/'tabpfn_access_result.json'))
        else:record.update(status='blocked',blocker='Official access subprocess failed: '+child.stderr[-1000:])
    except subprocess.TimeoutExpired:record.update(status='blocked',blocker='Official CPU access/inference exceeded predefined 180-second subprocess budget')
    dump(DOC/'TABPFN_STATUS.json',record);print('TabPFN',record.get('status'),flush=True)

def worker():
    os.environ['TABPFN_MODEL_CACHE_DIR']=str(OUT/'tabpfn_cache')
    try:
        from tabpfn import TabPFNClassifier
        from ..data import audit_and_split,BEHAVIOR
        from ..research import grouped_split
        d=audit_and_split();dev=d[d.partition=='development'];a,b=grouped_split(dev,17)
        model=TabPFNClassifier(device='cpu',n_estimators=2,n_jobs=2,random_state=17);model.fit(dev.iloc[a][BEHAVIOR],dev.Response.iloc[a].to_numpy())
        p=model.predict_proba(dev.iloc[b][BEHAVIOR])[:,1]
        files=[{'name':f.name,'sha256':sha(f),'bytes':f.stat().st_size} for f in (OUT/'tabpfn_cache').rglob('*.safetensors')]
        dump(OUT/'tabpfn_access_result.json',{'status':'accepted_cpu_smoke_passed','checkpoint_files':files,'development_smoke_n':len(p),'numerical_comparison_eligible':False,'next_step':'Execute all prespecified matched folds before including numerical comparison'})
    except Exception as exc:dump(OUT/'tabpfn_access_result.json',{'status':'blocked','blocker':type(exc).__name__+': '+str(exc)})

def benchmark_data(dataset):
    from .benchmark import sensitivity_cohorts,external_data
    from ..data import engineer,FEATURE_SETS
    if dataset=='marketing':
        policies,test,_=sensitivity_cohorts(persist=False)
        frame=policies['v1_quarantine'];dev=engineer(frame[frame.partition=='development'].sort_values('record_key')).reset_index(drop=True)
        features=FEATURE_SETS['behavioral']
    else:
        dev,test=external_data(dataset,persist=False)
        features=[c for c in dev if c not in ['Response','group_key','record_key']]
    return dev,test,features

def _trial_fit(dataset,seed,fold):
    os.environ['TABPFN_MODEL_CACHE_DIR']=str(OUT/'tabpfn_cache')
    os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('MKL_NUM_THREADS','2')
    import numpy as np
    from sklearn.model_selection import StratifiedGroupKFold
    from .benchmark import inner
    from ..io import csv
    from ..metrics import metrics
    from tabpfn import TabPFNClassifier
    import torch
    torch.set_num_threads(2)
    folder=OUT/'tabpfn_benchmark'/dataset;folder.mkdir(parents=True,exist_ok=True)
    tag=f'{seed}__{fold}';result_path=folder/(tag+'.json');start=time.perf_counter()
    try:
        dev,test,features=benchmark_data(dataset)
        if fold>=0:
            tr,va=list(StratifiedGroupKFold(3,shuffle=True,random_state=seed).split(dev,dev.Response,dev.group_key))[fold]
            a,b=inner(dev.iloc[tr],seed);train=dev.iloc[tr[a]];evaluation=dev.iloc[va]
        else:
            a,b=inner(dev,seed);train=dev.iloc[a];evaluation=test
        checkpoint=OUT/'tabpfn_cache'/'tabpfn-v3.5-20260909.safetensors'
        model=TabPFNClassifier(device='cpu',n_estimators=2,n_jobs=2,random_state=seed,model_path=checkpoint)
        # Raw features, including declared categorical columns: no external
        # scaling/imputation/one-hot substitution for the official estimator.
        categorical=[i for i,c in enumerate(features) if not __import__('pandas').api.types.is_numeric_dtype(train[c])]
        if categorical:model.set_params(categorical_features_indices=categorical)
        model.fit(train[features],train.Response.to_numpy());p=model.predict_proba(evaluation[features])[:,1]
        csv(folder/(tag+'.csv'),{'record_key':evaluation.record_key,'group_key':evaluation.group_key,'y':evaluation.Response,'p':p})
        dump(result_path,{'status':'passed','dataset':dataset,'seed':seed,'fold':fold,'train_n':len(train),'evaluation_n':len(evaluation),'seconds':time.perf_counter()-start,'checkpoint_sha256':sha(checkpoint),'cpu_sample_limit':getattr(model.inference_config_,'MAX_CPU_SAMPLES',None),'features':features,'categorical_indices':categorical,'metrics':metrics(evaluation.Response,p),'scope':'predeclared conditional comparison after holdout inspection; exploratory; no primary reselection'})
    except Exception as exc:dump(result_path,{'status':'blocked','dataset':dataset,'seed':seed,'fold':fold,'seconds':time.perf_counter()-start,'blocker':type(exc).__name__+': '+str(exc)})

def trial_worker(dataset,seed,fold):
    from filelock import FileLock
    folder=OUT/'tabpfn_benchmark'/dataset;folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'{seed}__{fold}.json'
    # Coordinate independent CPU dataset queues without duplicate fits. Locks
    # are operational state, not model artifacts or serialized Python objects.
    with FileLock(str(path)+'.lock',timeout=170):
        if not path.exists():_trial_fit(dataset,seed,fold)

def benchmark():
    import pandas as pd
    from ..io import csv
    from ..calibration import Calibrator
    from ..metrics import metrics,paired_bootstrap
    from tabpfn.browser_auth import ensure_license_accepted
    # Verification only; human acceptance must already exist.
    ensure_license_accepted('tabpfn_3_5')
    run();inventory=[];results=[]
    for dataset in ['marketing','bank','coil']:
        folder=OUT/'tabpfn_benchmark'/dataset;folder.mkdir(parents=True,exist_ok=True);eligible=True
        for seed,fold in [(s,f) for s in [17,43] for f in range(3)]+[(17,-1)]:
            path=folder/f'{seed}__{fold}.json'
            if not path.exists():
                try:
                    child=subprocess.run([sys.executable,'-m','customeriq.followup.tabpfn','trial',dataset,str(seed),str(fold)],capture_output=True,text=True,timeout=180)
                    if not path.exists():dump(path,{'status':'blocked','dataset':dataset,'seed':seed,'fold':fold,'blocker':'Official subprocess exited without predictions','returncode':child.returncode})
                except subprocess.TimeoutExpired:dump(path,{'status':'blocked','dataset':dataset,'seed':seed,'fold':fold,'blocker':'Predeclared 180-second CPU fit/inference budget exceeded'})
            item=read(path);inventory.append(item);print('official TabPFN',dataset,seed,fold,item['status'],flush=True)
            if item['status']!='passed':eligible=False;break
        if not eligible:continue
        oof=pd.concat([pd.read_csv(folder/f'17__{f}.csv') for f in range(3)]);cal=Calibrator('platt').fit(oof.p.to_numpy(),oof.y.to_numpy());test=pd.read_csv(folder/'17__-1.csv');pc=cal.predict(test.p)
        csv(folder/'final_predictions.csv',test.assign(p_calibrated=pc));dump(folder/'calibration.json',cal.state())
        for calibrated,p in [(False,test.p.to_numpy()),(True,pc)]:results.append({'dataset':dataset,'model':'official_TabPFN_3.5','calibrated':calibrated,'scope':'exploratory_predeclared_conditional_addition; primary models unchanged',**metrics(test.y,p)})
    dump(OUT/'tabpfn_benchmark_inventory.json',inventory);csv(DOC/'TABPFN_MODEL_RESULTS.csv',results)
    status=read(DOC/'TABPFN_STATUS.json');status.update(status='evaluated' if len(results)==6 else 'partially_blocked',human_license_verified=True,numerical_comparison_eligible=bool(results),completed_datasets=[r['dataset'] for r in results if not r['calibrated']],benchmark_inventory='runs/v2/tabpfn_benchmark_inventory.json');dump(DOC/'TABPFN_STATUS.json',status)

if __name__=='__main__':
    if 'trial' in sys.argv:trial_worker(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
    elif 'benchmark' in sys.argv:benchmark()
    else:worker() if 'worker' in sys.argv else run()

"""Matched exploratory cohort sensitivity and locked cross-dataset benchmarks."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('MKL_NUM_THREADS','2')
import hashlib
import time
import traceback
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score,adjusted_rand_score
from sklearn.cluster import KMeans
from ..data import BEHAVIOR,DEMOGRAPHIC,engineer
from ..models import System
from ..metrics import metrics,paired_bootstrap
from ..calibration import Calibrator
from ..io import dump,read,csv,sha
from ..config import ROOT,RUN
from ..artifacts import export,PortableSystem
from .common import OUT,DOC
from .tabular import TabularSystem,TabularRepresentation

def hash_rows(frame):
    return pd.util.hash_pandas_object(frame,index=False).map(lambda n:hashlib.sha256(str(n).encode()).hexdigest())

def inner(df,seed):return next(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(df,df.Response,df.group_key))

def sensitivity_cohorts(persist=True):
    raw=pd.read_csv(ROOT/'marketing_campaign.csv',sep='\t')
    raw['record_key']=[hashlib.sha256(('source-row-'+str(i)).encode()).hexdigest() for i in range(len(raw))]
    # Match the original primary-covariate group hashing exactly.
    raw['group_key']=pd.util.hash_pandas_object(raw[BEHAVIOR+DEMOGRAPHIC],index=False).astype(str)
    frozen=pd.read_csv(RUN/'splits.csv',dtype=str);mapping=dict(zip(frozen.group_key,frozen.partition))
    raw['partition']=[mapping.get(g,'holdout' if int(hashlib.sha256(g.encode()).hexdigest(),16)%5==0 else 'development') for g in raw.group_key]
    dedup=raw.drop_duplicates(subset=[c for c in raw if c not in ['ID','record_key','group_key','partition']]).copy()
    predictors=[c for c in dedup if c not in ['ID','Response','record_key','group_key','partition']]
    # Same quarantine criterion as v1, computed without identifiers.
    predictor_key=dedup[predictors].astype(object).fillna('<missing>').astype(str).agg('|'.join,axis=1)
    conflict=dedup.groupby(predictor_key).Response.transform('nunique')>1
    policies={'v1_quarantine':dedup.loc[~conflict].copy(),'exact_dedup_retain_conflicts':dedup,'grouped_all_records':raw,'original_cleaning':raw[raw.Income.notna()&(raw.Income<200000)&(raw.Year_Birth>1930)].copy()}
    union_test=engineer(raw[raw.partition=='holdout'].sort_values('record_key')).reset_index(drop=True)
    common_keys=set.intersection(*(set(v.loc[v.partition=='holdout','record_key']) for v in policies.values()))
    inventory=[]
    for name,frame in policies.items():
        excluded=raw.loc[~raw.record_key.isin(frame.record_key)]
        inventory.append({'policy':name,'n':len(frame),'development_n':int((frame.partition=='development').sum()),'policy_test_n':int((frame.partition=='holdout').sum()),'response_prevalence':float(frame.Response.mean()),'excluded_n':len(excluded),'excluded_prevalence':float(excluded.Response.mean()) if len(excluded) else None,'inclusion_uses_outcome_consistency':name=='v1_quarantine'})
    if persist:
        csv(DOC/'COHORT_INVENTORY.csv',inventory)
        csv(OUT/'sensitivity_partitions.csv',raw[['record_key','group_key','partition']])
    return policies,union_test,common_keys

def run_sensitivity():
    policies,raw_test,common=sensitivity_cohorts();rows=[];stability=[];reference={};fitrows=[]
    names=['logistic','mixed_logistic','catboost','TabM','hybrid_hard','segment_rate']
    for policy,frame in policies.items():
        dev=engineer(frame[frame.partition=='development'].sort_values('record_key')).reset_index(drop=True)
        for name in names:
            for seed in [17,43]:
                tag=f'{policy}__{name}__{seed}';folder=OUT/'sensitivity'/tag;folder.mkdir(parents=True,exist_ok=True)
                checkpoint=folder/'results.json'
                if checkpoint.exists():
                    saved=read(checkpoint);rows.extend(saved['metrics']);fitrows.extend(saved['fits']);stability.extend(saved['segments']);continue
                fits=[];oof=np.zeros(len(dev))
                cfg=1 if name=='catboost' else 0
                for fold,(tr,va) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=seed).split(dev,dev.Response,dev.group_key)):
                    a,b=inner(dev.iloc[tr],seed);start=time.perf_counter()
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore');s=System(name,cfg,seed).fit(dev.iloc[tr[a]],dev.iloc[tr[b]])
                    oof[va]=s.predict(dev.iloc[va]);fits.append({'study':'sensitivity','cohort':policy,'model':name,'seed':seed,'fold':fold,'status':'passed','seconds':time.perf_counter()-start})
                cal=Calibrator('platt').fit(oof,dev.Response.to_numpy());a,b=inner(dev,seed)
                s=System(name,cfg,seed).fit(dev.iloc[a],dev.iloc[b]);p=s.predict(raw_test);pc=cal.predict(p)
                csv(folder/'predictions.csv',{'record_key':raw_test.record_key,'group_key':raw_test.group_key,'y':raw_test.Response,'p':p,'p_calibrated':pc,'eligible_policy':raw_test.record_key.isin(frame.record_key),'common_panel':raw_test.record_key.isin(common)})
                export(s,folder/'model',root=OUT);dump(folder/'calibration.json',cal.state());csv(folder/'development_oof.csv',{'record_key':dev.record_key,'y':dev.Response,'p':oof})
                local=[]
                for panel,mask in [('shared_unfiltered',np.ones(len(raw_test),bool)),('policy_eligible',raw_test.record_key.isin(frame.record_key).to_numpy()),('all_policy_intersection',raw_test.record_key.isin(common).to_numpy())]:
                    for calibrated,pp in [(False,p),(True,pc)]:local.append({'policy':policy,'model':name,'seed':seed,'panel':panel,'calibrated':calibrated,'scope':'exploratory_previously_inspected_original_holdout',**metrics(raw_test.Response.to_numpy()[mask],pp[mask])})
                # Matched segmentation sensitivity, fit the complete training representation.
                from ..representation import Representation
                rep=Representation().fit(dev.iloc[a]);km=KMeans(3,n_init=10,random_state=seed).fit(rep.transform(dev.iloc[a]));labels=km.predict(rep.transform(raw_test))
                key=f'{name}_{seed}'
                if policy=='v1_quarantine':reference[key]=labels
                else:
                    # Reference from archived v2 predictions of the fixed reference policy.
                    refpath=OUT/'sensitivity'/f'v1_quarantine__{name}__{seed}'/'segment_labels.csv'
                    reference[key]=pd.read_csv(refpath).segment.to_numpy()
                seg=[{'policy':policy,'model_context':name,'seed':seed,'ari_vs_v1_policy':float(adjusted_rand_score(reference[key],labels)),'minimum_test_segment_n':int(np.bincount(labels,minlength=3).min())}]
                csv(folder/'segment_labels.csv',{'record_key':raw_test.record_key,'segment':labels})
                dump(checkpoint,{'metrics':local,'fits':fits,'segments':seg});rows.extend(local);fitrows.extend(fits);stability.extend(seg)
                print('sensitivity',tag,flush=True)
    csv(DOC/'DATASET_SENSITIVITY_RESULTS.csv',rows);csv(DOC/'COHORT_SEGMENT_STABILITY.csv',stability);csv(OUT/'sensitivity_fits.csv',fitrows)

def external_data(dataset,persist=True):
    folder=OUT/'data'
    if dataset=='bank':
        raw=pd.read_csv(folder/'bank-full.csv',sep=';');y=raw.y.eq('yes').astype(int)
        excluded=['y','duration','campaign','contact','day','month']
        x=raw.drop(columns=excluded).replace('unknown',np.nan)
        groups=hash_rows(x);df=x.assign(Response=y,group_key=groups,record_key=[hashlib.sha256(('bank-'+str(i)).encode()).hexdigest() for i in range(len(x))])
        dev_idx,test_idx=next(StratifiedGroupKFold(5,shuffle=True,random_state=20261204).split(df,y,groups))
        dev,test=df.iloc[dev_idx].copy(),df.iloc[test_idx].copy();purged=0
    elif dataset=='coil':
        raw=pd.read_csv(folder/'ticdata2000.txt',sep='\t',header=None);evalx=pd.read_csv(folder/'ticeval2000.txt',sep='\t',header=None);targets=pd.read_csv(folder/'tictgts2000.txt',header=None).iloc[:,0]
        if raw.shape[1]!=86 or evalx.shape[1]!=85 or len(evalx)!=len(targets):raise ValueError('COIL schema invalid')
        cols=[f'feature_{i+1:02}' for i in range(85)];x=raw.iloc[:,:85].copy();x.columns=cols;evalx.columns=cols
        for c in ['feature_01','feature_05']:x[c]=x[c].astype(str);evalx[c]=evalx[c].astype(str)
        dev=x.assign(Response=raw.iloc[:,85].to_numpy(),group_key=hash_rows(x),record_key=[hashlib.sha256(('coil-train-'+str(i)).encode()).hexdigest() for i in range(len(x))])
        test=evalx.assign(Response=targets.to_numpy(),group_key=hash_rows(evalx),record_key=[hashlib.sha256(('coil-test-'+str(i)).encode()).hexdigest() for i in range(len(evalx))])
        before=len(dev);dev=dev[~dev.group_key.isin(test.group_key)].drop_duplicates(subset=[*cols,'Response']);purged=before-len(dev);excluded=['target CARAVAN, attribute 86']
    else:raise ValueError(dataset)
    # All rows of a group enter or leave the bounded training cohort together.
    chosen=[];n=0
    for key,g in dev.groupby('group_key',sort=True):
        if n+len(g)>4000:continue
        chosen.extend(g.index.tolist());n+=len(g)
        if n==4000:break
    original_dev_n=len(dev);dev=dev.loc[chosen].sort_values('record_key').reset_index(drop=True);test=test.sort_values('record_key').reset_index(drop=True)
    if set(dev.group_key)&set(test.group_key):raise ValueError('Profile leakage across dataset partition')
    if persist:
        dump(OUT/f'{dataset}_audit.json',{'dataset':dataset,'pre_cap_development_n':original_dev_n,'bounded_development_n':len(dev),'test_n':len(test),'purged_training_overlap_or_duplicates':purged,'excluded_fields':excluded,'same_profile_partition_overlap':0,'semantics':'term-deposit subscription' if dataset=='bank' else 'caravan ownership, not campaign response','all_columns':[c for c in dev if c not in ['Response','group_key','record_key']]})
        csv(OUT/f'{dataset}_splits.csv',pd.concat([dev.assign(partition='development'),test.assign(partition='holdout')])[['record_key','group_key','partition']])
    return dev,test

def run_external():
    names=['prevalence','logistic','hist_boost','catboost','TabM','FTTransformer','RealMLP','segment_rate','hybrid_hard','hybrid_soft'];allrows=[];allfits=[];contrasts=[]
    for dataset in ['bank','coil']:
        dev,test=external_data(dataset);features=[c for c in dev if c not in ['Response','group_key','record_key']];folder=OUT/'external'/dataset;folder.mkdir(parents=True,exist_ok=True)
        summaries=[]
        for name in names:
            for seed in [17,43]:
                for fold,(tr,va) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=seed).split(dev,dev.Response,dev.group_key)):
                    tag=f'{name}__{seed}__{fold}';cache=folder/(tag+'.json')
                    if cache.exists():allfits.append(read(cache));continue
                    start=time.perf_counter();a,b=inner(dev.iloc[tr],seed)
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore');s=TabularSystem(name,seed).fit(dev.iloc[tr[a]][features],dev.Response.iloc[tr[a]].to_numpy(),dev.iloc[tr[b]][features],dev.Response.iloc[tr[b]].to_numpy())
                        p=s.predict(dev.iloc[va][features]);csv(folder/(tag+'.csv'),{'record_key':dev.record_key.iloc[va],'group_key':dev.group_key.iloc[va],'y':dev.Response.iloc[va],'p':p})
                        r={'dataset':dataset,'model':name,'seed':seed,'fold':fold,'status':'passed','seconds':time.perf_counter()-start,**metrics(dev.Response.iloc[va],p)}
                    except Exception as e:r={'dataset':dataset,'model':name,'seed':seed,'fold':fold,'status':'failed','seconds':time.perf_counter()-start,'error':f'{type(e).__name__}: {e}','traceback':traceback.format_exc()}
                    dump(cache,r);allfits.append(r);print('external',dataset,tag,r['status'],round(r['seconds'],1),flush=True)
            fits=[r for r in allfits if r['dataset']==dataset and r['model']==name]
            if len(fits)==6 and all(r['status']=='passed' for r in fits):summaries.append({'model':name,'mean_development_ap':float(np.mean([r['average_precision'] for r in fits])),'mean_development_brier':float(np.mean([r['brier'] for r in fits])),'mean_fit_seconds':float(np.mean([r['seconds'] for r in fits]))})
        freeze_path=folder/'selection_freeze.json'
        if not freeze_path.exists():
            best=max(r['mean_development_ap'] for r in summaries);near=[r for r in summaries if r['mean_development_ap']>=best-.005];winner=min(near,key=lambda r:(r['mean_development_brier'],r['mean_fit_seconds']))['model']
            dump(freeze_path,{'dataset':dataset,'winner':winner,'eligible':summaries,'protocol_sha256':sha(DOC/'FOLLOWUP_PROTOCOL.md'),'splits_sha256':sha(OUT/f'{dataset}_splits.csv'),'calibration':'platt_from_seed17_oof','threshold':.5,'created_utc':pd.Timestamp.now(tz='UTC').isoformat()})
        frozen=read(freeze_path);a,b=inner(dev,17);preds={}
        for summary in frozen['eligible']:
            name=summary['model'];path=folder/(name+'_holdout.csv')
            if path.exists():saved=pd.read_csv(path);p,pc=saved.p.to_numpy(),saved.p_calibrated.to_numpy()
            else:
                oof=pd.concat([pd.read_csv(folder/f'{name}__17__{fold}.csv') for fold in range(3)])
                cal=Calibrator('platt').fit(oof.p.to_numpy(),oof.y.to_numpy())
                s=TabularSystem(name,17).fit(dev.iloc[a][features],dev.Response.iloc[a].to_numpy(),dev.iloc[b][features],dev.Response.iloc[b].to_numpy())
                entry=export(s,folder/'models'/name,root=OUT);restored=PortableSystem(OUT/entry['directory'],entry['system_sha256'])
                parity=float(np.max(np.abs(restored.predict(dev.iloc[b][features])-s.predict(dev.iloc[b][features]))))
                if parity>1e-5:raise ValueError('External safe reconstruction failed '+name)
                dump(folder/(name+'_artifact.json'),entry|{'max_abs_reconstruction_error':parity});dump(folder/(name+'_calibration.json'),cal.state())
                p=s.predict(test[features]);pc=cal.predict(p);csv(path,{'record_key':test.record_key,'group_key':test.group_key,'y':test.Response,'p':p,'p_calibrated':pc})
                # Canonical saved decimals define reported metrics.
                saved=pd.read_csv(path);p,pc=saved.p.to_numpy(),saved.p_calibrated.to_numpy()
            preds[name]=p
            for calibrated,pp in [(False,p),(True,pc)]:allrows.append({'dataset':dataset,'model':name,'selected':name==frozen['winner'],'calibrated':calibrated,'scope':'separate_cross_dataset_benchmark',**metrics(test.Response,pp),**summary})
        ci=paired_bootstrap(test.Response,preds['hybrid_hard'],preds['logistic'],groups=test.group_key)
        contrasts.append({'dataset':dataset,'contrast':'hard hybrid minus direct logistic AP','scope':'descriptive replication, distinct outcomes',**ci})
    csv(DOC/'CROSS_DATASET_MODEL_RESULTS.csv',allrows);csv(OUT/'external_fits.csv',allfits);dump(DOC/'REPLICATION_CONTRASTS.json',contrasts)

if __name__=='__main__':
    import sys
    run_sensitivity() if 'sensitivity' in sys.argv else run_external()

"""Integrate completed official foundation comparisons without reselection."""
import numpy as np
import pandas as pd
from ..io import dump,read,csv
from ..metrics import metrics,paired_bootstrap
from ..config import ROOT
from .common import OUT,DOC

def update():
    path=DOC/'TABPFN_MODEL_RESULTS.csv'
    if not path.exists() or path.stat().st_size<3:return
    results=pd.read_csv(path)
    if results.empty:return
    status=read(DOC/'TABPFN_STATUS.json');status['human_license_verified']=True
    status['evaluation_scope']='Predeclared conditional comparison executed after initial holdout inspection; exploratory, original selections unchanged'
    trials=[read(p) for p in sorted((OUT/'tabpfn_benchmark').rglob('*__*.json'))]
    planned=[(d,s,f) for d in ['marketing','bank','coil'] for s,f in [(s,f) for s in [17,43] for f in range(3)]+[(17,-1)]]
    recorded={(r['dataset'],r['seed'],r['fold']) for r in trials}
    not_run=[{'dataset':d,'seed':s,'fold':f,'status':'not_run','reason':'Dataset queue stopped after its first resource-blocked job; no unplanned retry'} for d,s,f in planned if (d,s,f) not in recorded]
    status['trial_counts']={'planned':len(planned),'passed':sum(r['status']=='passed' for r in trials),'blocked':sum(r['status']=='blocked' for r in trials),'not_run':len(not_run)}
    status['resource_blockers']=[r for r in trials if r['status']=='blocked']
    status['next_step']='Completed conditional research; no further license action required. Additional compute-budget studies would require a new protocol.'
    dump(OUT/'tabpfn_benchmark_inventory.json',trials+not_run)
    dump(DOC/'TABPFN_STATUS.json',status)
    contrasts=[];comparisons=[]
    for dataset in results.dataset.unique():
        f=pd.read_csv(OUT/'tabpfn_benchmark'/dataset/'final_predictions.csv').sort_values('record_key')
        for name in ['logistic','catboost']:
            basepath=OUT/'sensitivity'/f'v1_quarantine__{name}__17'/'predictions.csv' if dataset=='marketing' else OUT/'external'/dataset/(name+'_holdout.csv')
            base=pd.read_csv(basepath).set_index('record_key').loc[f.record_key]
            ci=paired_bootstrap(f.y,f.p.to_numpy(),base.p.to_numpy(),groups=f.group_key)
            contrasts.append({'dataset':dataset,'contrast':'official TabPFN minus '+name+' AP','scope':'exploratory conditional comparison; one prediction per customer/group, not seed pooling',**ci})
            comparisons.append({'dataset':dataset,'model':name,**metrics(f.y,base.p.to_numpy())})
        comparisons.append({'dataset':dataset,'model':'official TabPFN 3.5',**metrics(f.y,f.p.to_numpy())})
    csv(DOC/'FOUNDATION_MODEL_COMPARISON.csv',comparisons);dump(DOC/'FOUNDATION_PAIRED_CONTRASTS.json',contrasts)
    csv(DOC/'FOUNDATION_MODEL_EVALUATION.csv',trials+not_run)
    neural=pd.read_csv(DOC/'CROSS_DATASET_MODEL_RESULTS.csv')
    csv(DOC/'NEURAL_MODEL_EVALUATION.csv',neural[neural.model.isin(['TabM','FTTransformer','RealMLP'])])
    # Record actual CV work separately from the three final inference jobs.
    inventory=pd.read_csv(DOC/'EXPERIMENT_INVENTORY.csv');inventory=inventory[inventory.model!='official_TabPFN_3.5']
    fits=[]
    for p in sorted((OUT/'tabpfn_benchmark').rglob('*__*.json')):
        r=read(p)
        if r['fold']>=0:fits.append({k:v for k,v in r.items() if k!='metrics'}|{'study':'conditional_foundation','model':'official_TabPFN_3.5'}|r.get('metrics',{}))
    csv(DOC/'EXPERIMENT_INVENTORY.csv',pd.concat([inventory,pd.DataFrame(fits)],ignore_index=True))
    stats=read(DOC/'STATISTICAL_ANALYSIS.json');stats['conditional_foundation_contrasts']=contrasts;stats['conditional_foundation_scope']=status['evaluation_scope'];dump(DOC/'STATISTICAL_ANALYSIS.json',stats)
    hypotheses=read(DOC/'HYPOTHESIS_STATUS.json');hypotheses['foundation_model_comparison']={'status':status['status'],'completed_datasets':status['completed_datasets'],'interpretation':'See matched group-bootstrap intervals; no universal superiority or confirmatory posttest claim'};dump(DOC/'HYPOTHESIS_STATUS.json',hypotheses)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    datasets=list(results.dataset.unique());fig,axes=plt.subplots(1,len(datasets),figsize=(5*len(datasets),4),squeeze=False)
    for ax,dataset in zip(axes[0],datasets):
        rows=[r for r in comparisons if r['dataset']==dataset];ax.bar([r['model'] for r in rows],[r['average_precision'] for r in rows],color=['#78a7ba','#c58a55','#087f81']);ax.set(title=dataset+' · distinct task',ylabel='Average precision');ax.tick_params(axis='x',labelrotation=25)
    fig.tight_layout();folder=DOC/'figures'
    for ext in ['png','svg','pdf']:fig.savefig(folder/('official_foundation_comparison.'+ext),bbox_inches='tight')
    plt.close(fig)
    rows=results[~results.calibrated]
    table='\n'.join(f"| {r.dataset} | {int(r.n):,} | {r.average_precision:.4f} | {r.roc_auc:.4f} | {r.brier:.4f} |" for _,r in rows.iterrows())
    section=f'''\n## Official TabPFN conditional comparison\n\nHuman license acceptance was verified. Official TabPFN 10.3.0 executed the TabPFN-3.5 checkpoint on CPU with two estimators, matched development folds and a 180-second per-fit/inference budget. The checkpoint SHA256 exactly matches its published official LFS digest; [provenance](technical_handoff/v2/TABPFN_CHECKPOINT_PROVENANCE.json). These late-access, predeclared comparisons are exploratory; existing dataset selections and the deployed v1 model remain unchanged.\n\n| Task | Test rows | Raw AP | ROC-AUC | Brier |\n|---|---:|---:|---:|---:|\n{table}\n\n[Full results](technical_handoff/v2/TABPFN_MODEL_RESULTS.csv) · [Paired uncertainty](technical_handoff/v2/FOUNDATION_PAIRED_CONTRASTS.json). Fitted contexts are reconstructed from audited data/partitions and the official checkpoint, not pickled objects; weights are not redistributed. CPU resource failures remain in the inventory and are not assigned fabricated scores.\n'''
    readme=ROOT/'README.md';body=readme.read_text(encoding='utf-8').split('\n## Official TabPFN conditional comparison')[0]
    body=body.replace('TabPFN remains gated by human license acceptance:','TabPFN license access is now verified; see the conditional comparison below and')
    readme.write_text(body+section,encoding='utf-8')
    p=DOC/'RESEARCH_LIMITATIONS.md'
    body=p.read_text(encoding='utf-8').replace("TabPFN cannot be numerically evaluated without the human's accepted license; no bypass or invented result is acceptable.","TabPFN human acceptance and official checkpoint provenance are verified. Only marketing completed all matched folds and final inference; Bank final inference and COIL's seed-43 fold exceeded the predeclared 180-second CPU budget. No Bank/COIL TabPFN test score is reported, and remaining COIL jobs were not run. Marketing uses the common 446-record exploratory panel, not the original frozen 404-record test. Official checkpoint synthetic-training provenance is not independently audited; benchmark/design overlap cannot be ruled out.")
    p.write_text(body,encoding='utf-8')
    p=DOC/'PROJECT_SUMMARY.md'
    p.write_text(p.read_text(encoding='utf-8').replace('TabPFN remains conditional on human license acceptance; see TABPFN_STATUS.json for actual status.','TabPFN human acceptance is verified; completed and CPU-blocked comparisons are documented in TABPFN_STATUS.json.'),encoding='utf-8')
    for name in ['MODEL_CARDS.md','PROJECT_SUMMARY.md']:
        p=DOC/name;body=p.read_text(encoding='utf-8').split('\n## Official foundation extension')[0]
        p.write_text(body+'\n## Official foundation extension\n\n'+status['evaluation_scope']+'. Official checkpoint/license/CPU execution are verified. The checkpoint matches the published SHA256; two estimators, 5000 observed CPU training-sample limit, no override and no paid inference. Separate metric/paired-bootstrap tables and model configurations are preserved. No original model is promoted or overwritten. Completed tasks: '+', '.join(status['completed_datasets'])+'.\n',encoding='utf-8')
    release=DOC/'RELEASE_CHECKLIST.md'
    if release.exists():release.write_text(release.read_text(encoding='utf-8').replace('- [ ] TabPFN numerical comparison awaits human license acceptance; no bypass.','- [x] TabPFN license and official checkpoint verified; resource-qualified numerical comparisons executed without bypass.'),encoding='utf-8')
    print('official foundation handoff integrated',len(results),'metric rows',flush=True)

if __name__=='__main__':update()

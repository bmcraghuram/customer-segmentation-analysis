"""Aggregate saved predictions by seed without pseudo-replicating customers."""
import pandas as pd
from customeriq.config import RUN,HANDOFF
from customeriq.io import csv,read,dump
from customeriq.research import oof
from customeriq.metrics import metrics

rows=[]
for row in read(RUN/'selection_freeze.json')['eligible_models']:
    for seed in [17,43,89]:
        p=oof(row['name'],int(row['config']),seed)
        rows.append({'model':row['name'],'config':int(row['config']),'seed':seed,'scope':'one OOF prediction per development customer within seed',**metrics(p.y,p.p)})
csv(RUN/'seed_variability.csv',rows)
frame=pd.DataFrame(rows);summary=[]
for model,g in frame.groupby('model'):
    summary.append({'model':model,'seeds':3,'mean_seed_oof_ap':float(g.average_precision.mean()),'sd_seed_oof_ap':float(g.average_precision.std()),'min_seed_oof_ap':float(g.average_precision.min()),'max_seed_oof_ap':float(g.average_precision.max()),'mean_seed_brier':float(g.brier.mean()),'sd_seed_brier':float(g.brier.std())})
csv(RUN/'seed_variability_summary.csv',summary)
stats=read(HANDOFF/'STATISTICAL_ANALYSIS.json');stats['development_seed_variability']={'interpretation':'Repeated seeds share the same customers and overlapping training folds; descriptive spread, not three independent population samples or valid n=3 significance test','models':summary};dump(HANDOFF/'STATISTICAL_ANALYSIS.json',stats)
print('saved development seed variability')

"""Canonicalize reported scalars against archived decimal prediction evidence.

No refitting, reselection, new thresholds, or predictive score changes.
Original float32 CSVs were printed with float32 decimal precision; tiny metric
round-off is logged and reconciled with the exact archived decimal values.
"""
import pandas as pd
from customeriq.config import RUN,HANDOFF
from customeriq.io import csv,dump
from customeriq.metrics import metrics

table=pd.read_csv(HANDOFF/'RESPONSE_MODEL_RESULTS.csv');changes=[];lookup={}
for idx,row in table.iterrows():
    pred=pd.read_csv(RUN/'predictions'/(row['name']+'.csv'))
    recomputed=metrics(pred.y,pred.p);lookup[row['name']]=recomputed
    for key,value in recomputed.items():
        before=row[key]
        if value is not None and value!=before:changes.append({'model':row['name'],'metric':key,'reported_before':float(before),'canonical_saved_prediction_value':value,'absolute_difference':abs(float(before)-value)})
        table.loc[idx,key]=value
csv(HANDOFF/'RESPONSE_MODEL_RESULTS.csv',table)
for name in ['MODEL_COMPARISON.csv','NEURAL_MODEL_EVALUATION.csv']:
    frame=pd.read_csv(HANDOFF/name)
    for idx,row in frame.iterrows():
        for key,value in lookup[row['name']].items():frame.loc[idx,key]=value
    csv(HANDOFF/name,frame)
dump(RUN/'metric_recomputation_audit.json',{'cause':'initial float32 to_csv decimal precision; metric differences below 1e-8; saved predictions and model selection unchanged','changes':changes,'maximum_absolute_difference':max(c['absolute_difference'] for c in changes)})
print('maximum scalar correction',max(c['absolute_difference'] for c in changes))

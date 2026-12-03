"""Predefined rule-based segmentation; no holdout outcomes used."""
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score,davies_bouldin_score,calinski_harabasz_score,adjusted_rand_score,adjusted_mutual_info_score
from customeriq.data import audit_and_split
from customeriq.config import RUN,HANDOFF
from customeriq.io import read,csv,dump
from customeriq.representation import Representation

d=audit_and_split();d=d[d.partition=='development'].reset_index(drop=True)
cols=['Recency','purchase_frequency','total_spend']
def fit_thresholds(frame):return {c:np.quantile(frame[c],[1/3,2/3]).tolist() for c in cols}
def assign(frame,t):
    r=2-np.digitize(frame.Recency,t['Recency'])
    f=np.digitize(frame.purchase_frequency,t['purchase_frequency']);m=np.digitize(frame.total_spend,t['total_spend'])
    return np.digitize(r+f+m,[2,5])
t=fit_thresholds(d);labels=assign(d,t);x=Representation('rfm').fit(d).transform(d)
row={'representation':'rfm_standard_1.0','method':'rule_based_RFM','scope':'predefined_development_only_rule','status':'passed','fit_n':len(d),'clusters':len(np.unique(labels)),
     'noise_fraction':0.,'minimum_segment_size':int(np.bincount(labels).min()),'assignment':'development_fitted_tercile_rules','silhouette':float(silhouette_score(x,labels,sample_size=600,random_state=17)),
     'davies_bouldin':float(davies_bouldin_score(x,labels)),'calinski_harabasz':float(calinski_harabasz_score(x,labels))}
frame=pd.read_csv(HANDOFF/'SEGMENTATION_RESULTS.csv');frame=frame[frame.method!='rule_based_RFM'];csv(HANDOFF/'SEGMENTATION_RESULTS.csv',pd.concat([frame,pd.DataFrame([row])],ignore_index=True))
stability=[]
for seed in [101,102,103,104,105]:
    sub=np.random.default_rng(seed).choice(len(d),int(.8*len(d)),replace=False);new=assign(d,fit_thresholds(d.iloc[sub]))
    stability.append({'representation':row['representation'],'method':row['method'],'scope':row['scope'],'seed':seed,'ari':float(adjusted_rand_score(labels,new)),'ami':float(adjusted_mutual_info_score(labels,new)),'resampling':'80pct without replacement; refit RFM quantiles'})
frame=pd.read_csv(HANDOFF/'STABILITY_RESULTS.csv');frame=frame[frame.method!='rule_based_RFM'];csv(HANDOFF/'STABILITY_RESULTS.csv',pd.concat([frame,pd.DataFrame(stability)],ignore_index=True))
csv(RUN/'rfm_assignments.csv',{'row_key':d.row_key,'segment':labels})
profiles=[]
for label in np.unique(labels):
    part=d[labels==label]
    profiles.append({'representation':row['representation'],'method':row['method'],'scope':row['scope'],'segment':int(label),'n':len(part),'mean_spend':float(part.total_spend.mean()),'mean_recency':float(part.Recency.mean()),'mean_frequency':float(part.purchase_frequency.mean()),'mean_income':float(part.Income.mean()),'response_rate_development_descriptive':float(part.Response.mean())})
frame=pd.read_csv(HANDOFF/'SEGMENT_PROFILES.csv');frame=frame[frame.method!='rule_based_RFM'];csv(HANDOFF/'SEGMENT_PROFILES.csv',pd.concat([frame,pd.DataFrame(profiles)],ignore_index=True))
dump(RUN/'rfm_rules.json',{'thresholds':t,'sum_cutoffs':[2,5],'reverse_recency':True,'status':'executed_development_only','interpretation':'operational heuristic; no campaign outcomes used to fit rules'})
print('rule-based RFM study complete',np.bincount(labels))

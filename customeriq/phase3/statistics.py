import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error,mean_squared_error,average_precision_score,brier_score_loss,roc_auc_score

def value_metrics(y,p):
    y,p=np.asarray(y),np.asarray(p);k=max(1,int(np.ceil(.1*len(y))));idx=np.argsort(-p,kind='stable')[:k]
    return {'n':len(y),'mae':mean_absolute_error(y,p),'rmse':float(np.sqrt(mean_squared_error(y,p))),'spearman':float(spearmanr(y,p).statistic) if np.std(p)>0 else 0.,'observed_sum':float(y.sum()),'predicted_sum':float(p.sum()),'aggregate_ratio':float(p.sum()/y.sum()) if y.sum()>0 else None,'top_decile_value_capture':float(y[idx].sum()/y.sum()) if y.sum()>0 else None}

def binary_metrics(y,p):
    return {'n':len(y),'positives':int(np.sum(y)),'ap':float(average_precision_score(y,p)),'roc_auc':float(roc_auc_score(y,p)) if len(np.unique(y))>1 else None,'brier':float(brier_score_loss(y,p))}

def cluster_draws(groups,draws=1000):
    groups=np.asarray(groups);unique=np.unique(groups);mapping=[np.flatnonzero(groups==g) for g in unique];rng=np.random.default_rng(31415)
    for _ in range(draws):yield np.concatenate([mapping[j] for j in rng.integers(0,len(unique),len(unique))])

def interval(values):return {'lower':float(np.quantile(values,.025)),'upper':float(np.quantile(values,.975)),'draws':len(values)}

def paired_mae(y,direct,other,groups):
    y,direct,other=map(np.asarray,[y,direct,other]);delta=np.abs(y-direct)-np.abs(y-other)
    draws=[float(delta[i].mean()) for i in cluster_draws(groups)]
    return {'difference_mae_improvement':float(delta.mean()),**interval(draws),'bootstrap_one_sided_p':float((1+np.sum(np.asarray(draws)<=0))/(len(draws)+1))}

def aipw(y,t,mu0,mu1,e=.5):
    y,t,mu0,mu1=map(np.asarray,[y,t,mu0,mu1])
    if not np.isin(t,[0,1]).all() or not 0<e<1:raise ValueError('Binary randomized treatment and interior propensity required')
    if not all(np.isfinite(a).all() for a in [y,mu0,mu1]):raise ValueError('Nonfinite causal input')
    return mu1-mu0+t/e*(y-mu1)-(1-t)/(1-e)*(y-mu0)

def select(score,budget,ids):
    order=np.lexsort((np.asarray(ids),-np.asarray(score)));mask=np.zeros(len(order));mask[order[:int(np.floor(len(order)*budget))]]=1.;return mask

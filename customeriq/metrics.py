import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
    auc, f1_score, precision_score, recall_score, balanced_accuracy_score, matthews_corrcoef,
    brier_score_loss, log_loss, confusion_matrix)

BUDGETS = [.05, .1, .2, .3, .5]

def ece(y,p,bins=10):
    y,p=np.asarray(y),np.asarray(p)
    assignment=np.minimum((p*bins).astype(int),bins-1)
    return float(sum(np.mean(assignment==b)*abs(np.mean(y[assignment==b])-np.mean(p[assignment==b])) for b in range(bins) if np.any(assignment==b)))

def targeting(y,p,fraction,keys=None):
    y,p=np.asarray(y),np.asarray(p)
    keys=np.arange(len(y)).astype(str) if keys is None else np.asarray(keys)
    k=max(1,int(len(y)*fraction))
    idx=np.lexsort((keys,-p))[:k]
    precision=float(y[idx].mean())
    return {"budget":fraction,"k":k,"precision_at_k":precision,"recall_at_k":float(y[idx].sum()/max(y.sum(),1)),
        "lift_at_k":float(precision/max(y.mean(),1e-12)),"response_capture":int(y[idx].sum()),"budget_utilization":k/len(y)}

def metrics(y,p):
    y=np.asarray(y); p=np.clip(np.asarray(p,dtype=float),1e-7,1-1e-7); z=p>=.5
    pr,re,_=precision_recall_curve(y,p)
    two=len(np.unique(y))==2
    return {"n":len(y),"positives":int(y.sum()),"roc_auc":float(roc_auc_score(y,p)) if two else None,
        "average_precision":float(average_precision_score(y,p)),"pr_auc_trapezoid":float(auc(re,pr)),
        "macro_f1":float(f1_score(y,z,average="macro",zero_division=0)),"weighted_f1":float(f1_score(y,z,average="weighted",zero_division=0)),
        "precision":float(precision_score(y,z,zero_division=0)),"recall":float(recall_score(y,z,zero_division=0)),
        "balanced_accuracy":float(balanced_accuracy_score(y,z)),"mcc":float(matthews_corrcoef(y,z)),
        "brier":float(brier_score_loss(y,p)),"log_loss":float(log_loss(y,p,labels=[0,1])),"ece_10_equal_width":ece(y,p),
        "tn":int(confusion_matrix(y,z,labels=[0,1])[0,0]),"fp":int(confusion_matrix(y,z,labels=[0,1])[0,1]),
        "fn":int(confusion_matrix(y,z,labels=[0,1])[1,0]),"tp":int(confusion_matrix(y,z,labels=[0,1])[1,1]),
        **{f"{k}_{int(f*100)}":v for f in BUDGETS for k,v in targeting(y,p,f).items() if k in ["precision_at_k","lift_at_k","recall_at_k"]}}

def paired_bootstrap(y,a,b,draws=1000,groups=None):
    y,a,b=map(np.asarray,(y,a,b)); rng=np.random.default_rng(31415); values=[]
    groups=np.arange(len(y)) if groups is None else np.asarray(groups)
    unique=np.unique(groups); mapping=[np.flatnonzero(groups==g) for g in unique]
    for _ in range(draws):
        i=np.concatenate([mapping[j] for j in rng.integers(len(unique),size=len(unique))])
        if len(np.unique(y[i]))<2: continue
        values.append(average_precision_score(y[i],a[i])-average_precision_score(y[i],b[i]))
    return {"difference":float(average_precision_score(y,a)-average_precision_score(y,b)),"lower":float(np.quantile(values,.025)),"upper":float(np.quantile(values,.975)),"draws":len(values),"unit":"primary-covariate group"}

def drift(reference,current):
    a,b=np.asarray(reference,float),np.asarray(current,float)
    am,bm=float(np.isnan(a).mean()),float(np.isnan(b).mean())
    a=a[np.isfinite(a)]; b=b[np.isfinite(b)]
    if not len(a) or not len(b): return {"psi":None,"js":None,"wasserstein":None,"missing_delta":bm-am}
    edges=np.unique(np.quantile(a,np.linspace(0,1,11)))
    edges=np.r_[-np.inf,edges[1:-1],np.inf]
    pa=np.histogram(a,edges)[0]+.5; pb=np.histogram(b,edges)[0]+.5
    pa=pa/pa.sum();pb=pb/pb.sum()
    return {"psi":float(np.sum((pb-pa)*np.log(pb/pa))),"js":float(jensenshannon(pa,pb,base=2)**2),
        "wasserstein":float(wasserstein_distance(a,b)),"missing_delta":bm-am}

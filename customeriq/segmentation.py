"""Unsupervised factorial comparisons; all fits use development predictors."""
import time
import warnings
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import (KMeans,AgglomerativeClustering,Birch,DBSCAN,HDBSCAN,SpectralClustering)
from sklearn.mixture import GaussianMixture,BayesianGaussianMixture
from sklearn.metrics import (silhouette_score,davies_bouldin_score,calinski_harabasz_score,adjusted_rand_score,adjusted_mutual_info_score)
from sklearn.neighbors import KNeighborsClassifier
from .data import audit_and_split,FEATURE_SETS
from .representation import Representation
from .config import RUN,HANDOFF
from .io import csv,dump,read

class Medoids:
    """Custom bounded alternating medoid update (not exhaustive PAM)."""
    def __init__(self,seed=17):self.seed=seed
    def fit_predict(self,x):
        rng=np.random.default_rng(self.seed);self.idx=rng.choice(len(x),3,replace=False);d=cdist(x,x)
        for _ in range(15):
            labels=d[:,self.idx].argmin(1);new=self.idx.copy()
            for k in range(3):
                members=np.where(labels==k)[0]
                if len(members):new[k]=members[d[np.ix_(members,members)].sum(1).argmin()]
            if np.array_equal(new,self.idx):break
            self.idx=new
        self.centers=x[self.idx]
        return self.predict(x)
    def predict(self,x):return cdist(x,self.centers).argmin(1)

def make(name,seed=17):
    if name.startswith("KMeans"):return KMeans(int(name.split("_")[1]),n_init=10,random_state=seed)
    if name=="GMM":return GaussianMixture(3,covariance_type="diag",reg_covar=.01,random_state=seed)
    if name=="BayesianGMM":return BayesianGaussianMixture(5,covariance_type="diag",max_iter=300,random_state=seed)
    if name=="Agglomerative":return AgglomerativeClustering(3)
    if name=="BIRCH":return Birch(n_clusters=3,threshold=.8)
    if name=="DBSCAN":return DBSCAN(eps=2.5,min_samples=12)
    if name=="HDBSCAN":return HDBSCAN(min_cluster_size=35,min_samples=10)
    if name=="Spectral":return SpectralClustering(3,affinity="nearest_neighbors",n_neighbors=15,random_state=seed)
    if name=="custom_medoids":return Medoids(seed)
    raise ValueError(name)

def labels_and_assign(model,x,eval_x):
    labels=model.fit_predict(x)
    if hasattr(model,"predict"):return labels,model.predict(eval_x),"native"
    # Explicit research-only extension. No deployment claim.
    extension=KNeighborsClassifier(n_neighbors=1).fit(x,labels)
    return labels,extension.predict(eval_x),"research_1nn_extension"

def run():
    df=audit_and_split();dev=df[df.partition=="development"].reset_index(drop=True)
    reps=[("behavioral",k,1.) for k in ["standard","robust","log","pca","autoencoder","denoising"]]+[("rfm","standard",1.),("nonredundant","standard",1.),("demographic","standard",1.)]+[("mixed","standard",w) for w in [.25,1.,2.]]
    methods=["KMeans_2","KMeans_3","KMeans_5","GMM","BayesianGMM","Agglomerative","BIRCH","DBSCAN","HDBSCAN","Spectral","custom_medoids"]
    rows=[];stability=[];profiles=[];rep_rows=[];reference=None;assignments={}
    for feature_set,kind,weight in reps:
        tag=f"{feature_set}_{kind}_{weight}"
        rep=Representation(feature_set,kind,weight).fit(dev);x=rep.transform(dev)
        resamples={}
        for seed in [101,102,103,104,105]:
            sub=np.random.default_rng(seed).choice(len(dev),int(.8*len(dev)),replace=False)
            newrep=Representation(feature_set,kind,weight,seed).fit(dev.iloc[sub])
            resamples[seed]=(sub,newrep.transform(dev.iloc[sub]),newrep.transform(dev))
        rep_rows.append({"representation":tag,"dimensions":x.shape[1],"reconstruction_loss":rep.reconstruction_loss,"max_abs_feature_correlation":float(np.nanmax(np.abs(pd.DataFrame(x).corr().to_numpy()-np.eye(x.shape[1]))))})
        for method in methods:
            start=time.perf_counter();base={"representation":tag,"method":method,"scope":"development_only"}
            cache=RUN/"segmentation"/f"{tag}__{method}.json"
            if cache.exists():
                saved=read(cache);rows.append(saved["result"]);stability.extend(saved["stability"]);profiles.extend(saved["profiles"])
                assignments[f"{tag}__{method}"]=np.array(saved["labels"])
                continue
            try:
                limit=600 if method in ["Spectral","custom_medoids"] else len(x)
                idx=np.random.default_rng(17).choice(len(x),min(limit,len(x)),replace=False)
                model=make(method)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    labels,pred,assignment=labels_and_assign(model,x[idx],x)
                unique=np.unique(labels[labels>=0]);valid=labels>=0
                result=base|{"status":"passed","fit_n":len(idx),"clusters":len(unique),"noise_fraction":float(np.mean(labels<0)),"assignment":assignment,
                    "minimum_segment_size":int(min([np.sum(labels==u) for u in unique],default=0)),"warnings":" | ".join(set(str(w.message) for w in caught))}
                if len(unique)>1 and valid.sum()>len(unique):
                    result.update(silhouette=float(silhouette_score(x[idx][valid],labels[valid],sample_size=min(600,int(valid.sum())),random_state=17)),davies_bouldin=float(davies_bouldin_score(x[idx][valid],labels[valid])),calinski_harabasz=float(calinski_harabasz_score(x[idx][valid],labels[valid])))
                # Assignment confidence is geometry dependent and not a probability of truth.
                if hasattr(model,"predict_proba"):
                    q=model.predict_proba(x);result["mean_assignment_entropy"]=float(np.mean(-np.sum(q*np.log(np.clip(q,1e-12,1)),axis=1)))
                local_stability=[]
                for seed in [101,102,103,104,105]:
                    sub,xx,allx=resamples[seed]
                    xx=xx[:limit]
                    _,pp,_=labels_and_assign(make(method,seed),xx,allx)
                    local_stability.append(base|{"seed":seed,"ari":float(adjusted_rand_score(pred,pp)),"ami":float(adjusted_mutual_info_score(pred,pp)),"resampling":"80pct_without_replacement; capped where specified; complete representation refit"})
                local_profiles=[]
                for segment in sorted(np.unique(pred)):
                    part=dev[pred==segment]
                    local_profiles.append(base|{"segment":int(segment),"n":len(part),"mean_spend":float(part.total_spend.mean()),"mean_recency":float(part.Recency.mean()),"mean_frequency":float(part.purchase_frequency.mean()),"mean_income":float(part.Income.mean()),"response_rate_development_descriptive":float(part.Response.mean())})
                result["seconds"]=time.perf_counter()-start
                dump(cache,{"result":result,"stability":local_stability,"profiles":local_profiles,"labels":pred})
                rows.append(result);stability.extend(local_stability);profiles.extend(local_profiles);assignments[f"{tag}__{method}"]=pred
                print("segmentation",tag,method,round(result["seconds"],1),flush=True)
            except Exception as e:
                rows.append(base|{"status":"failed","error":f"{type(e).__name__}: {e}"})
    reference=assignments["behavioral_standard_1.0__KMeans_3"]
    for r in rep_rows:
        key=r["representation"]+"__KMeans_3"
        if key in assignments:
            r["ari_vs_behavioral_standard"]=float(adjusted_rand_score(reference,assignments[key]))
            r["ami_vs_behavioral_standard"]=float(adjusted_mutual_info_score(reference,assignments[key]))
            # Eta squared quantifies demographic between-segment dominance.
            labels=assignments[key]
            for col in ["Income","Year_Birth","Kidhome"]:
                v=dev[col].fillna(dev[col].median()).to_numpy();total=np.sum((v-v.mean())**2)
                r[f"eta_squared_{col}"]=float(sum(np.sum(labels==k)*(v[labels==k].mean()-v.mean())**2 for k in np.unique(labels))/max(total,1e-10))
    # Production segments are fixed k=3 behavioral standard, never selected on response.
    rep=Representation().fit(dev);km=KMeans(3,n_init=10,random_state=17).fit(rep.transform(dev))
    dump(RUN/"segment_registry.json",{"version":1,"representation":rep.state(),"centers":km.cluster_centers_,"train_n":len(dev),"native_assignment":"nearest KMeans center","selection":"fixed protocol k=3, behavioral standard"})
    csv(RUN/"development_segments.csv",{"row_key":dev.row_key,"segment":km.labels_})
    csv(HANDOFF/"SEGMENTATION_RESULTS.csv",rows);csv(HANDOFF/"STABILITY_RESULTS.csv",stability)
    csv(HANDOFF/"SEGMENT_PROFILES.csv",profiles);csv(HANDOFF/"REPRESENTATION_COMPARISON.csv",rep_rows)
    run_dec(dev)

def run_dec(dev):
    """Bounded custom DEC-inspired Student-t target refinement (exploratory)."""
    import torch
    from torch import nn
    rep=Representation("behavioral","autoencoder").fit(dev);x=rep._raw(dev)
    state=rep.encoder
    encoder=nn.Sequential(nn.Linear(x.shape[1],32),nn.ReLU(),nn.Linear(32,6))
    encoder.load_state_dict({k:torch.tensor(v,dtype=torch.float32) for k,v in state.items()})
    z=rep.transform(dev);km=KMeans(3,n_init=10,random_state=17).fit(z)
    centers=nn.Parameter(torch.tensor(km.cluster_centers_,dtype=torch.float32));data=torch.tensor(np.clip(x,-10,10),dtype=torch.float32)
    opt=torch.optim.AdamW([*encoder.parameters(),centers],lr=.0005,weight_decay=.01);history=[]
    for epoch in range(30):
        zz=encoder(data);q=(1+torch.cdist(zz,centers).square()).reciprocal();q=q/q.sum(1,keepdim=True)
        with torch.no_grad():p=q.square()/q.sum(0);p=p/p.sum(1,keepdim=True)
        loss=nn.functional.kl_div(q.log(),p,reduction="batchmean");opt.zero_grad();loss.backward();opt.step();history.append(float(loss.detach()))
    with torch.no_grad():labels=q.argmax(1).numpy()
    dump(RUN/"dec_exploratory.json",{"method":"custom DEC-inspired; full-batch; no architecture novelty claim","scope":"development_only","epochs":30,"kl_history":history,"encoder":{k:v.detach().numpy() for k,v in encoder.state_dict().items()},"centers":centers.detach().numpy(),"ari_vs_pretrain":float(adjusted_rand_score(km.labels_,labels)),"minimum_cluster_size":int(np.bincount(labels,minlength=3).min())})
    # Rule-based RFM thresholds fitted on development only.
    thresholds={c:np.quantile(dev[c],[1/3,2/3]).tolist() for c in ["Recency","purchase_frequency","total_spend"]}
    dump(RUN/"rfm_rules.json",{"thresholds":thresholds,"rule":"tercile R+F+M; reverse recency; 3 low/mid/high sum bands","interpretation":"operational heuristic"})

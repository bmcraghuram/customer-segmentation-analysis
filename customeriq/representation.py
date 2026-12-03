"""Training-only fitted representations with data-only JSON state."""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from .data import FEATURE_SETS, SPEND

class Representation:
    def __init__(self, feature_set="behavioral", kind="standard", category_weight=1., seed=17):
        self.feature_set,self.kind,self.category_weight,self.seed=feature_set,kind,category_weight,seed

    def _raw(self, df, fit=False):
        columns=FEATURE_SETS[self.feature_set]
        if fit:
            self.numeric=[c for c in columns if c not in ["Education","Marital_Status"]]
            self.categories={c:sorted(df[c].dropna().astype(str).unique().tolist()) for c in columns if c not in self.numeric}
            self.medians=df[self.numeric].median().fillna(0).to_numpy(float)
        x=df[self.numeric].to_numpy(float)
        x=np.where(np.isfinite(x),x,self.medians)
        if self.kind=="log":
            x=x.copy()
            for j,c in enumerate(self.numeric):
                if c in SPEND+["total_spend"]: x[:,j]=np.log1p(np.maximum(x[:,j],0))
        if fit:
            if self.kind=="robust":
                self.center=np.median(x,axis=0); self.scale=np.quantile(x,.75,axis=0)-np.quantile(x,.25,axis=0)
            else: self.center=x.mean(axis=0);self.scale=x.std(axis=0)
            self.scale=np.where(self.scale>1e-8,self.scale,1.)
        x=(x-self.center)/self.scale
        # No standardization of each dummy to avoid rare category amplification.
        cats=[(df[c].fillna("<missing>").astype(str).to_numpy()[:,None]==np.array(v)[None,:]).astype(float)*self.category_weight for c,v in self.categories.items()]
        return np.column_stack([x,*cats]) if cats else x

    def fit(self,df):
        x=self._raw(df,True)
        self.projection=None; self.encoder=None; self.reconstruction_loss=None
        if self.kind=="pca":
            p=PCA(n_components=.9,svd_solver="full").fit(x)
            self.projection=p.components_; self.pca_mean=p.mean_
        elif self.kind in ["autoencoder","denoising"]:
            import torch
            torch.manual_seed(self.seed);torch.set_num_threads(2)
            x=np.clip(x,-10,10).astype("float32")
            rng=np.random.default_rng(self.seed); order=rng.permutation(len(x)); cut=max(1,int(.85*len(x)))
            a,b=torch.tensor(x[order[:cut]]),torch.tensor(x[order[cut:]])
            enc=torch.nn.Sequential(torch.nn.Linear(x.shape[1],32),torch.nn.ReLU(),torch.nn.Linear(32,6))
            dec=torch.nn.Sequential(torch.nn.Linear(6,32),torch.nn.ReLU(),torch.nn.Linear(32,x.shape[1]))
            net=torch.nn.Sequential(enc,dec); opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
            best=float("inf"); state=None; patience=0
            for epoch in range(60):
                net.train()
                for idx in torch.randperm(len(a)).split(128):
                    clean=a[idx]; corrupted=clean+torch.randn_like(clean)*.15 if self.kind=="denoising" else clean
                    loss=(net(corrupted)-clean).square().mean();opt.zero_grad();loss.backward();opt.step()
                net.eval()
                with torch.no_grad(): val=float((net(b)-b).square().mean())
                if val<best-1e-5: best=val;state={k:v.detach().clone() for k,v in enc.state_dict().items()};patience=0
                else: patience+=1
                if patience>=8: break
            self.encoder={k:v.numpy() for k,v in state.items()};self.reconstruction_loss=best
        return self

    def transform(self,df):
        x=self._raw(df)
        if self.projection is not None: x=(x-self.pca_mean)@self.projection.T
        if self.encoder is not None:
            w=self.encoder;x=np.maximum(0,np.clip(x,-10,10)@w["0.weight"].T+w["0.bias"])
            x=x@w["2.weight"].T+w["2.bias"]
        return x.astype(float)

    def state(self):
        return {k:v for k,v in self.__dict__.items()}

    @classmethod
    def restore(cls,state):
        obj=cls()
        for k,v in state.items():
            if k in ["medians","center","scale","projection","pca_mean"] and v is not None:v=np.asarray(v)
            if k=="encoder" and v is not None:v={a:np.asarray(b) for a,b in v.items()}
            setattr(obj,k,v)
        return obj

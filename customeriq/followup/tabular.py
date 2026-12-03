import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from ..models import create_model
from ..neural import TorchBinary

class TabularRepresentation:
    def fit(self,frame):
        self.numeric=list(frame.select_dtypes(include='number').columns)
        self.categories={c:sorted(frame[c].dropna().astype(str).unique().tolist()) for c in frame if c not in self.numeric}
        self.columns=list(frame.columns)
        x=frame[self.numeric].to_numpy(float);self.medians=np.nanmedian(x,axis=0);self.medians=np.nan_to_num(self.medians)
        x=np.where(np.isfinite(x),x,self.medians);self.center=x.mean(0);self.scale=x.std(0);self.scale=np.where(self.scale>1e-8,self.scale,1.)
        return self
    def transform(self,frame):
        x=frame[self.numeric].to_numpy(float);x=np.where(np.isfinite(x),x,self.medians);x=(x-self.center)/self.scale
        cats=[(frame[c].fillna('<missing>').astype(str).to_numpy()[:,None]==np.array(v)[None,:]).astype(float) for c,v in self.categories.items()]
        return np.column_stack([x,*cats]) if cats else x
    def state(self):return {'generic':True,**self.__dict__}
    @classmethod
    def restore(cls,state):
        obj=cls()
        for k,v in state.items():setattr(obj,k,np.asarray(v) if k in ['medians','center','scale'] else v)
        return obj

class TabularSystem:
    def __init__(self,name,seed=17):self.name,self.seed,self.config=name,seed,0
    def fit(self,train,y,stop,ys):
        self.rep=TabularRepresentation().fit(train);self.original_rep=None;self.cluster=None
        x,xs=self.rep.transform(train),self.rep.transform(stop);self.base_rate=float(np.mean(y))
        if self.name in ['hybrid_hard','segment_rate','hybrid_soft']:
            self.cluster=GaussianMixture(3,covariance_type='diag',reg_covar=.01,random_state=self.seed).fit(x) if self.name=='hybrid_soft' else KMeans(3,n_init=10,random_state=self.seed).fit(x)
            labels=self.cluster.predict(x);self.rates=np.array([(np.sum(y[labels==k])+5*self.base_rate)/(np.sum(labels==k)+5) for k in range(3)])
        self.model=create_model(self.name,0,self.seed)
        if self.model is not None:
            x,xs=self.augment(x),self.augment(xs)
            if isinstance(self.model,TorchBinary):self.model.fit(x,y,xs,ys)
            elif self.name=='RealMLP':self.model.fit(x,y,X_val=xs,y_val=ys)
            else:self.model.fit(x,y)
        return self
    def augment(self,x):
        if self.name=='hybrid_hard':return np.column_stack([x,np.eye(3)[self.cluster.predict(x)]])
        if self.name=='hybrid_soft':return np.column_stack([x,self.cluster.predict_proba(x)])
        return x
    def predict(self,frame):
        x=self.rep.transform(frame)
        if self.name=='prevalence':return np.full(len(frame),self.base_rate)
        if self.name=='segment_rate':return self.rates[self.cluster.predict(x)]
        return self.model.predict_proba(self.augment(x))[:,1]

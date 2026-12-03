import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from .representation import Representation
from .neural import TorchBinary

CLASSICAL=["logistic","elastic_net","random_forest","extra_trees","hist_boost","xgboost","lightgbm","catboost","ebm"]
MODERN=["FTTransformer","TabM","RealMLP","TabNet","ResidualMLP"]
MATCHED=["prevalence","rfm","segment_rate","hybrid_hard","hybrid_soft","hybrid_embedding","rfm_logistic","mixed_logistic","ResidualMLP_weighted","ResidualMLP_focal","ResidualMLP_balanced_sampling"]

def create_model(name,config,seed):
    c=[.1,1.][config]
    if name in ["logistic","hybrid_hard","hybrid_soft","hybrid_embedding","rfm_logistic","mixed_logistic"]:return LogisticRegression(C=c,max_iter=1000,random_state=seed)
    if name=="elastic_net":return LogisticRegression(C=c,penalty="elasticnet",solver="saga",l1_ratio=.5,max_iter=1500,random_state=seed)
    if name in ["random_forest","extra_trees"]:
        cls=RandomForestClassifier if name=="random_forest" else ExtraTreesClassifier
        return cls(n_estimators=160,min_samples_leaf=[5,15][config],max_features=.8,random_state=seed,n_jobs=2)
    if name=="hist_boost":return HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=[7,15][config],l2_regularization=5,learning_rate=.05,random_state=seed,early_stopping=False)
    if name=="xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=150,max_depth=[2,4][config],learning_rate=.05,subsample=.85,colsample_bytree=.85,reg_lambda=5,n_jobs=2,random_state=seed,tree_method="hist")
    if name=="lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=150,num_leaves=[7,15][config],learning_rate=.05,min_child_samples=25,reg_lambda=5,verbosity=-1,n_jobs=2,random_state=seed,deterministic=True,force_col_wise=True)
    if name=="catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=150,depth=[3,5][config],learning_rate=.05,l2_leaf_reg=5,random_seed=seed,thread_count=2,verbose=False,allow_writing_files=False)
    if name=="ebm":
        from interpret.glassbox import ExplainableBoostingClassifier
        return ExplainableBoostingClassifier(interactions=[0,5][config],max_rounds=500,outer_bags=4,n_jobs=2,random_state=seed)
    if name=="RealMLP":
        from pytabkit import RealMLP_TD_Classifier
        return RealMLP_TD_Classifier(n_epochs=60,device="cpu",n_threads=2,random_state=seed,verbosity=0)
    if name=="TabNet":
        from pytorch_tabnet.tab_model import TabNetClassifier
        return TabNetClassifier(n_d=8,n_a=8,n_steps=3,seed=seed,device_name="cpu",verbose=0)
    if name in ["FTTransformer","TabM","ResidualMLP"] or name.startswith("ResidualMLP_"):
        return TorchBinary(name.split("_")[0],seed,loss=name.split("_",1)[1] if "_" in name else "bce")
    return None

class System:
    def __init__(self,name,config=0,seed=17):
        self.name,self.config,self.seed=name,config,seed

    def fit(self,train,stop):
        feature_set="rfm" if self.name in ["rfm","rfm_logistic"] else "mixed" if self.name=="mixed_logistic" else "behavioral"
        kind="autoencoder" if self.name=="hybrid_embedding" else "standard"
        self.rep=Representation(feature_set,kind,seed=self.seed).fit(train)
        x,xv=self.rep.transform(train),self.rep.transform(stop)
        self.original_rep=None
        if self.name=="hybrid_embedding":
            self.original_rep=Representation("behavioral","standard",seed=self.seed).fit(train)
            x=np.column_stack([self.original_rep.transform(train),x])
            xv=np.column_stack([self.original_rep.transform(stop),xv])
        y,yv=train.Response.to_numpy(),stop.Response.to_numpy()
        self.base_rate=float(y.mean());self.cluster=None
        if self.name in ["segment_rate","hybrid_hard","hybrid_soft"]:
            self.cluster=GaussianMixture(n_components=3,covariance_type="diag",reg_covar=.01,random_state=self.seed).fit(x) if self.name=="hybrid_soft" else KMeans(3,n_init=10,random_state=self.seed).fit(x)
            labels=self.cluster.predict(x)
            self.rates=np.array([(y[labels==k].sum()+5*self.base_rate)/(np.sum(labels==k)+5) for k in range(3)])
        self.model=create_model(self.name,self.config,self.seed)
        if self.model is not None:
            x,xv=self.augment(x),self.augment(xv)
            if isinstance(self.model,TorchBinary):self.model.fit(x,y,xv,yv)
            elif self.name=="TabNet":self.model.fit(x.astype("float32"),y,eval_set=[(xv.astype("float32"),yv)],max_epochs=60,patience=8,batch_size=128,virtual_batch_size=32,num_workers=0)
            elif self.name=="RealMLP":self.model.fit(x,y,X_val=xv,y_val=yv)
            else:self.model.fit(x,y)
        return self

    def augment(self,x):
        if self.name=="hybrid_hard":return np.column_stack([x,np.eye(3)[self.cluster.predict(x)]])
        if self.name=="hybrid_soft":return np.column_stack([x,self.cluster.predict_proba(x)])
        # E uses original standardized features AND learned embedding, never replaces them.
        return x

    def predict(self,df):
        x=self.rep.transform(df)
        if self.original_rep is not None:x=np.column_stack([self.original_rep.transform(df),x])
        if self.name=="prevalence":return np.full(len(df),self.base_rate)
        if self.name=="rfm":
            # Heuristic score is a ranking, mapped to (0,1) for complete diagnostic metrics.
            from scipy.special import expit
            return expit((-x[:,0]+x[:,1]+x[:,2])/3-2)
        if self.name=="segment_rate":return self.rates[self.cluster.predict(x)]
        return self.model.predict_proba(self.augment(x))[:,1]

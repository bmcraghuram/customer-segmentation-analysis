"""Versioned, checksummed data-only inference artifacts.

No pickle/joblib/cloudpickle loading. Registry is trusted deployment metadata,
not an authenticity signature. Deploy it read-only; never accept user artifacts.
"""
import importlib.metadata
from pathlib import Path
import numpy as np
from scipy.special import expit
from .io import dump,read,sha
from .representation import Representation
from .models import System
from .neural import TorchBinary
from .config import RUN

def export(system,directory,root=RUN):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    m=system.model
    meta={"version":1,"name":system.name,"config":system.config,"seed":system.seed,"base_rate":system.base_rate,
        "representation":system.rep.state(),"original_representation":system.original_rep.state() if system.original_rep else None,
        "dependencies":{p:importlib.metadata.version(p) for p in ["numpy","scikit-learn"]},"files":{}}
    if system.cluster is not None:
        if hasattr(system.cluster,"cluster_centers_"):meta["cluster"]={"type":"kmeans","centers":system.cluster.cluster_centers_}
        else:meta["cluster"]={"type":"diag_gmm","means":system.cluster.means_,"covariances":system.cluster.covariances_,"weights":system.cluster.weights_}
        meta["rates"]=system.rates
    if m is None:meta["format"]="heuristic"
    elif hasattr(m,"coef_"):
        meta.update(format="linear",coef=m.coef_[0],intercept=float(m.intercept_[0]))
    elif isinstance(m,TorchBinary):
        from safetensors.torch import save_file
        filename="weights.safetensors";save_file({k:v.detach().contiguous().clone() for k,v in m.model.state_dict().items()},str(directory/filename))
        meta.update(format="torch",architecture=m.architecture,input_dim=m.input_dim,weights=filename)
        meta["files"][filename]=sha(directory/filename)
    elif system.name=="catboost":
        filename="model.json";m.save_model(str(directory/filename),format="json");meta.update(format="catboost",model=filename)
        meta["files"][filename]=sha(directory/filename)
    elif system.name=="xgboost":
        filename="model.ubj";m.save_model(directory/filename);meta.update(format="xgboost",model=filename)
        meta["files"][filename]=sha(directory/filename)
    elif system.name=="lightgbm":
        filename="model.txt";m.booster_.save_model(str(directory/filename));meta.update(format="lightgbm",model=filename)
        meta["files"][filename]=sha(directory/filename)
    elif system.name=="ebm":
        filename="model.json";m.to_json(str(directory/filename),detail="all");meta.update(format="ebm",model=filename)
        meta["files"][filename]=sha(directory/filename)
    elif system.name in ["random_forest","extra_trees"]:
        trees=[]
        for tree in m.estimators_:
            t=tree.tree_;v=t.value[:,0,:];v=v/np.maximum(v.sum(1,keepdims=True),1e-12)
            trees.append({"left":t.children_left,"right":t.children_right,"feature":t.feature,"threshold":t.threshold,"value":v[:,1]})
        meta.update(format="forest",trees=trees)
    elif system.name=="hist_boost":
        trees=[]
        for stage in m._predictors:
            n=stage[0].nodes
            trees.append({"left":n["left"].astype(int),"right":n["right"].astype(int),"feature":n["feature_idx"].astype(int),
                "threshold":n["num_threshold"],"leaf":n["is_leaf"].astype(bool),"value":n["value"]})
        meta.update(format="hist_boost",trees=trees,baseline=float(m._baseline_prediction[0,0]))
    elif system.name=="TabNet":
        from safetensors.torch import save_file
        filename="weights.safetensors";save_file({k:v.detach().contiguous().clone() for k,v in m.network.state_dict().items()},str(directory/filename))
        meta.update(format="tabnet_dreamquark",input_dim=m.input_dim,output_dim=m.output_dim,weights=filename)
        meta["files"][filename]=sha(directory/filename)
    elif system.name=="RealMLP":
        if root!=RUN:
            from .realmlp_graph import export_graph
            graph_sha=export_graph(m.alg_interface_.model.model,directory)
            meta.update(format='realmlp_graph',graph='graph.json',graph_sha256=graph_sha)
            meta['files']['graph.json']=graph_sha
            meta['files']['weights.safetensors']=sha(directory/'weights.safetensors')
            dump(directory/'system.json',meta)
            return {'directory':directory.relative_to(root).as_posix(),'system_sha256':sha(directory/'system.json'),'format':meta['format']}
        # pytabkit object graph is not exported using executable serialization.
        from safetensors.torch import save_file
        network=m.alg_interface_.model
        filename="weights.safetensors"
        save_file({k:v.detach().contiguous().clone() for k,v in network.state_dict().items()},str(directory/filename))
        meta["files"][filename]=sha(directory/filename)
        meta.update(format="research_only",weights=filename,state_tensor_shapes={k:list(v.shape) for k,v in network.state_dict().items()},reason="Official fitted object has no implemented data-only reconstruction adapter; learned tensors saved safely; saved predictions remain auditable")
    else:raise ValueError(f"Unsupported export {system.name}")
    dump(directory/"system.json",meta)
    return {"directory":directory.relative_to(root).as_posix(),"system_sha256":sha(directory/"system.json"),"format":meta["format"]}

def tree_predict(tree,x,hist=False):
    idx=np.zeros(len(x),dtype=int)
    left,right,feature,value=[np.asarray(tree[k]) for k in ["left","right","feature","value"]]
    threshold=np.asarray(tree["threshold"])
    for _ in range(len(value)+1):
        active=~np.asarray(tree["leaf"])[idx] if hist else left[idx]>=0
        if not active.any():return value[idx]
        rows=np.flatnonzero(active);nodes=idx[rows]
        go=x[rows,feature[nodes]]<=threshold[nodes]
        idx[rows]=np.where(go,left[nodes],right[nodes])
    raise ValueError("Malformed tree cycle")

class PortableSystem:
    def __init__(self,directory,expected_sha):
        self.directory=Path(directory)
        path=self.directory/"system.json"
        if sha(path)!=expected_sha:raise ValueError("Artifact checksum mismatch")
        self.s=read(path);s=self.s
        if s["version"]!=1:raise ValueError("Unsupported artifact schema")
        for pkg,v in s["dependencies"].items():
            if importlib.metadata.version(pkg).split(".")[:2]!=v.split(".")[:2]:raise ValueError(f"Incompatible {pkg}: artifact {v}")
        for filename,fingerprint in s["files"].items():
            # Fixed local relative filenames; traversal and nested paths rejected.
            if Path(filename).name!=filename:raise ValueError("Unsafe artifact path")
            if sha(self.directory/filename)!=fingerprint:raise ValueError("Artifact checksum mismatch")
        if s['representation'].get('generic'):
            from .followup.tabular import TabularRepresentation
            self.rep=TabularRepresentation.restore(s['representation'])
        else:self.rep=Representation.restore(s["representation"])
        self.original=Representation.restore(s["original_representation"]) if s["original_representation"] else None
        self.model=None
        kind=s["format"]
        if kind=="catboost":
            from catboost import CatBoostClassifier
            self.model=CatBoostClassifier(thread_count=2);self.model.load_model(str(self.directory/s["model"]),format="json")
        elif kind=="xgboost":
            from xgboost import XGBClassifier
            self.model=XGBClassifier(n_jobs=2);self.model.load_model(self.directory/s["model"])
        elif kind=="lightgbm":
            from lightgbm import Booster
            self.model=Booster(model_file=str(self.directory/s["model"]))
        elif kind=="ebm":
            from interpret.glassbox import ExplainableBoostingClassifier
            self.model=ExplainableBoostingClassifier();self.model._from_json(str(self.directory/s["model"]))
        elif kind=="torch":
            from safetensors.torch import load_file
            self.model=TorchBinary(s["architecture"],s["seed"]);self.model.input_dim=s["input_dim"];self.model.model=self.model.build(s["input_dim"])
            self.model.model.load_state_dict(load_file(str(self.directory/s["weights"])));self.model.model.eval()
        elif kind=="tabnet_dreamquark":
            from pytorch_tabnet.tab_model import TabNetClassifier
            from safetensors.torch import load_file
            self.model=TabNetClassifier(n_d=8,n_a=8,n_steps=3,seed=s["seed"],device_name="cpu",verbose=0)
            self.model.input_dim=s["input_dim"];self.model.output_dim=s["output_dim"]
            self.model._set_network();self.model.network.load_state_dict(load_file(str(self.directory/s["weights"])));self.model.classes_=np.array([0,1])
        elif kind=="research_only":raise ValueError(s["reason"])
        elif kind=='realmlp_graph':
            from .realmlp_graph import RealMLPGraph
            self.model=RealMLPGraph(self.directory,s['graph_sha256'])

    def cluster(self,x):
        c=self.s["cluster"]
        if c["type"]=="kmeans":
            distances=((x[:,None,:]-np.array(c["centers"])[None,:,:])**2).sum(2)
            return distances.argmin(1),None
        means,cov,w=map(np.asarray,(c["means"],c["covariances"],c["weights"]))
        logp=-.5*(np.log(2*np.pi*cov).sum(1)[None,:]+((x[:,None,:]-means[None,:,:])**2/cov[None,:,:]).sum(2))+np.log(w)[None,:]
        from scipy.special import softmax
        q=softmax(logp,axis=1)
        return q.argmax(1),q

    def predict(self,df):
        s=self.s;x=self.rep.transform(df);kind=s["format"]
        if self.original:x=np.column_stack([self.original.transform(df),x])
        if s["name"]=="prevalence":return np.full(len(df),s["base_rate"])
        if s["name"]=="rfm":return expit((-x[:,0]+x[:,1]+x[:,2])/3-2)
        if "cluster" in s:
            labels,q=self.cluster(x)
            if s["name"]=="segment_rate":return np.array(s["rates"])[labels]
            x=np.column_stack([x,q if q is not None else np.eye(3)[labels]])
        if kind=="linear":return expit(x@np.array(s["coef"])+s["intercept"])
        if kind=="forest":return np.mean([tree_predict(t,x.astype("float32")) for t in s["trees"]],axis=0)
        if kind=="hist_boost":return expit(s["baseline"]+np.sum([tree_predict(t,x,True) for t in s["trees"]],axis=0))
        if kind=="lightgbm":return self.model.predict(x,num_threads=2)
        return self.model.predict_proba(x.astype("float32") if kind=="tabnet_dreamquark" else x)[:,1]

"""Restricted data-only graph export for the official RealMLP numerical model."""
import functools
import numpy as np
from ..io import dump,read,sha
from ..config import RUN
from .common import OUT,DOC

def scaffold():
    from ..data import audit_and_split
    from ..research import grouped_split
    from ..models import System
    d=audit_and_split();dev=d[d.partition=='development'].reset_index(drop=True)
    a,b=grouped_split(dev,17)
    system=System('RealMLP',0,17).fit(dev.iloc[a],dev.iloc[b])
    return system,d

def inspect():
    system,d=scaffold();network=system.model.alg_interface_.model
    from safetensors.torch import load_file
    original=load_file(str(RUN/'models'/'RealMLP'/'weights.safetensors'))
    network.load_state_dict(original,strict=True)
    description=[]
    for path,layer in network.model.named_modules():
        if type(layer).__name__=='ModuleList':continue
        attrs={k:v for k,v in vars(layer).items() if not k.startswith('_') and isinstance(v,(str,int,float,bool,type(None)))}
        for k in ['include_keys','exclude_keys']:
            if hasattr(layer,k):attrs[k]=getattr(layer,k)
        f=getattr(layer,'f',None)
        if f is not None:attrs['function']=getattr(f.func if isinstance(f,functools.partial) else f,'__name__',str(type(f)));attrs['function_kwargs']=f.keywords if isinstance(f,functools.partial) else {}
        description.append({'path':path,'type':type(layer).__name__,'attrs':attrs})
    dump(OUT/'realmlp_scaffold.json',description)
    saved=__import__('pandas').read_csv(RUN/'predictions'/'RealMLP.csv').set_index('row_key')
    test=d[d.partition=='holdout'];p=system.predict(test)
    dump(OUT/'realmlp_official_parity.json',{'max_abs_error':float(np.max(np.abs(p-saved.loc[test.row_key].p.to_numpy()))),'note':'official scaffold with original preserved weights; decimal CSV precision tolerance 1e-5'})
    return system,d

def run():
    from ..realmlp_graph import export_graph,RealMLPGraph
    from ..data import engineer,SPEND
    system,d=inspect();network=system.model.alg_interface_.model.model;folder=OUT/'models'/'RealMLP_v1_reconstructed'
    graph_sha=export_graph(network,folder);restored=RealMLPGraph(folder,graph_sha)
    rows=[]
    for name,frame in [('all_customers',d),('single_customer',d.iloc[:1]),('batch_32',d.iloc[:32]),('reversed',d.iloc[::-1])]:
        official=system.predict(frame);p=restored.predict_proba(system.rep.transform(frame))[:,1]
        rows.append({'case':name,'n':len(frame),'max_abs_error':float(np.max(np.abs(official-p)))})
    rng=np.random.default_rng(17);x=system.rep.transform(d);x=x+rng.normal(0,.1,x.shape)
    rows.append({'case':'perturbed_transformed_inputs','n':len(x),'max_abs_error':float(np.max(np.abs(system.model.predict_proba(x)[:,1]-restored.predict_proba(x)[:,1])))})
    dump(folder/'representation.json',system.rep.state())
    result={'status':'passed' if all(r['max_abs_error']<1e-5 for r in rows) else 'failed','tolerance':1e-5,'cases':rows,'graph_sha256':graph_sha,'preserved_weights_sha256':sha(RUN/'models'/'RealMLP'/'weights.safetensors'),'original_csv_max_error':read(OUT/'realmlp_official_parity.json')['max_abs_error'],'scope':'numerical pytabkit 1.8.0 architecture; original frozen weights unchanged'}
    dump(DOC/'REALMLP_RECONSTRUCTION.json',result)
    if result['status']!='passed':raise RuntimeError('Graph parity failed')
    print('RealMLP graph reconstruction passed',max(r['max_abs_error'] for r in rows),flush=True)

if __name__=='__main__':run()

"""Allowlisted numerical RealMLP inference. No code/objects deserialized.

Supports the verified pytabkit 1.8.0 numerical PLR architecture only. Not a
general pytabkit serializer. Unknown operators/functions fail closed.
"""
import functools
from pathlib import Path
import numpy as np
from .io import dump,read,sha

OPS={'SequentialLayer','ConcatParallelLayer','FilterTensorsLayer','RenameTensorLayer','BiasLayer','ScaleLayer','WeightLayer','FunctionLayer','PLREmbeddingsLayerCosBias','ParametricActivationLayer','DropoutLayer','ToSoftLabelLayer','LabelSmoothingLayer'}
FUNCTIONS={'smooth_clip_func','selu'}

def export_graph(model,directory):
    from safetensors.torch import save_file
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    def node(layer,path=''):
        kind=type(layer).__name__
        if kind not in OPS:raise ValueError('Unsupported RealMLP operator '+kind)
        a={}
        for key in ['include_keys','exclude_keys','old_name','new_name','factor','plr_act_name','plr_use_densenet']:
            if hasattr(layer,key):a[key]=getattr(layer,key)
        if hasattr(layer,'f'):
            f=layer.f;name=getattr(f.func if isinstance(f,functools.partial) else f,'__name__','')
            if name not in FUNCTIONS:raise ValueError('Unsupported RealMLP function '+name)
            a['function']=name;a['function_kwargs']=f.keywords if isinstance(f,functools.partial) else {}
        params={k:(path+'.' if path else '')+k for k,_ in [*layer.named_parameters(recurse=False),*layer.named_buffers(recurse=False)]}
        group='tfms' if kind=='SequentialLayer' else 'layers' if kind=='ConcatParallelLayer' else None
        children=[node(child,(path+'.' if path else '')+group+'.'+str(i)) for i,child in enumerate(getattr(layer,group))] if group else []
        return {'op':kind,'attrs':a,'params':params,'children':children}
    weights={k:v.detach().cpu().contiguous().clone() for k,v in model.state_dict().items()}
    save_file(weights,str(directory/'weights.safetensors'))
    dump(directory/'graph.json',{'schema':1,'implementation':'pytabkit 1.8.0 numerical RealMLP','weights':'weights.safetensors','weights_sha256':sha(directory/'weights.safetensors'),'graph':node(model)})
    return sha(directory/'graph.json')

class RealMLPGraph:
    def __init__(self,directory,graph_sha):
        from safetensors.torch import load_file
        self.directory=Path(directory);path=self.directory/'graph.json'
        if path.stat().st_size>2_000_000 or sha(path)!=graph_sha:raise ValueError('Graph integrity check failed')
        self.spec=read(path)
        if self.spec['schema']!=1:raise ValueError('Unsupported graph schema')
        name=self.spec['weights']
        if Path(name).name!=name or name!='weights.safetensors':raise ValueError('Unsafe tensor path')
        weights=self.directory/name
        if weights.stat().st_size>50_000_000 or sha(weights)!=self.spec['weights_sha256']:raise ValueError('Tensor integrity check failed')
        self.tensors=load_file(str(weights),device='cpu')
        import torch
        if sum(t.numel() for t in self.tensors.values())>20_000_000 or any(not torch.isfinite(t).all() for t in self.tensors.values()):raise ValueError('Invalid tensor content')
        self.count=0
        def validate(n,depth=0):
            self.count+=1
            if depth>24 or self.count>1000 or n['op'] not in OPS:raise ValueError('Unsupported graph operator/size')
            if n['attrs'].get('function') not in FUNCTIONS|{None}:raise ValueError('Unsupported graph function')
            if set(n['attrs'].get('function_kwargs',{}))-{'max_abs_value'}:raise ValueError('Unsupported function arguments')
            if not 0<float(n['attrs'].get('function_kwargs',{}).get('max_abs_value',3))<=100:raise ValueError('Invalid clipping limit')
            for ref in n['params'].values():
                if ref not in self.tensors:raise ValueError('Missing tensor reference')
            for c in n['children']:validate(c,depth+1)
        validate(self.spec['graph'])

    def _forward(self,n,tensors):
        import torch
        op=n['op'];a=n['attrs'];p={k:self.tensors[v] for k,v in n['params'].items()}
        if op=='SequentialLayer':
            for c in n['children']:tensors=self._forward(c,tensors)
            return tensors
        if op=='ConcatParallelLayer':
            parts=[self._forward(c,tensors.copy()) for c in n['children']]
            return {k:torch.cat([v[k] for v in parts if k in v],dim=-1) for k in set().union(*(v.keys() for v in parts))}
        if op=='FilterTensorsLayer':return {k:v if (a.get('include_keys') is None or k in a['include_keys']) and (a.get('exclude_keys') is None or k not in a['exclude_keys']) else v[...,:0] for k,v in tensors.items()}
        if op=='RenameTensorLayer':
            out=tensors.copy();old,new=a['old_name'],a['new_name']
            if old in out:out[new]=torch.cat([out[new],out[old]],-1) if new in out else out[old];out.pop(old)
            return out
        if op in ['DropoutLayer','ToSoftLabelLayer','LabelSmoothingLayer']:return tensors
        x=tensors['x_cont']
        if op=='BiasLayer':x=x+a.get('factor',1.)*p['bias']
        elif op=='ScaleLayer':x=x*p['scale']
        elif op=='WeightLayer':x=x.matmul(p['weight'])*a.get('factor',1.)
        elif op in ['FunctionLayer','ParametricActivationLayer']:
            if a['function']=='smooth_clip_func':v=x/(1+x.square()/a['function_kwargs'].get('max_abs_value',3.)**2).sqrt()
            elif a['function']=='selu':v=torch.nn.functional.selu(x)
            else:raise ValueError('Unsupported function')
            x=x+(v-x)*p['weight'] if op=='ParametricActivationLayer' else v
        elif op=='PLREmbeddingsLayerCosBias':
            orig=x;x=x.transpose(-1,-2).unsqueeze(-1);x=2*torch.pi*x.matmul(p['weight_1']);x=torch.cos(x+p['bias_1']);x=x.matmul(p['weight_2'])+p['bias_2']
            if a['plr_act_name']=='relu':x=torch.relu(x)
            elif a['plr_act_name']!='linear':raise ValueError('Unsupported PLR activation')
            x=x.transpose(-2,-3);x=x.reshape(*x.shape[:-2],x.shape[-2]*x.shape[-1])
            if a['plr_use_densenet']:x=torch.cat([x,orig],-1)
        else:raise ValueError('Unsupported operation')
        return {**tensors,'x_cont':x}

    def predict_proba(self,x):
        import torch
        torch.set_num_threads(2)
        x=np.asarray(x,dtype='float32')
        if x.ndim!=2 or not np.isfinite(x).all():raise ValueError('Graph requires finite 2D numerical inputs')
        with torch.inference_mode():
            data={'x_cont':torch.tensor(x).unsqueeze(0),'x_cat':torch.empty((1,len(x),0),dtype=torch.int64)}
            logits=self._forward(self.spec['graph'],data)['x_cont']
            return torch.softmax(logits,dim=-1).mean(0).numpy()

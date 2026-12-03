"""Small data-only adapters; no pickle, joblib or arbitrary class imports."""
from pathlib import Path
import numpy as np
from scipy.special import expit
from ..io import dump,read,sha
from ..artifacts import tree_predict

def export(model,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if hasattr(model,'_predictors'):
        trees=[]
        for stage in model._predictors:
            n=stage[0].nodes
            trees.append({'left':n['left'].astype(int),'right':n['right'].astype(int),'feature':n['feature_idx'].astype(int),'threshold':n['num_threshold'],'leaf':n['is_leaf'].astype(bool),'value':n['value']})
        s={'format':'hist','classification':hasattr(model,'classes_'),'baseline':float(model._baseline_prediction[0,0]),'trees':trees}
    elif hasattr(model,'coef_'):
        s={'format':'linear','classification':hasattr(model,'classes_'),'coef':np.asarray(model.coef_).ravel(),'intercept':float(np.asarray(model.intercept_).ravel()[0])}
    elif model.__class__.__module__.startswith('catboost'):
        model.save_model(str(path.with_suffix('.catboost.json')),format='json');s={'format':'catboost','filename':path.with_suffix('.catboost.json').name,'sha256':sha(path.with_suffix('.catboost.json'))}
    else:raise ValueError('Unsupported portable estimator '+type(model).__name__)
    dump(path,s);return sha(path)

def predict(path,x):
    path=Path(path);s=read(path);x=np.asarray(x,float)
    if s['format']=='catboost':
        from catboost import CatBoostRegressor
        model_path=path.parent/s['filename']
        if model_path.parent!=path.parent or sha(model_path)!=s['sha256']:raise ValueError('Corrupt native artifact')
        m=CatBoostRegressor();m.load_model(str(model_path),format='json');return m.predict(x)
    if s['format']=='linear':p=x@np.asarray(s['coef'])+s['intercept']
    elif s['format']=='hist':p=s['baseline']+sum((tree_predict(t,x,hist=True) for t in s['trees']),np.zeros(len(x)))
    else:raise ValueError('Unknown data-only format')
    return expit(p) if s['classification'] else p

def checked_export(model,path,x):
    fingerprint=export(model,path);expected=model.predict_proba(x)[:,1] if hasattr(model,'predict_proba') else model.predict(x)
    actual=predict(path,x);error=float(np.max(np.abs(expected-actual)))
    if error>1e-6:raise ValueError('Portable prediction mismatch '+str(error))
    return {'path':str(path),'sha256':fingerprint,'maximum_parity_error':error}

"""Cross-fitted learners, known randomized propensity, independent policy evaluation."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
import sys,time,traceback
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.dummy import DummyClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from .common import OUT,DOC,preserve
from .data import hillstrom
from .portable import checked_export
from .statistics import aipw,select,cluster_draws,interval
from ..io import dump,read,csv,sha

PRIVATE=OUT/'hillstrom_private'
PRIVATE.mkdir(exist_ok=True)
LEARNERS=['s','t_learner','x','r','dr','causal_forest']

def reg(seed):return HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=7,l2_regularization=10,learning_rate=.05,random_state=seed,early_stopping=False)
def cls(seed):return HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=7,l2_regularization=10,learning_rate=.05,random_state=seed,early_stopping=False)

def fit(train,evaluation,features,seed,tag):
    start=time.perf_counter();folder=PRIVATE/tag;folder.mkdir(exist_ok=True)
    prep=ColumnTransformer([('numeric',StandardScaler(),['recency','history','mens','womens','newbie']),('category',OneHotEncoder(sparse_output=False,handle_unknown='ignore'),['zip_code','channel'])])
    x=prep.fit_transform(train[features]);z=prep.transform(evaluation[features]);y=train.visit.to_numpy();t=train.t.to_numpy();pred={};parity=[]
    dump(folder/'preprocessing.json',{'numeric_columns':['recency','history','mens','womens','newbie'],'means':prep.named_transformers_['numeric'].mean_,'scales':prep.named_transformers_['numeric'].scale_,'categories':[a.tolist() for a in prep.named_transformers_['category'].categories_],'category_columns':['zip_code','channel']})
    folds=StratifiedGroupKFold(3,shuffle=True,random_state=seed);mu0=np.zeros(len(train));mu1=np.zeros(len(train))
    for fold,(a,b) in enumerate(folds.split(x,t,train.group)):
        # Encoding/scaling are label-free but still fitted within each nuisance fold.
        fp=ColumnTransformer([('numeric',StandardScaler(),['recency','history','mens','womens','newbie']),('category',OneHotEncoder(sparse_output=False,handle_unknown='ignore'),['zip_code','channel'])]);xx=fp.fit_transform(train.iloc[a][features]);zz=fp.transform(train.iloc[b][features])
        for arm,target in [(0,mu0),(1,mu1)]:
            m=cls(seed+fold).fit(xx[t[a]==arm],y[a][t[a]==arm]);target[b]=m.predict_proba(zz)[:,1]
    dump(folder/'crossfit.json',{'folds':3,'group':'identical predictor profiles','seed':seed,'known_conditional_propensity':.5,'n':len(train)})
    nuisance=[]
    for arm in [0,1]:
        m=cls(seed).fit(x[t==arm],y[t==arm]);nuisance.append(m);parity.append(checked_export(m,folder/f'outcome_{arm}.json',z));pred['mu'+str(arm)]=m.predict_proba(z)[:,1]
    s=cls(seed).fit(np.c_[x,t],y);pred['s']=s.predict_proba(np.c_[z,np.ones(len(z))])[:,1]-s.predict_proba(np.c_[z,np.zeros(len(z))])[:,1]
    parity.append(checked_export(s,folder/'s.json',np.c_[z,np.zeros(len(z))]));pred['t_learner']=pred['mu1']-pred['mu0']
    # X learner: impute effects using opposite-arm response model; fixed e=.5.
    dx1=y[t==1]-mu0[t==1];dx0=mu1[t==0]-y[t==0]
    x1=reg(seed).fit(x[t==1],dx1);x0=reg(seed).fit(x[t==0],dx0);pred['x']=.5*x1.predict(z)+.5*x0.predict(z)
    for name,m in [('x1',x1),('x0',x0)]:parity.append(checked_export(m,folder/(name+'.json'),z))
    mhat=.5*(mu1+mu0);residual=t-.5;target=(y-mhat)/residual
    r=reg(seed).fit(x,target,sample_weight=residual**2);pred['r']=r.predict(z);parity.append(checked_export(r,folder/'r.json',z))
    drtarget=aipw(y,t,mu0,mu1)
    dr=reg(seed).fit(x,drtarget);pred['dr']=dr.predict(z);parity.append(checked_export(dr,folder/'dr.json',z))
    response=LogisticRegression(C=1,max_iter=1000,random_state=seed).fit(x[t==1],y[t==1]);pred['response']=response.predict_proba(z)[:,1];parity.append(checked_export(response,folder/'response.json',z))
    blocked=None
    try:
        from econml.dml import CausalForestDML
        forest=CausalForestDML(model_y=reg(seed),model_t=DummyClassifier(strategy='prior'),discrete_treatment=True,cv=StratifiedGroupKFold(3,shuffle=True,random_state=seed),n_estimators=100,max_depth=8,min_samples_leaf=50,n_jobs=2,random_state=seed,inference=False)
        forest.fit(y,t,X=x,groups=train.group.to_numpy());pred['causal_forest']=forest.effect(z)
        # Archive official forest numerical state without executable serialization.
        arrays={}
        for output,f in enumerate(forest.model_cate.estimators_):
            for index,tree in enumerate(f.estimators_):
                state=tree.tree_.__getstate__()
                for k,v in state.items():
                    if isinstance(v,np.ndarray) and v.dtype.kind!='O':arrays[f'{output}_{index}_{k}']=v
        np.savez_compressed(folder/'causal_forest_state.npz',**arrays)
        dump(folder/'causal_forest.json',{'official_package':'econml','version':__import__('econml').__version__,'parameters':{'n_estimators':100,'max_depth':8,'min_samples_leaf':50,'honest':True,'seed':seed,'inference':False},'native_numeric_tree_state_keys':list(arrays),'status':'official predictions evaluated; numeric tree state archived; no arbitrary Python reconstruction or live serving claimed'})
    except Exception as exc:
        blocked={'status':'blocked','error':type(exc).__name__+': '+str(exc),'traceback':traceback.format_exc()};dump(folder/'causal_forest_blocker.json',blocked)
    result=evaluation[['customer','group','partition','t','visit','conversion','spend']].copy()
    for name,p in pred.items():result[name]=p
    if not np.array_equal(result.t.to_numpy(),evaluation.t.to_numpy()):raise ValueError('Treatment assignment overwritten')
    csv(folder/'predictions.csv',result);dump(folder/'parity.json',parity)
    dump(folder/'fit_record.json',{'seed':seed,'train_n':len(train),'evaluation_n':len(evaluation),'seconds':time.perf_counter()-start,'learners':list(pred),'forest_blocker':blocked,'parameters':{'max_iter':80,'max_leaf_nodes':7,'l2_regularization':10,'learning_rate':.05,'crossfit_folds':3}})
    print('Causal fit',tag,'seconds',round(time.perf_counter()-start,1),'forest',not bool(blocked),flush=True)
    return result

def pair(frame,arm):
    f=frame[frame.segment.isin([arm,'No E-Mail'])].copy();f['t']=(f.segment==arm).astype(int);return f.reset_index(drop=True)

def develop():
    if (DOC/'CAUSAL_UPLIFT_RESULTS.csv').exists():raise RuntimeError('V3 selection is frozen after final evaluation; use a new research version')
    preserve();frame,features=hillstrom();audit=[];selections={};inventory=[]
    for arm in ['Mens E-Mail','Womens E-Mail']:
        f=pair(frame,arm);train=f[f.partition=='train'];validation=f[f.partition=='selection'];tag=arm.split()[0].lower();predictions=[]
        for seed in [17,43]:predictions.append(fit(train,validation,features,seed,f'{tag}_selection_{seed}'))
        first=predictions[0];score=aipw(first.visit,first.t,first.mu0,first.mu1)
        candidates=[]
        for name in LEARNERS:
            if name not in first:continue
            mask=select(first[name],.2,first.customer);candidates.append({'model':name,'incremental_visit_policy_value':float(np.mean(mask*score))})
        best=max(r['incremental_visit_policy_value'] for r in candidates);order={n:i for i,n in enumerate(LEARNERS)};winner=min([r for r in candidates if r['incremental_visit_policy_value']>=best-.001],key=lambda r:order[r['model']])['model']
        selections[tag]={'winner':winner,'candidates':candidates,'selection_budget':.2,'primary_seed':17,'primary_endpoint':'visit','meaningful_difference':.005,'freeze_before_final_outcome':True,'arm':arm,'conditional_treatment_probability':.5}
        n_final=int((f.partition=='final').sum());policy_delta=(select(first[winner],.2,first.customer)-select(first.response,.2,first.customer))*score
        audit.append({'arm':arm,'train_n':len(train),'selection_n':len(validation),'final_n_without_outcome_inspection':n_final,'development_treated_fraction':float(train.t.mean()),'documented_propensity':.5,'conservative_80pct_power_mde':float((1.96+.842)*np.sqrt(4/max(1,n_final))),'development_empirical_mde_policy_difference':float((1.96+.842)*policy_delta.std(ddof=1)/np.sqrt(n_final)),'selection_policy_delta':float(policy_delta.mean()),'design':'documented randomized arm; conditional pair; unknown customer identity; predictor-profile grouped splitting'})
        for col in ['recency','history','mens','womens','newbie']:
            a=train.loc[train.t==1,col];b=train.loc[train.t==0,col];audit[-1]['smd_'+col]=float((a.mean()-b.mean())/np.sqrt((a.var()+b.var())/2))
        from sklearn.model_selection import GroupShuffleSplit
        a,b=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=17).split(train,groups=train.group))
        prep=ColumnTransformer([('n',StandardScaler(),['recency','history','mens','womens','newbie']),('c',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['zip_code','channel'])]);x=prep.fit_transform(train.iloc[a][features]);z=prep.transform(train.iloc[b][features]);prop=LogisticRegression(max_iter=1000).fit(x,train.t.iloc[a]);pr=prop.predict_proba(z)[:,1]
        audit[-1]['development_assignment_prediction_auc']=float(roc_auc_score(train.t.iloc[b],pr));audit[-1]['estimated_propensity_q01_q99']=np.quantile(pr,[.01,.99]).tolist()
        for col in ['zip_code','channel']:
            rates=pd.crosstab(train[col],train.t,normalize='columns');audit[-1]['balance_'+col]=rates.to_dict()
        inventory.extend([read(PRIVATE/f'{tag}_selection_{seed}/fit_record.json')|{'study':'causal_selection','arm':arm} for seed in [17,43]])
    dump(OUT/'causal_selection_freeze.json',{'protocol_sha256':sha(DOC/'RESEARCH_PROTOCOL.md'),'arms':selections,'holdout_opened':False});dump(DOC/'RANDOMIZATION_AND_POWER_AUDIT.json',audit);dump(OUT/'causal_development_inventory.json',inventory)

def evaluate():
    if (DOC/'CAUSAL_UPLIFT_RESULTS.csv').exists():raise RuntimeError('V3 final causal results already exist; use a new research version')
    preserve();frozen=read(OUT/'causal_selection_freeze.json');frame,features=hillstrom();allresults=[];curves=[];primary=None;scenario=[];records=[]
    for arm in ['Mens E-Mail','Womens E-Mail']:
        tag=arm.split()[0].lower();f=pair(frame,arm);dev=f[f.partition!='final'];test=f[f.partition=='final'];preds=[fit(dev,test,features,seed,f'{tag}_final_{seed}') for seed in [17,43]]
        p=preds[0];winner=frozen['arms'][tag]['winner'];score=aipw(p.visit,p.t,p.mu0,p.mu1);ipw=p.t.to_numpy()*p.visit.to_numpy()/.5-(1-p.t.to_numpy())*p.visit.to_numpy()/.5
        strategies={name:p[name].to_numpy() for name in ['response']+LEARNERS if name in p};strategies['random']=p.customer.map(lambda x:int(x[:12],16)/16**12).to_numpy();strategies['uncertainty_aware']=p[winner].to_numpy()-np.abs(p[winner].to_numpy()-preds[1][winner].to_numpy())
        indices=list(cluster_draws(p.group));randomATE=float(ipw.mean())
        for name,ranking in strategies.items():
            fractions=np.linspace(0,1,101);gain=[float(np.mean(select(ranking,b,p.customer)*ipw)) for b in fractions];auuc=float(np.trapezoid(gain,fractions));qini=auuc-.5*randomATE
            curves.extend({'arm':arm,'model':name,'fraction':b,'incremental_ipw_gain':g} for b,g in zip(fractions,gain))
            for budget in [.05,.1,.2,.3,.5]:
                mask=select(ranking,budget,p.customer);influence=mask*score;value=float(influence.mean());boots=[float(influence.iloc[i].mean()) if hasattr(influence,'iloc') else float(influence[i].mean()) for i in indices]
                control=p.mu0.to_numpy()+(1-p.t.to_numpy())/.5*(p.visit.to_numpy()-p.mu0.to_numpy())
                allresults.append({'arm':arm,'model':name,'selected':name==winner,'budget':budget,'n':len(p),'contacts':int(mask.sum()),'incremental_visits_per_eligible_customer':value,'policy_total_visit_probability':float(control.mean()+value),'ipw_incremental_visits':float(np.mean(mask*ipw)),'auuc_ipw':auuc,'qini_ipw':qini,**interval(boots)})
                if name in [winner,'response','random','uncertainty_aware']:
                    for response_value in [1,10,50]:
                        for cost in [.001,.01,.05]:scenario.append({'arm':arm,'model':name,'budget':budget,'assumed_value_per_incremental_visit':response_value,'assumed_contact_cost':cost,'expected_net_scenario_per_customer':value*response_value-mask.mean()*cost,'interpretation':'hypothetical value of a visit, not revenue/profit','lower':np.quantile(boots,.025)*response_value-mask.mean()*cost,'upper':np.quantile(boots,.975)*response_value-mask.mean()*cost})
        contrast=(select(p[winner],.2,p.customer)-select(p.response,.2,p.customer))*score
        d=[float(np.asarray(contrast)[i].mean()) for i in indices];c={'arm':arm,'selected_learner':winner,'difference_incremental_visit_policy_value':float(contrast.mean()),**interval(d),'bootstrap_one_sided_p':float((1+np.sum(np.asarray(d)<=0))/(len(d)+1)),'meaningful_effect':.005}
        if tag=='mens':primary=c
        dump(DOC/f'{tag.upper()}_POLICY_CONTRAST.json',c)
        # Secondary outcomes retain randomized IPW, never use visit outcome regression for spend.
        secondary=[]
        for endpoint in ['conversion','spend']:
            y=p[endpoint].to_numpy();z=p.t.to_numpy()*y/.5-(1-p.t.to_numpy())*y/.5
            for name in [winner,'response','random']:
                v=select(strategies[name],.2,p.customer)*z;secondary.append({'endpoint':endpoint,'model':name,'budget':.2,'ipw_incremental_per_customer':float(v.mean()),**interval([float(v[i].mean()) for i in indices]),'scope':'secondary; ranking trained for visits, not endpoint-specific optimum'})
        csv(DOC/f'{tag.upper()}_SECONDARY_OUTCOMES.csv',secondary)
        records.extend([read(PRIVATE/f'{tag}_final_{seed}/fit_record.json')|{'study':'causal_final','arm':arm} for seed in [17,43]])
        # Full-sample final ATE and uncertainty, and development-independent saved score evidence.
        dump(DOC/f'{tag.upper()}_ATE.json',{'visit_aipw':float(score.mean()),'visit_ipw':randomATE,**interval([float(score[i].mean()) for i in indices]),'n':len(p),'treated_n':int(p.t.sum()),'control_n':int((1-p.t).sum())})
        p=p.assign(aipw_visit=score,ipw_visit=ipw,chosen_score=p[winner],uncertainty_score=strategies['uncertainty_aware']);csv(PRIVATE/f'{tag}_evaluation.csv',p)
    csv(DOC/'CAUSAL_UPLIFT_RESULTS.csv',allresults);csv(DOC/'UPLIFT_CURVES.csv',curves);csv(DOC/'POLICY_VALUE_SCENARIOS.csv',scenario);dump(OUT/'causal_final_inventory.json',records)
    dump(DOC/'CAUSAL_PRIMARY_HYPOTHESIS.json',primary);print('Independent randomized policy evaluation complete',flush=True)

if __name__=='__main__':
    with threadpool_limits(2):develop() if sys.argv[-1]=='develop' else evaluate()

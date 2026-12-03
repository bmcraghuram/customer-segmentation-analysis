"""Exploratory, matched decision uncertainty and exact bounded knapsack."""
import time
import numpy as np
import pandas as pd
from ..config import RUN
from ..io import csv,dump
from ..metrics import BUDGETS,targeting
from .common import OUT,DOC

def greedy(p,cost_cents,value_cents,budget_cents,count_cap,penalty=None):
    p=np.asarray(p);c=np.asarray(cost_cents);v=p*value_cents-c
    adjusted=v if penalty is None else v-np.asarray(penalty)
    order=np.lexsort((np.arange(len(p)),-adjusted/np.maximum(c,1)));chosen=[];spend=0
    for i in order:
        if len(chosen)>=count_cap:break
        if adjusted[i]<=0 or spend+c[i]>budget_cents:continue
        chosen.append(int(i));spend+=int(c[i])
    return chosen

def exact(p,cost_cents,value_cents,budget_cents,count_cap):
    """0-1 dynamic programming, integer cents, at most K contacts.

    Two-dimensional DP plus compact per-item predecessor decisions. Nonpositive
    objective items never need selection. Hard limits bound CPU/RAM usage.
    """
    p=np.asarray(p,float);cost=np.asarray(cost_cents)
    if p.ndim!=1 or len(p)>100 or len(cost)!=len(p) or not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError('Invalid bounded instance')
    if not np.issubdtype(cost.dtype,np.integer) or (cost<0).any():raise ValueError('Costs must be nonnegative integer cents')
    if not all(isinstance(v,(int,np.integer)) and not isinstance(v,bool) for v in [value_cents,budget_cents,count_cap]) or value_cents<0:raise ValueError('Value, budget and contact cap must be nonnegative integers')
    if not 0<=budget_cents<=20000 or not 0<=count_cap<=100:raise ValueError('Exact solver resource bound')
    cap=min(count_cap,len(p));budget=int(budget_cents);values=p*value_cents-cost
    dp=np.full((cap+1,budget+1),-np.inf);dp[0,:]=0
    take=np.zeros((len(p),cap+1,budget+1),dtype=bool)
    for i,(c,v) in enumerate(zip(cost,values)):
        if c>budget or v<=0:continue
        # Reverse K ensures each item is used once, including zero-cost items.
        for k in range(min(i+1,cap),0,-1):
            cand=dp[k-1,:budget+1-c]+v;old=dp[k,c:];better=cand>old+1e-10
            old[better]=cand[better];take[i,k,c:]=better
    flat=np.argmax(dp);k,b=np.unravel_index(flat,dp.shape);chosen=[]
    for i in range(len(p)-1,-1,-1):
        if k and take[i,k,b]:chosen.append(i);b-=int(cost[i]);k-=1
    return list(reversed(chosen))

def run():
    primary=pd.read_csv(RUN/'predictions'/'primary_calibrated.csv').sort_values('row_key').reset_index(drop=True)
    raw=pd.read_csv(RUN/'predictions'/'mixed_logistic.csv').set_index('row_key').loc[primary.row_key].p.to_numpy()
    u=pd.read_csv(RUN/'bootstrap_disagreement.csv').set_index('row_key').loc[primary.row_key]['std'].to_numpy()
    y=primary.y.to_numpy();p=primary.p.to_numpy();keys=primary.row_key.to_numpy();groups=primary.group_key.to_numpy()
    rankings={'raw':raw,'calibrated':p,'uncertainty_aware':p-u,'random':np.random.default_rng(71).random(len(p))}
    rng=np.random.default_rng(31415);unique=np.unique(groups);lookup=[np.flatnonzero(groups==g) for g in unique];draws=[np.concatenate([lookup[j] for j in rng.integers(len(unique),size=len(unique))]) for _ in range(1000)]
    intervals=[]
    for name,score in rankings.items():
        for fraction in BUDGETS:
            point=targeting(y,score,fraction,keys);lifts=[];captures=[];delta_lift=[];delta_capture=[]
            for idx in draws:
                if not y[idx].sum():continue
                r=targeting(y[idx],score[idx],fraction,keys[idx]);base=targeting(y[idx],p[idx],fraction,keys[idx]);lifts.append(r['lift_at_k']);captures.append(r['recall_at_k']);delta_lift.append(r['lift_at_k']-base['lift_at_k']);delta_capture.append(r['recall_at_k']-base['recall_at_k'])
            intervals.append({'strategy':name,'scope':'exploratory_original_holdout','bootstrap_unit':'primary predictor profile group','draws':len(lifts),**point,'lift_lower':float(np.quantile(lifts,.025)),'lift_upper':float(np.quantile(lifts,.975)),'capture_lower':float(np.quantile(captures,.025)),'capture_upper':float(np.quantile(captures,.975)),'paired_lift_delta_lower':float(np.quantile(delta_lift,.025)),'paired_lift_delta_upper':float(np.quantile(delta_lift,.975)),'paired_capture_delta_lower':float(np.quantile(delta_capture,.025)),'paired_capture_delta_upper':float(np.quantile(delta_capture,.975))})
    csv(DOC/'TARGETING_UNCERTAINTY.csv',intervals)
    grid=[];sets={}
    for value in [10,25,50]:
        for cost in [1,2,5]:
            for fraction in BUDGETS:
                for strategy in ['fixed_budget','cost_sensitive','uncertainty_aware']:
                    utility=p*value-cost-(u*value if strategy=='uncertainty_aware' else 0)
                    order=np.lexsort((keys,-(p if strategy=='fixed_budget' else utility)))
                    if strategy!='fixed_budget':order=order[utility[order]>0]
                    idx=order[:int(len(p)*fraction)];selected=set(idx);key=(strategy,fraction)
                    previous=sets.get(key,selected);jaccard=len(previous&selected)/max(len(previous|selected),1);sets[key]=selected
                    grid.append({'strategy':strategy,'assumed_response_value':value,'assumed_contact_cost':cost,'budget':fraction,'contacts':len(idx),'response_capture':float(y[idx].sum()/y.sum()),'precision':float(y[idx].mean()) if len(idx) else 0.,'hypothetical_expected_net_value':float(np.sum(p[idx]*value-cost)),'contact_spend':float(len(idx)*cost),'jaccard_vs_previous_grid_setting':jaccard,'scope':'hypothetical_associational_scenario'})
    csv(DOC/'DECISION_COST_VALUE_SENSITIVITY.csv',grid)
    p80=p[:80];costs=np.random.default_rng(701).integers(50,501,size=80);comparisons=[]
    for value in [1000,2500,5000]:
        for budget in [2000,4000,8000]:
            for cap in [10,20,40]:
                t=time.perf_counter();optimal=exact(p80,costs,value,budget,cap);seconds=time.perf_counter()-t;heuristic=greedy(p80,costs,value,budget,cap)
                objective=lambda idx:float(np.sum(p80[idx]*value-costs[idx]))
                ov,gv=objective(optimal),objective(heuristic)
                if gv>ov+1e-6:raise AssertionError('Greedy exceeds exact optimum')
                comparisons.append({'assumed_value_cents':value,'budget_cents':budget,'contact_cap':cap,'n':80,'exact_objective_cents':ov,'greedy_objective_cents':gv,'absolute_gap_cents':ov-gv,'relative_gap':(ov-gv)/max(abs(ov),1e-9),'exact_spend_cents':int(costs[optimal].sum()),'greedy_spend_cents':int(costs[heuristic].sum()),'exact_contacts':len(optimal),'greedy_contacts':len(heuristic),'selected_set_jaccard':len(set(optimal)&set(heuristic))/max(len(set(optimal)|set(heuristic)),1),'exact_seconds':seconds})
    csv(OUT/'exact_optimization_inputs.csv',{'row_key':keys[:80],'p':p80,'cost_cents':costs})
    csv(DOC/'EXACT_VS_GREEDY_OPTIMIZATION.csv',comparisons)
    print('decision uncertainty and exact optimization complete',flush=True)

if __name__=='__main__':run()

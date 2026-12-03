"""Randomized-data decision evidence; no cross-dataset financial joins."""
import numpy as np
import pandas as pd
from .common import OUT,DOC,preserve
from .data import hillstrom
from .statistics import select,cluster_draws,interval
from ..followup.decision import greedy,exact
from ..io import csv,dump,read

def run():
    preserve();frame,_=hillstrom();costs=frame.set_index('customer').history.map(lambda v:1+int(min(4,np.floor(np.log1p(v)/2))))
    rows=[];instances=[]
    for arm in ['mens','womens']:
        p=pd.read_csv(OUT/'hillstrom_private'/f'{arm}_evaluation.csv').sort_values('customer').reset_index(drop=True);p['cost_cents']=p.customer.map(costs);c=p.cost_cents.to_numpy(int);tau=p.chosen_score.to_numpy();n=len(p);aipw=p.aipw_visit.to_numpy();draws=list(cluster_draws(p.group))
        masks={}
        for value in [1,10,50]:
            for fraction in [.1,.2,.3]:
                budget=int(round(n*fraction*2));cap=int(n*fraction)
                candidates={'uplift_ranking':np.flatnonzero(select(tau,fraction,p.customer)),'response_ranking':np.flatnonzero(select(p.response,fraction,p.customer)),'cost_greedy':greedy(np.clip(tau,0,1),c,int(value*100),budget,cap),'uncertainty_cost_greedy':greedy(np.clip(p.uncertainty_score.to_numpy(),0,1),c,int(value*100),budget,cap)}
                for name,ids in candidates.items():
                    # Ranking comparators must obey the same actual cost and count caps.
                    feasible=[];spent=0
                    for i in sorted(ids,key=lambda i:(-(tau[i] if name!='response_ranking' else p.response.iloc[i]),p.customer.iloc[i])):
                        if spent+c[i]<=budget and len(feasible)<cap:feasible.append(i);spent+=int(c[i])
                    mask=np.zeros(n);mask[feasible]=1;influence=mask*aipw;boots=[float(influence[idx].mean()) for idx in draws]
                    previous=masks.get((name,fraction));chosen=set(feasible);jaccard=len(chosen&previous)/max(1,len(chosen|previous)) if previous is not None else None;masks[(name,fraction)]=chosen
                    rows.append({'arm':arm,'strategy':name,'fraction_cap':fraction,'n':n,'assumed_value_per_incremental_visit':value,'budget_cents':budget,'spend_cents':spent,'contacts':len(feasible),'aipw_incremental_visits_per_customer':float(influence.mean()),'scenario_net_per_customer':float(influence.mean()*value-spent/100/n),'selected_set_jaccard_previous_value':jaccard,'lower':float(np.quantile(boots,.025)),'upper':float(np.quantile(boots,.975)),'scope':'equal actual cost/count constraints; assumptions, not realized profit'})
        small=p.iloc[:80];tau=np.clip(small.chosen_score.to_numpy(),0,1);cc=small.cost_cents.to_numpy(int)
        for value in [100,1000,5000]:
            for budget in [100,200,400]:
                for cap in [10,20,40]:
                    g=greedy(tau,cc,value,budget,cap);e=exact(tau,cc,value,budget,cap);objective=tau*value-cc;den=float(objective[e].sum());gval=float(objective[g].sum());mask=np.zeros(80);mask[e]=1
                    instances.append({'arm':arm,'n':80,'assumed_value_cents':value,'budget_cents':budget,'count_cap':cap,'greedy_objective_cents':gval,'exact_objective_cents':den,'relative_gap':max(0,(den-gval)/max(abs(den),1e-12)),'exact_contacts':len(e),'exact_spend':int(cc[e].sum()),'heldout_ipw_incremental_visits_per_customer':float(np.mean(mask*small.ipw_visit.to_numpy())),'caveat':'80-customer subset; very noisy randomized policy estimate, not individually observed causal effects'})
        csv(OUT/'hillstrom_private'/f'{arm}_exact_instance.csv',small[['customer','group','chosen_score','cost_cents','aipw_visit','ipw_visit']])
    csv(DOC/'CAUSAL_COST_CONSTRAINED_POLICY.csv',rows);csv(DOC/'CAUSAL_EXACT_VS_GREEDY.csv',instances)
    dump(DOC/'CROSS_DATASET_VALUE_INTEGRATION.json',{'status':'not_identifiable_from_available_disconnected_datasets','retail':'finite-horizon gross GBP predictions','hillstrom':'two-week randomized visits/conversion/spend','implementation':'generic budget/value/cost interface, evaluated within each compatible dataset only','blocker':'No common customer identifiers, randomized treatment or aligned value measurement across Retail II and Hillstrom. No joined validated pipeline or transferred GBP weights.'})
    print('Causal constrained policies and exact optimization complete',len(instances),flush=True)

if __name__=='__main__':run()

"""Associational response-value scenarios; no causal revenue claims."""
import numpy as np
from pydantic import BaseModel,Field

class Scenario(BaseModel):
    response_value: float=Field(default=25,gt=0,le=1_000_000)
    contact_cost: float=Field(default=2,ge=0,le=1_000_000)
    budget_fraction: float=Field(default=.2,gt=0,le=1)
    total_budget: float | None=Field(default=None,ge=0,le=1_000_000)
    uncertainty_penalty: float=Field(default=0,ge=0,le=5)

def optimize(probabilities,keys,scenario,costs=None,uncertainty=None):
    p=np.asarray(probabilities,float);keys=np.asarray(keys)
    c=np.full(len(p),scenario.contact_cost) if costs is None else np.asarray(costs,float)
    if len(c)!=len(p) or not np.isfinite(c).all() or (c<0).any():raise ValueError("Invalid costs")
    u=np.zeros(len(p)) if uncertainty is None else np.asarray(uncertainty,float)
    value=p*scenario.response_value-c
    priority=(value-scenario.uncertainty_penalty*u*scenario.response_value)/np.maximum(c,.01)
    order=np.lexsort((keys,-priority));k=int(len(p)*scenario.budget_fraction)
    selected=[];spent=0.
    for idx in order:
        if len(selected)>=k:break
        if value[idx]<=0:continue
        if scenario.total_budget is not None and spent+c[idx]>scenario.total_budget+1e-9:continue
        selected.append(int(idx));spent+=float(c[idx])
    return {"selected_indices":selected,"contacts":len(selected),"contact_spend":spent,
        "expected_responses":float(p[selected].sum()),"hypothetical_net_value":float(value[selected].sum()),
        "method":"greedy benefit-cost heuristic with count and monetary constraints; no optimality claim",
        "assumptions":"Response value is hypothetical; no incremental profit or causal uplift interpretation"}

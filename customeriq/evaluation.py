import time
import warnings
import numpy as np
import pandas as pd
from scipy.special import xlogy
from sklearn.metrics import average_precision_score,brier_score_loss,roc_auc_score
from sklearn.linear_model import LogisticRegression
from .config import RUN,HANDOFF
from .io import dump,read,csv,sha
from .data import audit_and_split,engineer,BEHAVIOR,SPEND
from .models import System,CLASSICAL,MODERN
from .research import freeze,grouped_split,selected_configs,events
from .metrics import metrics,targeting,BUDGETS,paired_bootstrap,drift
from .calibration import Calibrator
from .artifacts import export,PortableSystem

def entropy(p):
    p=np.clip(p,1e-8,1-1e-8)
    return -p*np.log(p)-(1-p)*np.log1p(-p)

def evaluate():
    frozen=freeze()
    if (RUN/"evaluation_complete.json").exists():raise RuntimeError("Holdout already evaluated; regenerate reports only, do not tune")
    if (RUN/"holdout_opening.json").exists():
        return resume_postprocessing(frozen)
    data=audit_and_split();dev=data[data.partition=="development"].reset_index(drop=True);test=data[data.partition=="holdout"].reset_index(drop=True)
    train_idx,stop_idx=grouped_split(dev,17)
    train,stop=dev.iloc[train_idx],dev.iloc[stop_idx]
    systems={};registry={};reconstruction=[]
    # All final fits and artifact checks complete before first holdout prediction.
    for row in frozen["eligible_models"]:
        name,cfg=row["name"],int(row["config"])
        start=time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            system=System(name,cfg,17).fit(train,stop)
        systems[name]=system
        entry=export(system,RUN/"models"/name)
        registry[name]=entry|{"name":name,"config":cfg,"fit_seconds":time.perf_counter()-start,"warnings":list(set(str(w.message) for w in caught)),"train_n":len(train),"stop_n":len(stop)}
        try:
            restored=PortableSystem(RUN/entry["directory"],entry["system_sha256"])
            error=float(np.max(np.abs(restored.predict(stop)-system.predict(stop))))
            reconstruction.append({"model":name,"status":"passed" if error<1e-5 else "failed","max_abs_probability_error":error})
        except Exception as e:reconstruction.append({"model":name,"status":"blocked","reason":f"{type(e).__name__}: {e}"})
        events("final_fit",name=name,seconds=round(registry[name]["fit_seconds"],2))
    winner=frozen["winner"]
    if not any(r["model"]==winner and r["status"]=="passed" for r in reconstruction):
        dump(RUN/"serialization_results.json",reconstruction)
        raise RuntimeError("Selected model cannot be safely reconstructed; fix adapter without changing scientific selection")
    dump(RUN/"registry.json",{"version":1,"primary_model":winner,"models":registry,"freeze_sha256":sha(RUN/"selection_freeze.json")})
    dump(RUN/"serialization_results.json",reconstruction)
    cal=Calibrator.restore(read(RUN/"calibrator.json"))
    dump(RUN/"holdout_opening.json",{"opened_utc":pd.Timestamp.now(tz="UTC").isoformat(),"freeze_sha256":sha(RUN/"selection_freeze.json"),"rule":"No model/threshold changes after this event"})
    y=test.Response.to_numpy();rows=[];predictions={}
    for name,system in systems.items():
        p=system.predict(test);predictions[name]=p
        csv(RUN/"predictions"/(name+".csv"),{"row_key":test.row_key,"group_key":test.group_key,"y":y,"p":p})
        rows.append({"name":name,"calibration":"none","evaluation":"locked_holdout",**metrics(y,p)})
    pcal=cal.predict(predictions[winner]);predictions["primary_calibrated"]=pcal
    rows.append({"name":"primary_calibrated","calibration":frozen["calibration"],"evaluation":"locked_holdout",**metrics(y,pcal)})
    csv(RUN/"predictions"/"primary_calibrated.csv",{"row_key":test.row_key,"group_key":test.group_key,"y":y,"p":pcal})
    csv(HANDOFF/"RESPONSE_MODEL_RESULTS.csv",rows)
    devsummary=pd.read_csv(RUN/"development_summary.csv")
    comparison=pd.DataFrame(rows).merge(devsummary,left_on="name",right_on="name",how="left")
    # Keep selected configuration, not duplicate final scores for both development configs.
    eligible={(r["name"],int(r["config"])) for r in frozen["eligible_models"]}
    comparison=comparison[[pd.isna(r.config) or (r["name"],int(r.config)) in eligible for _,r in comparison.iterrows()]]
    csv(HANDOFF/"MODEL_COMPARISON.csv",comparison)
    csv(HANDOFF/"NEURAL_MODEL_EVALUATION.csv",[r|{"implementation":"DreamQuark PyTorch reproduction; NOT official Google TabNet" if r["name"]=="TabNet" else "official author package" if r["name"] in ["FTTransformer","TabM","RealMLP"] else "custom residual MLP"} for r in rows if r["name"] in MODERN or r["name"].startswith("ResidualMLP")])
    stats={"primary_contrast":"hybrid_hard minus direct logistic","inference_scope":"single public retrospective dataset; grouped paired bootstrap; secondary contrasts exploratory","multiple_testing":"Only H1 designated confirmatory; other questions descriptive/exploratory, no unadjusted multiple significance claims","contrasts":{}}
    for name in predictions:
        if name=="logistic":continue
        stats["contrasts"][name]=paired_bootstrap(y,predictions[name],predictions["logistic"],groups=test.group_key)
    stats["primary_model_intervals"]=bootstrap_intervals(y,pcal,test.group_key.to_numpy())
    stats["calibration_brier_delta"]=float(brier_score_loss(y,pcal)-brier_score_loss(y,predictions[winner]))
    dump(HANDOFF/"STATISTICAL_ANALYSIS.json",stats)
    decision_and_selectivity(dev,test,systems,predictions,cal)
    robustness(dev,test,systems,predictions,frozen)
    explain_and_subgroups(dev,test,systems,predictions,winner)
    segment_holdout(test)
    contrasts=["rfm_logistic","mixed_logistic","hybrid_hard","hybrid_soft","hybrid_embedding","ResidualMLP_weighted","ResidualMLP_focal","ResidualMLP_balanced_sampling"]
    csv(HANDOFF/"ABLATION_RESULTS.csv",[{"comparison":name+" vs logistic","scope":"fixed holdout exploratory","ap_delta":float(average_precision_score(y,predictions[name])-average_precision_score(y,predictions["logistic"])),"brier_delta":float(brier_score_loss(y,predictions[name])-brier_score_loss(y,predictions["logistic"]))} for name in contrasts if name in predictions])
    dump(RUN/"evaluation_complete.json",{"winner":winner,"holdout_n":len(test),"models":list(systems),"completed_utc":pd.Timestamp.now(tz="UTC").isoformat()})
    events("holdout_evaluation_complete",winner=winner,n=len(test))

def bootstrap_intervals(y,p,groups,draws=1000):
    rng=np.random.default_rng(31415);unique=np.unique(groups);lookup=[np.flatnonzero(groups==g) for g in unique];out={"average_precision":[],"roc_auc":[],"brier":[]}
    for _ in range(draws):
        idx=np.concatenate([lookup[i] for i in rng.integers(len(unique),size=len(unique))]);a,b=y[idx],p[idx]
        if len(np.unique(a))<2:continue
        out["average_precision"].append(average_precision_score(a,b));out["roc_auc"].append(roc_auc_score(a,b));out["brier"].append(brier_score_loss(a,b))
    return {k:{"lower":float(np.quantile(v,.025)),"upper":float(np.quantile(v,.975)),"draws":len(v)} for k,v in out.items()}

def decision_and_selectivity(dev,test,systems,predictions,cal):
    from .optimization import Scenario,optimize
    y=test.Response.to_numpy();rows=[];winner=read(RUN/"selection_freeze.json")["winner"]
    # Bootstrap uncertainty from a fixed simple model; do not imply full-model Bayesian uncertainty.
    rng=np.random.default_rng(771);a,b=grouped_split(dev,17);train,stop=dev.iloc[a],dev.iloc[b];ensemble=[]
    for seed in range(10):
        idx=rng.integers(len(train),size=len(train));m=System("logistic",0,seed).fit(train.iloc[idx],stop);ensemble.append(m.predict(test))
    disagreement=np.std(ensemble,axis=0);csv(RUN/"bootstrap_disagreement.csv",{"row_key":test.row_key,"std":disagreement})
    rankings={"random":np.random.default_rng(711).random(len(y)),"rfm":predictions["rfm"],"segment":predictions["segment_rate"],"direct":predictions["logistic"],"hybrid":predictions["hybrid_hard"],"primary_calibrated":predictions["primary_calibrated"],"uncertainty_aware":predictions["primary_calibrated"]-disagreement}
    for strategy,p in rankings.items():
        for budget in BUDGETS:
            rows.append({"strategy":strategy,**targeting(y,p,budget,test.row_key)})
    csv(HANDOFF/"CAMPAIGN_OPTIMIZATION_RESULTS.csv",rows)
    p=predictions["primary_calibrated"];select=[]
    for method,uncertainty in {"entropy":entropy(p),"margin":-np.abs(p-.5),"bootstrap_logistic_disagreement":disagreement}.items():
        for coverage in [1.,.9,.75,.5]:
            idx=np.lexsort((test.row_key.to_numpy(),uncertainty))[:int(len(y)*coverage)]
            select.append({"method":method,"coverage":coverage,"retained":len(idx),"deferred":len(y)-len(idx),"error_risk":float(np.mean((p[idx]>=.5)!=y[idx])),**metrics(y[idx],p[idx])})
    # Dedicated predictor: conformal calibration split not used for fit OR stopping.
    a,b=grouped_split(dev,512);pool,conformal_cal=dev.iloc[a],dev.iloc[b];aa,bb=grouped_split(pool,918)
    cp=System(winner,int(read(RUN/"selection_freeze.json")["config"]),17).fit(pool.iloc[aa],pool.iloc[bb])
    pc=cp.predict(conformal_cal);score=np.where(conformal_cal.Response.to_numpy()==1,1-pc,pc)
    level=min(1.,np.ceil((len(score)+1)*.9)/len(score));q=float(np.quantile(score,level,method="higher"))
    pp=cp.predict(test);sets=np.column_stack([pp<=q,1-pp<=q]);covered=sets[np.arange(len(y)),y.astype(int)]
    select.append({"method":"split_conformal","coverage":1.,"retained":len(y),"empirical_set_coverage":float(covered.mean()),"mean_set_size":float(sets.sum(1).mean()),"singleton_rate":float(np.mean(sets.sum(1)==1)),"nominal_coverage":.9,"calibration_n":len(score),"quantile":q})
    csv(RUN/"conformal_predictions.csv",{"row_key":test.row_key,"y":y,"p":pp,"include_0":sets[:,0],"include_1":sets[:,1]})
    csv(HANDOFF/"SELECTIVE_PREDICTION_RESULTS.csv",select)
    scenarios=[]
    for value in [10,25,50]:
        for cost in [1,2,5]:
            result=optimize(p,test.row_key,Scenario(response_value=value,contact_cost=cost))
            result.pop("selected_indices");scenarios.append({"response_value":value,"contact_cost":cost,**result})
    variable=1+test.purchase_frequency.to_numpy()/10
    r=optimize(p,test.row_key,Scenario(total_budget=100,budget_fraction=.2),costs=variable);r.pop("selected_indices")
    scenarios.append({"response_value":25,"contact_cost":"varies: 1+frequency/10",**r})
    csv(RUN/"financial_scenarios.csv",scenarios)

def perturbations(df):
    rng=np.random.default_rng(873)
    yield "original",df.copy()
    for rate in [.1,.3,.5]:
        x=df.copy();mask=rng.random((len(x),len(BEHAVIOR)))<rate;x[BEHAVIOR]=x[BEHAVIOR].astype(float).mask(mask)
        yield f"MCAR_{rate}",engineer(x)
    for mechanism in ["MAR","MNAR"]:
        x=df.copy();prob=.1+.4*(df.total_spend>df.total_spend.median()).to_numpy() if mechanism=="MAR" else .1+.4*(df.MntWines>df.MntWines.median()).to_numpy()
        x.loc[rng.random(len(x))<prob,"MntWines"]=np.nan;yield mechanism+"_wine_missing",engineer(x)
    for level in [.1,.5]:
        x=df.copy()
        for c in BEHAVIOR:x[c]=np.maximum(0,x[c]+rng.normal(0,level*df[c].std(),len(x)))
        yield f"measurement_noise_{level}",engineer(x)
    x=df.copy();idx=rng.choice(len(x),int(.05*len(x)),replace=False);x.loc[idx,SPEND]=x.loc[idx,SPEND]*10;yield "extreme_spend_5pct_x10",engineer(x)
    x=df.copy();x[SPEND]=x[SPEND]*100;yield "spend_units_x100",engineer(x)
    x=df.copy();x["Marital_Status"]="Single";x["Education"]="PhD";yield "categorical_composition",x

def robustness(dev,test,systems,predictions,frozen):
    from .representation import Representation
    registry=read(RUN/"segment_registry.json");rep=Representation.restore(registry["representation"]);centers=np.array(registry["centers"])
    assign=lambda x:((rep.transform(x)[:,None,:]-centers[None,:,:])**2).sum(2).argmin(1)
    from sklearn.metrics import adjusted_rand_score
    original_assignment=assign(test)
    boosters=[r for r in frozen["eligible_models"] if r["name"] in ["xgboost","lightgbm","catboost","hist_boost"]]
    bestbooster=max(boosters,key=lambda r:r["mean_development_ap"])["name"]
    shortlist=list(dict.fromkeys(["logistic",bestbooster,frozen["winner"]]))
    if "mixed_logistic" in systems and "mixed_logistic" not in shortlist:shortlist.append("mixed_logistic")
    rows=[];drifts=[]
    for shift,x in perturbations(test):
        ari=float(adjusted_rand_score(original_assignment,assign(x)))
        for name in shortlist:
            p=systems[name].predict(x)
            rows.append({"model":name,"perturbation":shift,"evidence_type":"simulated_matched","segment_ari":ari,**metrics(test.Response,p)})
        for col in ["Recency","MntWines","purchase_frequency","total_spend"]:
            d=drift(dev[col],x[col]);drifts.append({"perturbation":shift,"feature":col,**d,"alert":d["psi"] is not None and (d["psi"]>.2 or abs(d["missing_delta"])>.15),"threshold_note":"illustrative .2 PSI/.15 missing change; not universal"})
    # Label and composition changes: simulated resampling, never external evidence.
    rng=np.random.default_rng(17);y=test.Response.to_numpy()
    weights=np.where(test.total_spend>dev.total_spend.median(),3.,1.);weights=weights/weights.sum()
    shifts={"customer_composition_high_spend":rng.choice(len(test),len(test),replace=True,p=weights)}
    for prevalence in [.1,.3]:
        n1=int(len(test)*prevalence);shifts[f"response_prevalence_{prevalence}"]=np.r_[rng.choice(np.where(y==1)[0],n1,replace=True),rng.choice(np.where(y==0)[0],len(test)-n1,replace=True)]
    for shift,idx in shifts.items():
        for name in shortlist:rows.append({"model":name,"perturbation":shift,"evidence_type":"simulated_cohort_resampling_with_replacement",**metrics(y[idx],predictions[name][idx])})
    for fraction in [.25,.5,1.]:
        if fraction==1.:continue
        a,b=grouped_split(dev,17);train,stop=dev.iloc[a],dev.iloc[b]
        from sklearn.model_selection import train_test_split
        idx,_=train_test_split(np.arange(len(train)),train_size=fraction,stratify=train.Response,random_state=17)
        for name in shortlist:
            cfg=int(next(r["config"] for r in frozen["eligible_models"] if r["name"]==name));s=System(name,cfg,17).fit(train.iloc[idx],stop)
            rows.append({"model":name,"perturbation":f"training_fraction_{fraction}","evidence_type":"development_subsample_matched_holdout","train_n":len(idx),**metrics(y,s.predict(test))})
    csv(HANDOFF/"ROBUSTNESS_RESULTS.csv",rows);csv(RUN/"drift_report.csv",drifts)

def explain_and_subgroups(dev,test,systems,predictions,winner):
    from .data import FEATURE_SETS
    from catboost import Pool
    system=systems[winner];a,b=grouped_split(dev,17);assessment=dev.iloc[b].copy();rng=np.random.default_rng(885)
    base=float(average_precision_score(assessment.Response,system.predict(assessment)));importance=[]
    raw_cols=BEHAVIOR if system.rep.feature_set!="mixed" else BEHAVIOR+["Income","Education","Marital_Status","Year_Birth","Kidhome","Teenhome"]
    for col in raw_cols:
        drops=[]
        for _ in range(5):
            shuffled=assessment.copy();shuffled[col]=rng.permutation(shuffled[col].to_numpy());shuffled=engineer(shuffled)
            drops.append(base-average_precision_score(shuffled.Response,system.predict(shuffled)))
        importance.append({"feature":col,"mean_ap_drop":float(np.mean(drops)),"sd_ap_drop":float(np.std(drops)),"scope":"development stopping subset; descriptive"})
    csv(RUN/"permutation_importance.csv",importance)
    pdp=[]
    for col in ["Recency","MntWines"]:
        for value in np.quantile(dev[col],[.1,.25,.5,.75,.9]):
            x=assessment.copy();x[col]=value;p=system.predict(engineer(x));pdp.append({"feature":col,"value":float(value),"mean_probability":float(p.mean()),"caveat":"PDP can construct implausible combinations; association only"})
    csv(RUN/"partial_dependence.csv",pdp)
    if "catboost" in systems:
        s=systems["catboost"];x=s.rep.transform(test)
        shap=s.model.get_feature_importance(Pool(x),type="ShapValues")
        csv(RUN/"catboost_treeshap.csv",pd.DataFrame(shap,columns=s.rep.numeric+["expected_value"]).assign(row_key=test.row_key))
    y=test.Response.to_numpy();p=predictions["primary_calibrated"];rows=[]
    for column in ["Education","Marital_Status","Kidhome"]:
        for group in sorted(test[column].astype(str).unique()):
            idx=np.flatnonzero(test[column].astype(str).to_numpy()==group);n=len(idx);pos=int(y[idx].sum())
            targeting_idx=np.lexsort((test.row_key.to_numpy(),-p))[:int(.2*len(p))]
            row={"attribute":column,"group":group,"n":n,"positives":pos,"targeting_rate_global_top20":float(np.isin(idx,targeting_idx).mean()),"adequate":n>=30 and pos>=5 and n-pos>=5}
            if row["adequate"]:
                row.update(metrics(y[idx],p[idx]));ci=bootstrap_intervals(y[idx],p[idx],test.group_key.iloc[idx].to_numpy(),draws=300);row["ap_lower"]=ci["average_precision"]["lower"];row["ap_upper"]=ci["average_precision"]["upper"]
            else:row["limitation"]="insufficient n or class denominator; unstable predictive metrics suppressed"
            rows.append(row)
    csv(HANDOFF/"SUBGROUP_ANALYSIS.csv",rows)
    probs=np.column_stack([v for name,v in predictions.items() if name not in ["rfm","prevalence","segment_rate","primary_calibrated"]])
    csv(RUN/"model_disagreement.csv",{"row_key":test.row_key,"std_across_models":probs.std(1),"range_across_models":np.ptp(probs,axis=1)})

def segment_holdout(test):
    from .representation import Representation
    registry=read(RUN/"segment_registry.json");rep=Representation.restore(registry["representation"]);x=rep.transform(test);centers=np.array(registry["centers"])
    distances=((x[:,None,:]-centers[None,:,:])**2).sum(2);labels=distances.argmin(1);ordered=np.sort(distances,axis=1)
    uncertainty=1-(ordered[:,1]-ordered[:,0])/np.maximum(ordered[:,1],1e-8)
    csv(RUN/"holdout_segments.csv",{"row_key":test.row_key,"segment":labels,"assignment_uncertainty":uncertainty})
    rows=[]
    p=pd.read_csv(RUN/"predictions"/"primary_calibrated.csv").set_index("row_key").loc[test.row_key].p.to_numpy()
    for label in range(3):
        part=test[labels==label];rows.append({"segment":label,"n":len(part),"mean_spend":float(part.total_spend.mean()),"mean_recency":float(part.Recency.mean()),"mean_frequency":float(part.purchase_frequency.mean()),"response_rate":float(part.Response.mean()),**metrics(part.Response,p[labels==label])})
    csv(RUN/"heldout_segment_profiles.csv",rows)

def resume_postprocessing(frozen):
    """Resume software-failed postprocessing without retraining/reselecting models."""
    if not (HANDOFF/"STATISTICAL_ANALYSIS.json").exists():raise RuntimeError("Interrupted before statistical checkpoint; inspect release, do not retune")
    data=audit_and_split();dev=data[data.partition=="development"].reset_index(drop=True);test=data[data.partition=="holdout"].reset_index(drop=True)
    registry=read(RUN/"registry.json");systems={};predictions={}
    for name,entry in registry["models"].items():
        saved=pd.read_csv(RUN/"predictions"/(name+".csv")).set_index("row_key").loc[test.row_key]
        predictions[name]=saved.p.to_numpy()
        if entry["format"]!="research_only":systems[name]=PortableSystem(RUN/entry["directory"],entry["system_sha256"])
    predictions["primary_calibrated"]=pd.read_csv(RUN/"predictions"/"primary_calibrated.csv").set_index("row_key").loc[test.row_key].p.to_numpy()
    robustness(dev,test,systems,predictions,frozen)
    explain_and_subgroups(dev,test,systems,predictions,frozen["winner"])
    segment_holdout(test)
    y=test.Response.to_numpy();contrasts=["rfm_logistic","mixed_logistic","hybrid_hard","hybrid_soft","hybrid_embedding","ResidualMLP_weighted","ResidualMLP_focal","ResidualMLP_balanced_sampling"]
    csv(HANDOFF/"ABLATION_RESULTS.csv",[{"comparison":name+" vs logistic","scope":"fixed holdout exploratory","ap_delta":float(average_precision_score(y,predictions[name])-average_precision_score(y,predictions["logistic"])),"brier_delta":float(brier_score_loss(y,predictions[name])-brier_score_loss(y,predictions["logistic"]))} for name in contrasts if name in predictions])
    dump(RUN/"evaluation_complete.json",{"winner":frozen["winner"],"holdout_n":len(test),"models":list(registry["models"]),"completed_utc":pd.Timestamp.now(tz="UTC").isoformat(),"resume_note":"Postprocessing resumed after pandas 3 strict integer-column assignment failed in MCAR perturbation generation; original frozen holdout predictions unchanged"})
    events("holdout_postprocessing_complete",winner=frozen["winner"],n=len(test))

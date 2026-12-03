"""Staged, resumable research. Selection never reads holdout outcomes."""
import os
os.environ.setdefault("OMP_NUM_THREADS","2")
os.environ.setdefault("MKL_NUM_THREADS","2")
import time
import traceback
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score
from .config import RUN,HANDOFF,ROOT
from .io import dump,read,csv,sha
from .data import audit_and_split
from .models import CLASSICAL,MODERN,MATCHED,System
from .metrics import metrics

def grouped_split(df,seed=17,folds=5):
    return next(StratifiedGroupKFold(folds,shuffle=True,random_state=seed).split(df,df.Response,df.group_key))

def events(event,**values):
    import json
    RUN.mkdir(parents=True,exist_ok=True)
    line={"event":event,"utc":pd.Timestamp.now(tz="UTC").isoformat(),**values}
    with (RUN/"experiments.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps(line,default=str)+"\n")
    print(event,values,flush=True)

def develop():
    if (RUN/"selection_freeze.json").exists():raise RuntimeError("Selection frozen: use a new version for exploratory extensions")
    data=audit_and_split(); dev=data[data.partition=="development"].reset_index(drop=True)
    split_records=[]
    for seed in [17,43,89]:
        for fold,(tr,va) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=seed).split(dev,dev.Response,dev.group_key)):
            for idx in va:split_records.append({"row_key":dev.row_key.iloc[idx],"seed":seed,"fold":fold})
    csv(RUN/"development_folds.csv",split_records)
    protocol_hash=sha(HANDOFF/"MODEL_SELECTION_PROTOCOL.md")
    candidates=[(name,cfg) for name in CLASSICAL+MODERN+MATCHED for cfg in (range(2) if name in CLASSICAL else [0])]
    dump(RUN/"candidate_inventory.json",{"protocol_sha256":protocol_hash,"candidates":candidates})
    for name,cfg in candidates:
        for seed in [17,43,89]:
            for fold,(tr,va) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=seed).split(dev,dev.Response,dev.group_key)):
                tag=f"{name}__{cfg}__{seed}__{fold}"
                path=RUN/"development"/(tag+".json")
                if path.exists():
                    if read(path)["protocol_sha256"]!=protocol_hash:raise RuntimeError("Protocol changed during resumable run")
                    continue
                a,b=grouped_split(dev.iloc[tr],seed)
                train,stop=dev.iloc[tr[a]],dev.iloc[tr[b]]
                start=time.perf_counter()
                result={"name":name,"config":cfg,"seed":seed,"fold":fold,"protocol_sha256":protocol_hash,"train_n":len(train),"stop_n":len(stop),"validation_n":len(va)}
                try:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        system=System(name,cfg,seed).fit(train,stop)
                        p=system.predict(dev.iloc[va])
                    if not np.isfinite(p).all():raise ValueError("Nonfinite probabilities")
                    result.update(status="passed",metrics=metrics(dev.Response.iloc[va],p),warnings=list(dict.fromkeys(str(w.message) for w in caught)))
                    result["model_parameters"]=system.model.get_params() if hasattr(system.model,"get_params") and name!="TabNet" else {"architecture":name}
                    # Some third-party params contain callables: stringify configuration only.
                    result["model_parameters"]={k:v if isinstance(v,(str,int,float,bool,type(None))) and not (isinstance(v,float) and not np.isfinite(v)) else str(v) for k,v in result["model_parameters"].items()}
                    if hasattr(system.model,"history"):
                        history=system.model.history
                        result["convergence_history"]=history.history if hasattr(history,"history") else history
                    if hasattr(system.model,"n_iter_"):result["iterations"]=np.asarray(system.model.n_iter_).tolist()
                    csv(RUN/"development"/(tag+".csv"),{"row_key":dev.row_key.iloc[va].to_numpy(),"group_key":dev.group_key.iloc[va].to_numpy(),"y":dev.Response.iloc[va].to_numpy(),"p":p})
                except Exception as exc:
                    result.update(status="failed",error=f"{type(exc).__name__}: {exc}",traceback=traceback.format_exc())
                result["seconds"]=time.perf_counter()-start
                dump(path,result);events("development_fit",name=name,config=cfg,seed=seed,fold=fold,status=result["status"],seconds=round(result["seconds"],2))
    summarize_development()

def summarize_development():
    rows=[]
    for path in sorted((RUN/"development").glob("*.json")):
        r=read(path)
        rows.append({k:r[k] for k in ["name","config","seed","fold","status","seconds"]}|r.get("metrics",{})|{"error":r.get("error","")})
    csv(HANDOFF/"EXPERIMENT_INVENTORY.csv",rows)
    frame=pd.DataFrame(rows);good=frame[frame.status=="passed"]
    summaries=[]
    for (name,cfg),g in good.groupby(["name","config"]):
        if len(g)!=9:continue
        summaries.append({"name":name,"config":int(cfg),"mean_development_ap":float(g.average_precision.mean()),"sd_fold_ap":float(g.average_precision.std()),
            "mean_development_brier":float(g.brier.mean()),"mean_fit_seconds":float(g.seconds.mean()),"completed_fits":len(g)})
    csv(RUN/"development_summary.csv",summaries)
    events("development_complete",eligible_configurations=len(summaries),fits=len(rows),failed=int((frame.status=="failed").sum()))

def selected_configs():
    df=pd.read_csv(RUN/"development_summary.csv")
    selected=df.sort_values(["mean_development_ap","mean_development_brier","mean_fit_seconds"],ascending=[False,True,True]).groupby("name",sort=False).head(1)
    return selected

def oof(name,cfg,seed=17):
    return pd.concat([pd.read_csv(RUN/"development"/f"{name}__{cfg}__{seed}__{fold}.csv") for fold in range(3)]).sort_values("row_key").reset_index(drop=True)

def freeze():
    from .calibration import Calibrator
    from sklearn.metrics import brier_score_loss
    if (RUN/"selection_freeze.json").exists():return read(RUN/"selection_freeze.json")
    selected=selected_configs()
    best=float(selected.mean_development_ap.max())
    near=selected[selected.mean_development_ap>=best-.005]
    winner=near.sort_values(["mean_development_brier","mean_fit_seconds"]).iloc[0]
    name,cfg=winner["name"],int(winner.config)
    pred=oof(name,cfg)
    # Shared original-covariate groups stay together in calibration assessment.
    calibration_frame=pred.rename(columns={"y":"Response"})
    a,b=grouped_split(calibration_frame,seed=221,folds=2)
    results=[]
    for method in ["none","platt","isotonic","beta"]:
        cal=Calibrator(method).fit(pred.p.iloc[a].to_numpy(),pred.y.iloc[a].to_numpy())
        p=cal.predict(pred.p.iloc[b].to_numpy())
        results.append({"method":method,"assessment":"disjoint half of development OOF; base models may share training observations across OOF halves",**metrics(pred.y.iloc[b],p)})
    csv(HANDOFF/"CALIBRATION_RESULTS.csv",results)
    chosen=min(results,key=lambda r:r["brier"])["method"]
    calibrator=Calibrator(chosen).fit(pred.p.to_numpy(),pred.y.to_numpy())
    dump(RUN/"calibrator.json",calibrator.state())
    artifact={"winner":name,"config":cfg,"calibration":chosen,"threshold":.5,"protocol_sha256":sha(HANDOFF/"MODEL_SELECTION_PROTOCOL.md"),
        "split_sha256":sha(RUN/"splits.csv"),"inventory_sha256":sha(RUN/"candidate_inventory.json"),
        "development_summary_sha256":sha(RUN/"development_summary.csv"),"eligible_models":selected.to_dict("records"),
        "frozen_utc":pd.Timestamp.now(tz="UTC").isoformat(),"holdout_opened":False}
    dump(RUN/"selection_freeze.json",artifact)
    events("selection_frozen",winner=name,config=cfg,calibration=chosen)
    return artifact

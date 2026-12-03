"""Local decision-support API. Only trusted registry artifacts can be loaded."""
from contextlib import asynccontextmanager
import io
import json
import logging
import math
import threading
import time
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from fastapi import FastAPI,HTTPException,UploadFile,File,Request
from fastapi.responses import FileResponse,Response,JSONResponse
from pydantic import BaseModel,Field,ConfigDict,StrictFloat,StrictInt
from .config import RUN,HANDOFF,SETTINGS
from .data import BEHAVIOR,DEMOGRAPHIC,engineer
from .io import read,sha
from .artifacts import PortableSystem
from .calibration import Calibrator
from .optimization import Scenario,optimize
from .representation import Representation
from .metrics import drift
from .security import Security,Principal

log=logging.getLogger("customeriq");logging.basicConfig(level=logging.INFO,format="%(message)s")
lock=threading.RLock();state={"ready":False,"error":"Research artifacts not generated"}
WEB=Path(__file__).parent/"web"

def initialize():
    state.clear();state["ready"]=False
    try:
        r=read(RUN/"registry.json");name=r["primary_model"];entry=r["models"][name]
        directory=(RUN/entry["directory"]).resolve()
        if not directory.is_relative_to((RUN/"models").resolve()):raise ValueError("Unsafe registry path")
        model=PortableSystem(directory,entry["system_sha256"])
        segment=read(RUN/"segment_registry.json")
        state.update(model=model,calibrator=Calibrator.restore(read(RUN/"calibrator.json")),name=name,
            segment=segment,segment_rep=Representation.restore(segment["representation"]),ready=True)
    except Exception as exc:
        state["error"]=str(exc);log.error('{"event":"model_load_failed","error_type":"%s"}',type(exc).__name__)

@asynccontextmanager
async def lifespan(app):
    app.state.security=Security()
    initialize();yield;state.clear()

app=FastAPI(title="CustomerIQ",version="0.3.0",description="Dataset-specific response, temporal value and randomized-marketing research.",lifespan=lifespan,docs_url=None,redoc_url=None)

from .phase3.service import install as install_phase3
install_phase3(app)

def secured_openapi():
    from fastapi.openapi.utils import get_openapi
    if app.openapi_schema:return app.openapi_schema
    schema=get_openapi(title=app.title,version=app.version,routes=app.routes)
    schema.setdefault('components',{}).setdefault('securitySchemes',{})['BearerAuth']={'type':'http','scheme':'bearer','description':'Required in production mode; locally issued high-entropy credential. Roles enforced by middleware.'}
    for path,operations in schema['paths'].items():
        if path.startswith('/api/'):
            for operation in operations.values():
                if isinstance(operation,dict):operation['security']=[{'BearerAuth':[]}]
    app.openapi_schema=schema;return schema

app.openapi=secured_openapi

@app.middleware("http")
async def limits_and_logging(request:Request,call_next):
    start=time.perf_counter()
    security=getattr(app.state,'security',None)
    if security is None:return JSONResponse({'detail':'Service initialization incomplete'},503)
    rejection=security.guard(request)
    if rejection:
        status,message=rejection
        return JSONResponse({'detail':message},status,headers={'Retry-After':'60'} if status==429 else {'WWW-Authenticate':'Bearer'} if status==401 else {})
    try:
        length=int(request.headers.get("content-length","0"))
    except ValueError:return JSONResponse({"detail":"Invalid content length"},400)
    if length<0:return JSONResponse({'detail':'Invalid content length'},400)
    if length>SETTINGS.upload_bytes:
        security.audit('request_rejected',getattr(request.state,'principal',None),request.url.path,413,request.state.request_id)
        return JSONResponse({"detail":"Request exceeds 2 MB limit"},413)
    if request.method in ["POST","PUT","PATCH"]:
        chunks=[];size=0
        async for chunk in request.stream():
            size+=len(chunk)
            if size>SETTINGS.upload_bytes:return JSONResponse({"detail":"Request exceeds 2 MB limit"},413)
            chunks.append(chunk)
        request._body=b"".join(chunks)
    try:response=await call_next(request)
    except Exception as exc:
        log.error('{"event":"request_failed","error_type":"%s"}',type(exc).__name__)
        return JSONResponse({"detail":"Request could not be completed"},500)
    response.headers["X-Content-Type-Options"]="nosniff"
    response.headers['Cache-Control']='no-store'
    response.headers['Referrer-Policy']='no-referrer'
    response.headers['X-Request-ID']=request.state.request_id
    if security.production:response.headers['Strict-Transport-Security']='max-age=31536000'
    response.headers["Content-Security-Policy"]="default-src 'self'; style-src 'self'; script-src 'self'; img-src 'self' data:; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'"
    path='/api/customer/{redacted}' if request.url.path.startswith('/api/customer/') else request.url.path[:200]
    log.info(json.dumps({"event":"request","path":path,"status":response.status_code,"milliseconds":round((time.perf_counter()-start)*1000,3)}))
    if request.url.path.startswith('/api/'):
        security.audit('request',getattr(request.state,'principal',None) or Principal('local-development','admin'),request.url.path,response.status_code,request.state.request_id)
    return response

def ready():
    if not state.get("ready"):raise HTTPException(503,"Verified model artifacts unavailable; run research and inspect registry")

def table(name):
    path=HANDOFF/name
    if not path.exists():return []
    df=pd.read_csv(path).replace([np.inf,-np.inf],np.nan)
    return df.astype(object).where(pd.notnull(df),None).to_dict("records")

def run_table(name):
    path=RUN/name
    if not path.exists():return []
    df=pd.read_csv(path).replace([np.inf,-np.inf],np.nan)
    return df.astype(object).where(pd.notnull(df),None).to_dict("records")

def query(sql,parameters=None):
    if not (RUN/"customeriq.duckdb").exists():raise HTTPException(503,"Data layer unavailable")
    with duckdb.connect(str(RUN/"customeriq.duckdb"),read_only=True) as db:
        return db.execute(sql,parameters or []).df()

class ScoreRequest(BaseModel):
    model_config=ConfigDict(extra="forbid")
    customers:list[dict[str,StrictFloat|StrictInt|str|None]]=Field(min_length=1,max_length=2000)

def validate_records(records):
    if not records or len(records)>SETTINGS.batch_limit:raise HTTPException(422,"Batch must contain 1–2000 customers")
    allowed=set(BEHAVIOR+DEMOGRAPHIC)
    for index,row in enumerate(records):
        if set(row)-allowed:raise HTTPException(422,f"Row {index}: unknown fields; identifiers and outcomes must be removed")
        if set(BEHAVIOR)-set(row):raise HTTPException(422,f"Row {index}: missing behavioral columns")
        for key,value in row.items():
            if key in ["Education","Marital_Status"]:
                if value is not None and (not isinstance(value,str) or len(value)>80):raise HTTPException(422,f"Row {index}: invalid category")
            elif value is not None:
                if isinstance(value,bool) or not isinstance(value,(float,int)) or not math.isfinite(value) or value<0 or value>1e9:
                    raise HTTPException(422,f"Row {index}: invalid numeric value for {key}")
        if sum(row.get(c) is not None for c in BEHAVIOR)<3:raise HTTPException(422,f"Row {index}: at least three observed behavioral features required")
    # Mixed models require demographics explicitly supplied; optional missing values can still be null.
    if state.get("ready") and state["model"].rep.feature_set=="mixed":
        if any(set(DEMOGRAPHIC)-set(r) for r in records):raise HTTPException(422,"Selected model requires demographic columns")
    df=pd.DataFrame(records)
    for c in DEMOGRAPHIC:
        if c not in df:df[c]=None if c in ["Education","Marital_Status"] else np.nan
    return engineer(df)

def score_frame(frame):
    ready()
    with lock:
        raw=state["model"].predict(frame);p=np.clip(state["calibrator"].predict(raw),0,1)
        x=state["segment_rep"].transform(frame);centers=np.array(state["segment"]["centers"])
        dist=((x[:,None,:]-centers[None,:,:])**2).sum(2);segments=dist.argmin(1);ordered=np.sort(dist,axis=1)
        u=1-(ordered[:,1]-ordered[:,0])/np.maximum(ordered[:,1],1e-9)
    entropy=-(p*np.log(np.clip(p,1e-12,1))+(1-p)*np.log(np.clip(1-p,1e-12,1)))
    return [{"row":i,"response_probability":float(p[i]),"segment":int(segments[i]),"assignment_uncertainty":float(u[i]),
        "predictive_entropy":float(entropy[i]),"prediction":int(p[i]>=.5),"model_version":"v1","model":state["name"]} for i in range(len(frame))]

@app.get("/",include_in_schema=False)
def index():return FileResponse(WEB/"index.html")

@app.get("/docs",include_in_schema=False)
def docs():return FileResponse(WEB/"reference.html")

@app.get("/assets/{name}",include_in_schema=False)
def asset(name:str):
    if name not in ["app.js","style.css"]:raise HTTPException(404)
    return FileResponse(WEB/name)

@app.get("/health")
def health():return {"status":"ready" if state.get("ready") else "unavailable","model":state.get("name"),"version":"0.2.0","authentication_required":app.state.security.production}

@app.get('/api/session')
def session(request:Request):
    principal=getattr(request.state,'principal',None) or Principal('local-development','admin')
    return {'principal':principal.identity,'role':principal.role}

@app.get('/api/admin/security-status')
def security_status():
    sec=app.state.security
    with sec.lock:events=dict(sec.counters)
    return {'mode':'production' if sec.production else 'development','audit_enabled':sec.audit_path is not None,'https_required':sec.require_https,'events':events,'limiter_scope':'single worker; shared external limiter required for distributed deployment'}

@app.get('/api/followup')
def followup():
    folder=HANDOFF/'v2'
    def load_csv(name):
        path=folder/name
        if not path.exists():return []
        df=pd.read_csv(path).replace([np.inf,-np.inf],np.nan)
        return df.astype(object).where(pd.notnull(df),None).to_dict('records')
    return {'cross_dataset':load_csv('CROSS_DATASET_MODEL_RESULTS.csv'),'cohort_sensitivity':load_csv('DATASET_SENSITIVITY_RESULTS.csv'),'cohorts':load_csv('COHORT_INVENTORY.csv'),'targeting_uncertainty':load_csv('TARGETING_UNCERTAINTY.csv'),'exact_optimization':load_csv('EXACT_VS_GREEDY_OPTIMIZATION.csv'),'foundation':load_csv('TABPFN_MODEL_RESULTS.csv'),'foundation_status':read(folder/'TABPFN_STATUS.json').get('status','pending') if (folder/'TABPFN_STATUS.json').exists() else 'pending','realmlp':read(folder/'REALMLP_RECONSTRUCTION.json') if (folder/'REALMLP_RECONSTRUCTION.json').exists() else {'status':'pending'},'scope':'Original holdout extensions are exploratory. Bank subscription and COIL ownership are distinct benchmark outcomes. Original deployed v1 model is preserved.'}

@app.get("/api/overview")
def overview():
    ready();quality=read(HANDOFF/"DATA_QUALITY_REPORT.json");results=table("RESPONSE_MODEL_RESULTS.csv")
    primary=next(r for r in results if r["name"]=="primary_calibrated")
    summary=query("SELECT count(*) n, avg(total_spend) mean_spend, avg(purchase_frequency) mean_frequency, avg(Recency) mean_recency FROM customers").iloc[0].to_dict()
    return {"summary":summary,"quality":quality,"primary":primary,"winner":state["name"],"scope":"Retrospective public-data research. Financial scenarios are hypothetical.","segments":run_table("heldout_segment_profiles.csv"),"freeze":read(RUN/"selection_freeze.json")}

@app.get("/api/research/{module}")
def research(module:str):
    names={"models":"MODEL_COMPARISON.csv","segmentation":"SEGMENTATION_RESULTS.csv","stability":"STABILITY_RESULTS.csv","representations":"REPRESENTATION_COMPARISON.csv","subgroups":"SUBGROUP_ANALYSIS.csv","calibration":"CALIBRATION_RESULTS.csv","campaign":"CAMPAIGN_OPTIMIZATION_RESULTS.csv","selective":"SELECTIVE_PREDICTION_RESULTS.csv","robustness":"ROBUSTNESS_RESULTS.csv","experiments":"EXPERIMENT_INVENTORY.csv","profiles":"SEGMENT_PROFILES.csv","neural":"NEURAL_MODEL_EVALUATION.csv","foundation":"FOUNDATION_MODEL_EVALUATION.csv"}
    if module not in names:raise HTTPException(404,"Unknown research module")
    return table(names[module])

@app.get("/api/monitoring")
def monitoring():return {"drift":run_table("drift_report.csv"),"quality":read(HANDOFF/"DATA_QUALITY_REPORT.json"),"threshold_note":"PSI .2 and missingness change .15 are demonstration settings, requiring domain validation."}

@app.get("/api/explainability")
def explainability():return {"permutation":run_table("permutation_importance.csv"),"partial_dependence":run_table("partial_dependence.csv"),"disagreement":run_table("model_disagreement.csv"),"note":"Associations and sensitivity, not causes."}

@app.get("/api/customers")
def customers(segment:int|None=None,limit:int=50):
    if limit<1 or limit>200:raise HTTPException(422,"Limit must be 1–200")
    df=query("SELECT * EXCLUDE (Response, AcceptedCmp1, AcceptedCmp2, AcceptedCmp3, AcceptedCmp4, AcceptedCmp5, Complain, Z_CostContact, Z_Revenue, group_key) FROM customers WHERE partition='holdout' ORDER BY row_key")
    scored=score_frame(df);out=[]
    for i,s in enumerate(scored):
        if segment is not None and s["segment"]!=segment:continue
        out.append({"customer_key":df.row_key.iloc[i][:12],"total_spend":float(df.total_spend.iloc[i]),"frequency":float(df.purchase_frequency.iloc[i]),"recency":float(df.Recency.iloc[i]),**s})
        if len(out)>=limit:break
    return out

@app.get("/api/customer/{key}")
def customer(key:str):
    if len(key)!=12 or any(c not in "0123456789abcdef" for c in key):raise HTTPException(422,"Invalid customer key")
    df=query("SELECT * FROM customers WHERE starts_with(row_key, ?)",[key])
    if len(df)!=1:raise HTTPException(404,"Customer not found or ambiguous key")
    scored=score_frame(df)[0];local=[]
    for col in ["Recency","MntWines","NumCatalogPurchases","NumWebVisitsMonth"]:
        changed=df.copy();reference=query(f'SELECT median("{col}") AS v FROM customers WHERE partition=\'development\'').iloc[0,0]
        changed[col]=reference;other=score_frame(engineer(changed))[0]["response_probability"]
        local.append({"feature":col,"observed":float(df[col].iloc[0]),"development_median":float(reference),"probability_change_if_replaced":other-scored["response_probability"]})
    return {"customer_key":key,"score":scored,"profile":{c:None if pd.isna(df[c].iloc[0]) else df[c].iloc[0].item() if isinstance(df[c].iloc[0],np.generic) else df[c].iloc[0] for c in BEHAVIOR+DEMOGRAPHIC},"local_sensitivity":local,"explanation":"One-feature median replacement sensitivity; not causal effects or SHAP."}

@app.post("/api/score")
def score(body:ScoreRequest):return {"predictions":score_frame(validate_records(body.customers))}

@app.get("/api/template.csv")
def template():
    df=query("SELECT * FROM customers WHERE partition='development' ORDER BY row_key LIMIT 3")
    return Response(df[BEHAVIOR+DEMOGRAPHIC].to_csv(index=False),media_type="text/csv",headers={"Content-Disposition":"attachment; filename=customeriq-template.csv"})

@app.post("/api/batch")
async def batch(file:UploadFile=File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):raise HTTPException(422,"Upload a CSV file")
    content=await file.read(SETTINGS.upload_bytes+1)
    if len(content)>SETTINGS.upload_bytes:raise HTTPException(413,"CSV exceeds size limit")
    try:
        import csv as csv_module
        text=content.decode('utf-8-sig')
        if '\x00' in text:raise ValueError('NUL byte')
        parsed=csv_module.reader(io.StringIO(text),strict=True);header=next(parsed)
        if len(header)!=len(set(header)) or len(header)>len(BEHAVIOR+DEMOGRAPHIC):raise ValueError('Invalid header')
        for index,row in enumerate(parsed):
            if len(row)!=len(header):raise ValueError('Inconsistent row width')
            if index>=SETTINGS.batch_limit:raise ValueError('Batch limit exceeded')
        df=pd.read_csv(io.StringIO(text),nrows=SETTINGS.batch_limit+1)
        records=df.astype(object).where(pd.notnull(df),None).to_dict("records")
    except Exception:raise HTTPException(422,"Invalid UTF-8 CSV")
    return {"predictions":score_frame(validate_records(records)),"uploaded_rows":len(records),"stored":False}

@app.post("/api/targeting")
def targeting_scenario(scenario:Scenario):
    df=query("SELECT * FROM customers WHERE partition='holdout' ORDER BY row_key")
    scored=score_frame(df);p=np.array([r["response_probability"] for r in scored]);keys=df.row_key.str.slice(0,12).to_numpy()
    result=optimize(p,keys,scenario,uncertainty=np.array([r["predictive_entropy"] for r in scored]))
    idx=result.pop("selected_indices")
    return {**result,"recommendations":[{"customer_key":keys[i],"response_probability":float(p[i]),"segment":scored[i]["segment"]} for i in idx]}

@app.post("/api/targeting/export")
def export_targeting(scenario:Scenario):
    result=targeting_scenario(scenario);df=pd.DataFrame(result["recommendations"],columns=["customer_key","response_probability","segment"])
    return Response(df.to_csv(index=False),media_type="text/csv",headers={"Content-Disposition":"attachment; filename=customeriq-recommendations.csv"})

@app.post("/api/drift")
def input_drift(body:ScoreRequest):
    df=validate_records(body.customers);reference=query("SELECT * FROM customers WHERE partition='development'")
    return {"n":len(df),"metrics":[{"feature":c,**drift(reference[c],df[c])} for c in BEHAVIOR],"interpretation":"Small batch drift is noisy; thresholds require domain validation."}

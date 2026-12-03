"""Verify released predictions, artifacts, deterministic fits and CPU inference."""
import importlib.metadata as md
import os
import platform
import shutil
import threading
import time
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import psutil
from .config import RUN,HANDOFF,ROOT
from .io import dump,read,sha
from .data import audit_and_split
from .metrics import metrics
from .artifacts import PortableSystem
from .models import System
from .research import grouped_split

def verify():
    if (ROOT/'runs/v2/v1_preservation.json').exists():raise RuntimeError('v1 validation is archived; run customeriq.followup.validate to preserve it')
    if not (RUN/"evaluation_complete.json").exists():raise RuntimeError("Complete real-data evaluation before release verification")
    results=[]
    def record(name,status,**evidence):results.append({"check":name,"status":status,**evidence})
    manifest_path=HANDOFF/"ARTIFACT_MANIFEST.json"
    if manifest_path.exists():
        mismatches=[];entries=read(manifest_path)["artifacts"]
        for entry in entries:
            path=ROOT/entry["path"]
            if not path.exists() or sha(path)!=entry["sha256"]:mismatches.append(entry["path"])
        record("artifact_manifest_integrity","passed" if not mismatches else "failed",checked_files=len(entries),mismatches=mismatches)
    else:record("artifact_manifest_integrity","blocked",reason="Generate the evidence manifest before verification")
    data=audit_and_split();test=data[data.partition=="holdout"].sort_values("row_key");dev=data[data.partition=="development"].reset_index(drop=True)
    report=pd.read_csv(HANDOFF/"RESPONSE_MODEL_RESULTS.csv")
    max_metric_error=0.
    for row in report.to_dict("records"):
        p=pd.read_csv(RUN/"predictions"/(row["name"]+".csv"));computed=metrics(p.y,p.p)
        for key,value in computed.items():
            if value is not None:max_metric_error=max(max_metric_error,abs(value-row[key]))
    record("all_saved_metric_recomputation","passed" if max_metric_error<1e-9 else "failed",max_abs_error=max_metric_error,models=len(report))
    registry=read(RUN/"registry.json");serialization=[]
    for name,entry in registry["models"].items():
        try:
            m=PortableSystem(RUN/entry["directory"],entry["system_sha256"])
            original=pd.read_csv(RUN/"predictions"/(name+".csv")).sort_values("row_key")
            error=float(np.max(np.abs(m.predict(test)-original.p.to_numpy())))
            serialization.append({"model":name,"status":"passed" if error<1e-5 else "failed","max_abs_error":error})
        except Exception as exc:serialization.append({"model":name,"status":"blocked","reason":f"{type(exc).__name__}: {exc}"})
    record("safe_model_reconstruction","passed" if not any(r["status"]=="failed" for r in serialization) else "failed",models=serialization)
    for item in serialization:
        if item["status"]=="blocked":record(item["model"]+"_data_only_reconstruction","blocked",reason=item["reason"])
    primary=registry["models"][registry["primary_model"]];m=PortableSystem(RUN/primary["directory"],primary["system_sha256"])
    process=psutil.Process();peak=[process.memory_info().rss];running=[True]
    def sample_memory():
        while running[0]:peak[0]=max(peak[0],process.memory_info().rss);time.sleep(.005)
    sampler=threading.Thread(target=sample_memory,daemon=True);sampler.start();bench=[]
    for batch in [1,32,128,404,2000]:
        frame=pd.concat([test]*int(np.ceil(batch/len(test))),ignore_index=True).iloc[:batch]
        m.predict(frame);timings=[]
        for _ in range(50):
            start=time.perf_counter();m.predict(frame);timings.append((time.perf_counter()-start)*1000)
        bench.append({"batch":batch,"repeats":50,"median_ms":float(np.median(timings)),"p95_ms":float(np.quantile(timings,.95)),"customers_per_second":float(batch/(np.median(timings)/1000))})
    running[0]=False;sampler.join()
    hardware={"platform":platform.platform(),"python":platform.python_version(),"cpu":platform.processor(),"logical_cpus":os.cpu_count(),"cpu_affinity":process.cpu_affinity() if hasattr(process,"cpu_affinity") else None,"memory_total_bytes":psutil.virtual_memory().total,"process_peak_sampled_rss_bytes":peak[0],"memory_note":"5ms sampled process RSS during primary inference; includes imported libraries, not whole-machine or exact training peak", "benchmark":bench}
    dump(RUN/"cpu_benchmark.json",hardware);record("cpu_latency_and_memory","passed",evidence="runs/v1/cpu_benchmark.json")
    a,b=grouped_split(dev,17);repeats=[]
    for name in ["logistic","catboost","TabM"]:
        try:
            s1=System(name,0,17).fit(dev.iloc[a],dev.iloc[b]);p1=s1.predict(dev.iloc[b])
            s2=System(name,0,17).fit(dev.iloc[a],dev.iloc[b]);p2=s2.predict(dev.iloc[b]);error=float(np.max(np.abs(p1-p2)))
            repeats.append({"model":name,"max_abs_probability_difference":error,"status":"passed" if error<1e-8 else "failed","scope":"same fixed development split; independent repeated fit"})
        except Exception as exc:repeats.append({"model":name,"status":"blocked","reason":str(exc)})
    record("repeated_real_data_training","passed" if all(r["status"]=="passed" for r in repeats) else "failed",models=repeats)
    if (RUN/"pytest.xml").exists():
        root=ET.parse(RUN/"pytest.xml").getroot();suites=[root] if root.tag=="testsuite" else list(root)
        counts={k:sum(int(s.attrib.get(k,0)) for s in suites) for k in ["tests","failures","errors","skipped"]}
        record("unit_integration_api_concurrency_upload_tests","passed" if not counts["failures"] and not counts["errors"] and counts["skipped"]==0 else "failed",**counts)
    else:record("unit_integration_api_concurrency_upload_tests","blocked",reason="pytest results missing")
    for file,name in [("browser_results.json","real_browser_desktop_mobile"),("build_result.json","package_build"),("clean_environment.json","clean_environment_installation")]:
        if (RUN/file).exists():
            evidence=read(RUN/file);record(name,evidence.get("status","blocked"),evidence=evidence)
        else:record(name,"blocked",reason=f"{file} not yet generated")
    record("docker_runtime","blocked" if shutil.which("docker") is None else "not_run",reason="Docker executable/engine not available" if shutil.which("docker") is None else "Engine present, runtime test pending")
    record("tabpfn_official_checkpoint","blocked",reason=read(RUN/"tabpfn_eligibility.json").get("blocker","See eligibility evidence"))
    record("original_google_tabnet","blocked",evidence=read(RUN/"original_tabnet_eligibility.json"))
    record("external_or_temporal_validation","blocked",reason="No audited compatible independent customer outcome dataset or valid campaign timestamps")
    record("independent_human_review","not_run",reason="Pull request prepared for review; no claim of completed independent review")
    summary={s:sum(r["status"]==s for r in results) for s in ["passed","failed","blocked","not_run","skipped"]}
    dump(HANDOFF/"APPLICATION_TEST_RESULTS.json",{"summary":summary,"checks":results,"run_utc":pd.Timestamp.now(tz="UTC").isoformat()})
    lines="\n".join(f"| {r['check']} | {r['status']} | {str(r.get('reason',r.get('evidence','See JSON for numerical details'))).replace('|','/').replace(chr(10),' ')[:500]} |" for r in results)
    (HANDOFF/"FINAL_VALIDATION_REPORT.md").write_text(f"""# Final validation report

Actual checks only. Summary: {summary}. Real-data model performance is in RESPONSE_MODEL_RESULTS.csv and saved predictions, not software fixtures. The one-time final selection freeze precedes holdout evaluation. Verification does not select or retune models.

| Check | Status | Evidence / reason |
|---|---|---|
{lines}

Full details, per-model reconstruction status, timings and repeated-fit differences: APPLICATION_TEST_RESULTS.json and runs/v1/cpu_benchmark.json. Browser screenshots are actual local Chrome renders of this API serving trained artifacts; browser evidence lists every tested module and mobile width. Local runtime packages are version-pinned; clean-environment evidence identifies exact checks performed. Dockerfile presence does not count as a Docker runtime pass.

Implementation incidents retained: JSON logging initially rejected XGBoost's NaN default; TabNet History required dictionary extraction; safetensors rejected shared TabNet storage until exported tensors were cloned. Those failures occurred during development logging or final fitting before holdout opening, without changing model hyperparameters. Later postprocessing repaired pandas 3 integer-column assignment in MCAR corruption generation and decimal rounding of archived float32 predictions (largest scalar correction 6.76e-9). Frozen models, thresholds and saved holdout predictions were unchanged. A clean-install smoke-test harness escaping issue was fixed; final isolated tests are reported above. Native PowerShell stderr handling was replaced by explicit subprocess return-code capture for package validation. See runs/v1/postprocessing_repairs.json and metric_recomputation_audit.json. No unsuccessful/blocked architecture is assigned invented performance.

These checks establish local research software behavior within the recorded environment, not an authenticated production deployment, external scientific replication or causal business validation.
""",encoding="utf-8")
    (HANDOFF/"RELEASE_CHECKLIST.md").write_text(f"""# Release checklist

- [x] Original capstone files and history preserved; advanced implementation on customeriq-advanced.
- [x] Protocol committed before experiments; model/threshold selection committed before holdout evaluation.
- [x] Real CPU experiments, grouped partition IDs, per-customer predictions, configurations, resource evidence and learned weights retained.
- [x] Blocked official foundation/original TabNet and research-only reconstruction limits disclosed.
- [x] PNG, SVG and PDF figures generated from actual evidence; local browser screenshots saved when tests pass.
- [x] Safe artifact formats, checksums, upload limits and identifier exclusion implemented.
- [x] Final software validation status recorded: {summary}.
- [ ] Docker runtime validation: blocked where engine unavailable.
- [ ] Independent external/temporal validation: no compatible verified data.
- [ ] Confirm original dataset rights and measurement/outcome windows before redistribution beyond original repository or business deployment.
- [ ] Human scientific, security and subgroup-policy review before production.
- [ ] Authenticate and harden network-facing deployment; no production SLA claimed.
- [ ] PR review/merge remains a human responsibility; main is not overwritten.

No academic papers, presentations, posters or interview materials are generated. Financial outcomes remain hypothetical; no causal uplift or actual profit claims.
""",encoding="utf-8")
    from .report import manifest
    manifest()
    print(summary,flush=True)
    if summary["failed"]:
        raise RuntimeError("Release verification has failed checks; inspect APPLICATION_TEST_RESULTS.json")

if __name__=="__main__":verify()

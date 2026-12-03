"""Official implementation audit and bounded foundation-model eligibility check."""
import os
import time
import traceback
import importlib.metadata as md
from .io import csv,dump
from .config import RUN,HANDOFF

def run():
    sources=[
        ("TabPFN","tabpfn","https://github.com/PriorLabs/TabPFN","Apache-2.0 code; weights separately noncommercial","official; default v3.5 safetensors; no weights obtained before user license acceptance"),
        ("FTTransformer","rtdl_revisiting_models","https://github.com/yandex-research/rtdl-revisiting-models","Apache-2.0","official author implementation"),
        ("TabM","tabm","https://github.com/yandex-research/tabm","Apache-2.0","official author implementation"),
        ("RealMLP","pytabkit","https://github.com/dholzmueller/pytabkit","Apache-2.0","official author implementation"),
        ("TabNet_DreamQuark","pytorch-tabnet","https://github.com/dreamquark-ai/tabnet","MIT","third-party PyTorch reproduction; NOT original Google implementation"),
        ("TabNet_original","tensorflow","https://github.com/google-research/google-research/tree/master/tabnet","Apache-2.0","official Google source requires tf.variable_scope, tf.layers and tf.contrib.sparsemax"),
        ("EBM","interpret-core","https://github.com/interpretml/interpret","MIT","official InterpretML implementation"),
        ("ResidualMLP","torch","https://pytorch.org/docs/stable/index.html","BSD-3-Clause framework","custom small residual network; not RealMLP or TabM"),
    ]
    rows=[]
    for name,package,url,license,notes in sources:
        try:version=md.version(package)
        except md.PackageNotFoundError:version="not installed"
        rows.append({"model":name,"package":package,"version":version,"official_source":url,"license":license,"implementation_notes":notes,"device":"CPU","verified_date":"2026-12-03"})
    csv(RUN/"implementation_audit.csv",rows)
    os.environ["TABPFN_NO_BROWSER"]="1"
    os.environ["TABPFN_MODEL_CACHE_DIR"]=str(RUN/"tabpfn_cache")
    start=time.perf_counter()
    result={"model":"TabPFN","package_version":md.version("tabpfn"),"official_checkpoint_repo":"Prior-Labs/tabpfn_3_5","checkpoint":"tabpfn-v3.5-20260909.safetensors","training_provenance":"Official model card states synthetic tabular tasks; no independent pretraining audit; benchmark-driven design overlap cannot be excluded","numerical_comparison_eligible":False}
    try:
        from tabpfn import TabPFNClassifier
        from .data import audit_and_split,BEHAVIOR
        from .research import grouped_split
        d=audit_and_split();d=d[d.partition=="development"];a,b=grouped_split(d)
        model=TabPFNClassifier(device="cpu",n_estimators=2,n_jobs=2,random_state=17)
        model.fit(d.iloc[a][BEHAVIOR],d.iloc[a].Response.to_numpy())
        # Eligibility check is not a benchmark: no numeric comparisons from unmatched raw subset.
        result.update(status="eligible_requires_full_matched_benchmark",message="fit succeeded; must execute all predefined development folds before eligibility")
    except Exception as e:
        result.update(status="blocked",blocker=f"{type(e).__name__}: {e}",traceback=traceback.format_exc())
    result["seconds"]=time.perf_counter()-start
    dump(RUN/"tabpfn_eligibility.json",result);csv(HANDOFF/"FOUNDATION_MODEL_EVALUATION.csv",[result])
    # Execute the actual missing API check rather than infer incompatibility from version alone.
    try:
        import tensorflow as tf
        missing=[name for name in ["variable_scope","layers","contrib"] if not hasattr(tf,name)]
        status="blocked" if missing else "requires full official training integration"
        dump(RUN/"original_tabnet_eligibility.json",{"status":status,"tensorflow_version":tf.__version__,"missing_required_apis":missing,"official_source":"https://github.com/google-research/google-research/blob/master/tabnet/tabnet_model.py","reproduction_is_separate":True})
    except Exception as e:dump(RUN/"original_tabnet_eligibility.json",{"status":"blocked","blocker":f"{type(e).__name__}: {e}"})

if __name__=="__main__":run()

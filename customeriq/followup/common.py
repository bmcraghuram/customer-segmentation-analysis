from pathlib import Path
import hashlib
import subprocess
from ..config import ROOT
from ..io import dump,read,sha

OUT=ROOT/'runs'/'v2'
DOC=ROOT/'technical_handoff'/'v2'
OUT.mkdir(parents=True,exist_ok=True);DOC.mkdir(parents=True,exist_ok=True)

def snapshot():
    path=OUT/'v1_preservation.json'
    if path.exists():return read(path)
    paths=subprocess.check_output(['git','ls-files','runs/v1','technical_handoff'],cwd=ROOT,text=True).splitlines()
    result={p:sha(ROOT/p) for p in paths if not p.startswith('technical_handoff/v2/')}
    dump(path,{'files':result,'baseline_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()})
    return read(path)

def verify_preservation():
    baseline=snapshot();bad=[p for p,v in baseline['files'].items() if not (ROOT/p).exists() or sha(ROOT/p)!=v]
    result={'status':'passed' if not bad else 'failed','checked_files':len(baseline['files']),'mismatches':bad}
    path=DOC/'V1_PRESERVATION.json'
    if not path.exists() or read(path)!=result:dump(path,result)
    if bad:raise RuntimeError('Frozen evidence modified: '+str(bad))
    return result

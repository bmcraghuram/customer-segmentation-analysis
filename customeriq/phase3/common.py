from pathlib import Path
import subprocess
from ..config import ROOT
from ..io import read,dump,sha

OUT=ROOT/'runs/v3'
DOC=ROOT/'technical_handoff/v3'
OUT.mkdir(parents=True,exist_ok=True)
DOC.mkdir(parents=True,exist_ok=True)

def preserve():
    path=OUT/'prior_evidence_snapshot.json'
    if not path.exists():
        names=subprocess.check_output(['git','ls-files','runs/v1','runs/v2','technical_handoff'],text=True,cwd=ROOT).splitlines()
        names=[n for n in names if not n.startswith('technical_handoff/v3/')]
        dump(path,{'baseline_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=ROOT).strip(),'files':{n:sha(ROOT/n) for n in names}})
    snapshot=read(path)
    bad=[n for n,s in snapshot['files'].items() if not (ROOT/n).exists() or sha(ROOT/n)!=s]
    if bad:raise RuntimeError('Prior evidence changed: '+str(bad))
    return {'status':'passed','checked_files':len(snapshot['files']),'mismatches':bad,'baseline_commit':snapshot['baseline_commit']}

if __name__=='__main__':print(preserve())

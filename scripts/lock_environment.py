"""Snapshot only actually imported distributions; avoid unrelated global packages."""
import importlib.metadata as md
from pathlib import Path
paths=[".deps",".neural_deps"]
packages={}
for path in paths:
    for d in md.distributions(path=[path]):packages[d.metadata["Name"].lower().replace('_','-')]=d.version
# API test client requires httpx, already installed globally in this workstation.
packages['httpx']=md.version('httpx')
Path('requirements-cpu.lock').write_text('# Actual Windows/Python 3.14 CPU study environment, 2026-12-03\n'+'\n'.join(f'{name}=={version}' for name,version in sorted(packages.items()))+'\n',encoding='utf-8')

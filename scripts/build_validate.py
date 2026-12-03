"""Capture authoritative subprocess return code and inspect built package."""
import subprocess
import sys
import zipfile
from pathlib import Path
from customeriq.io import dump,sha
from customeriq.config import RUN,ROOT

r=subprocess.run([sys.executable,'-m','build','--no-isolation'],cwd=ROOT,capture_output=True,text=True)
(RUN/'package_build.txt').write_text(r.stdout+'\n'+r.stderr,encoding='utf-8')
wheel=ROOT/'dist'/'customeriq-0.1.0-py3-none-any.whl'
assets=[]
if wheel.exists():
    with zipfile.ZipFile(wheel) as z:assets=[n for n in z.namelist() if '/web/' in n]
passed=r.returncode==0 and set(assets)=={'customeriq/web/index.html','customeriq/web/reference.html','customeriq/web/app.js','customeriq/web/style.css'}
dump(RUN/'build_result.json',{'status':'passed' if passed else 'failed','returncode':r.returncode,'wheel':wheel.name,'sha256':sha(wheel) if wheel.exists() else None,'dashboard_assets':assets,'sdist_exists':(ROOT/'dist'/'customeriq-0.1.0.tar.gz').exists()})
print('package build',passed,'exit',r.returncode)
sys.exit(0 if passed else 1)

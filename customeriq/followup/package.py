"""Authoritative package/isolated installed-wheel checks for release 0.2.0."""
import os
import subprocess
import sys
import zipfile
from ..config import ROOT
from ..io import dump,sha
from .common import OUT,DOC

def run():
    build=subprocess.run([sys.executable,'-m','build','--no-isolation'],cwd=ROOT,capture_output=True,text=True)
    (OUT/'package_build.txt').write_text(build.stdout+'\n'+build.stderr,encoding='utf-8')
    wheel=ROOT/'dist/customeriq-0.2.0-py3-none-any.whl'
    if build.returncode or not wheel.exists():raise RuntimeError('Package build failed')
    with zipfile.ZipFile(wheel) as z:
        names=z.namelist();required=['customeriq/security.py','customeriq/realmlp_graph.py','customeriq/followup/benchmark.py','customeriq/web/app.js','customeriq/web/style.css','customeriq/web/index.html','customeriq/web/reference.html']
        if not set(required)<=set(names):raise RuntimeError('Wheel missing release files')
    python=ROOT/'.cleanenv/Scripts/python.exe' if os.name=='nt' else ROOT/'.cleanenv/bin/python'
    if not python.exists():subprocess.run([sys.executable,'-m','venv',str(ROOT/'.cleanenv')],check=True)
    env=os.environ.copy();env.pop('PYTHONPATH',None);env['CUSTOMERIQ_ROOT']=str(ROOT);env['CUSTOMERIQ_MODE']='development'
    for key in ['CUSTOMERIQ_PRINCIPALS','CUSTOMERIQ_AUDIT_LOG','CUSTOMERIQ_MANIFEST_SHA256']:env.pop(key,None)
    work=OUT/'clean_work';work.mkdir(exist_ok=True);checks=[];logs=[]
    commands=[[str(python),'-m','pip','install','-r',str(ROOT/'requirements-cpu.lock')],[str(python),'-m','pip','install','--no-deps','--force-reinstall',str(wheel)],[str(python),'-m','pip','check'],[str(python),'-I','-c',"import customeriq; assert '.cleanenv' in customeriq.__file__; assert customeriq.__version__=='0.2.0'; from fastapi.testclient import TestClient; from customeriq.api import app; print('installed wheel',customeriq.__version__); c=TestClient(app); c.__enter__(); assert c.get('/health').status_code==200; assert c.get('/api/overview').status_code==200; c.__exit__(None,None,None)"],[str(python),'-I','-m','pytest',str(ROOT/'tests'),'-q','--junitxml='+str(OUT/'clean_pytest.xml')]]
    for cmd in commands:
        p=subprocess.run(cmd,cwd=work,env=env,capture_output=True,text=True);checks.append({'command':cmd,'returncode':p.returncode,'status':'passed' if p.returncode==0 else 'failed'});logs.extend([' '.join(cmd),p.stdout,p.stderr]);print('package clean check',checks[-1]['status'],cmd[2:4],flush=True)
    (OUT/'clean_install.txt').write_text('\n'.join(logs),encoding='utf-8')
    passed=all(c['returncode']==0 for c in checks)
    dump(DOC/'PACKAGE_VALIDATION.json',{'status':'passed' if passed else 'failed','version':'0.2.0','build_exitcode':build.returncode,'wheel_sha256':sha(wheel),'required_members':required,'isolated_imports':True,'checks':checks})
    if not passed:raise RuntimeError('Installed-wheel verification failed')

if __name__=='__main__':run()

"""Run installed-wheel checks with no repository import path."""
import os
from pathlib import Path
import subprocess
import sys
import json
ROOT=Path(__file__).resolve().parent.parent
out=ROOT/'runs'/'v1';work=out/'clean_work';work.mkdir(exist_ok=True)
env=os.environ.copy();env.pop('PYTHONPATH',None);env['CUSTOMERIQ_ROOT']=str(ROOT)
python=ROOT/'.cleanenv'/'Scripts'/'python.exe'
wheel=ROOT/'dist'/'customeriq-0.1.0-py3-none-any.whl'
checks=[];logs=[]
smoke_code='''import customeriq
from pathlib import Path
assert '.cleanenv' in str(Path(customeriq.__file__))
print('installed', customeriq.__file__)
from fastapi.testclient import TestClient
from customeriq.api import app
with TestClient(app) as c:
    assert c.get('/health').json()['status']=='ready'
    assert c.get('/api/overview').status_code==200
    assert c.get('/api/research/models').status_code==200
print('installed-wheel API passed')
'''
commands=[
    [str(python),'-m','pip','install','--no-deps','--force-reinstall',str(wheel)],
    [str(python),'-m','pip','check'],
    [str(python),'-I','-c',smoke_code],
    [str(python),'-I','-m','pytest',str(ROOT/'tests'),'-q','--junitxml='+str(out/'clean_pytest.xml')],
]
for command in commands:
    p=subprocess.run(command,cwd=work,env=env,capture_output=True,text=True)
    checks.append({'command':command,'returncode':p.returncode,'status':'passed' if p.returncode==0 else 'failed'})
    logs.extend([' '.join(command),p.stdout,p.stderr])
    print('clean check',checks[-1]['status'],command[2:4],flush=True)
(out/'clean_environment_log.txt').write_text('\n'.join(logs),encoding='utf-8')
(out/'clean_environment.json').write_text(json.dumps({'status':'passed' if all(c['returncode']==0 for c in checks) else 'failed','isolated_import_check':True,'research_pythonpath_cleared':True,'working_directory':str(work),'checks':checks},indent=2),encoding='utf-8')
sys.exit(0 if all(c['returncode']==0 for c in checks) else 1)

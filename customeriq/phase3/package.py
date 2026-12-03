"""Fresh environment, complete dependency resolution and isolated wheel tests."""
import os,subprocess,sys,zipfile
from .common import ROOT,OUT,DOC,preserve
from ..io import dump,sha

def run():
    preserve();env=os.environ.copy();env.pop('PYTHONPATH',None)
    for key in list(env):
        if key.startswith('CUSTOMERIQ_'):env.pop(key)
    env.update(CUSTOMERIQ_ROOT=str(ROOT),CUSTOMERIQ_MODE='development')
    build=subprocess.run([sys.executable,'-m','build','--no-isolation'],cwd=ROOT,capture_output=True,text=True);(OUT/'package_build.txt').write_text(build.stdout+'\n'+build.stderr,encoding='utf-8')
    if build.returncode:raise RuntimeError('V3 package build failed')
    wheel=ROOT/'dist/customeriq-0.3.0-py3-none-any.whl'
    with zipfile.ZipFile(wheel) as z:
        required=['customeriq/phase3/causal.py','customeriq/phase3/service.py','customeriq/web/app.js'];assert set(required)<=set(z.namelist())
    python=ROOT/('.v3env/Scripts/python.exe' if os.name=='nt' else '.v3env/bin/python');fresh=not python.exists()
    if fresh:subprocess.run([sys.executable,'-m','venv',str(ROOT/'.v3env')],check=True)
    work=OUT/'runtime/clean_work';work.mkdir(parents=True,exist_ok=True)
    commands=[[str(python),'-m','pip','install','torch==2.15.0','--index-url','https://download.pytorch.org/whl/cpu'],[str(python),'-m','pip','install','-r',str(ROOT/'requirements-phase3.lock')],[str(python),'-m','pip','install','--no-deps','--force-reinstall',str(wheel)],[str(python),'-m','pip','check'],[str(python),'-I','-c',"import customeriq; assert '.v3env' in customeriq.__file__; assert customeriq.__version__=='0.3.0'; print('V3 isolated wheel verified')"],[str(python),'-I','-m','pytest',str(ROOT/'tests'),'-q','--junitxml='+str(OUT/'clean_pytest.xml')]]
    checks=[]
    with (OUT/'clean_install.txt').open('w',encoding='utf-8') as log:
        for command in commands:
            p=subprocess.run(command,cwd=work,env=env,capture_output=True,text=True);log.write(' '.join(command)+'\n'+p.stdout+'\n'+p.stderr+'\n');log.flush();checks.append({'command':command,'exitcode':p.returncode});print('V3 clean install step',len(checks),p.returncode,flush=True)
            if p.returncode:break
    passed=len(checks)==len(commands) and all(c['exitcode']==0 for c in checks);dump(DOC/'PACKAGE_TEST_RESULTS.json',{'status':'passed' if passed else 'failed','fresh_environment_created':fresh,'isolated_installed_wheel':True,'wheel_sha256':sha(wheel),'checks':checks})
    if not passed:raise RuntimeError('Fresh V3 installation/verification failed')

if __name__=='__main__':run()

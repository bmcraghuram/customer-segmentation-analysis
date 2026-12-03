"""Actual authenticated Chrome QA, only writes V3 evidence."""
import hashlib,json,os,secrets,subprocess,sys,time,urllib.request
from pathlib import Path
from .common import ROOT,OUT,DOC,preserve
from ..config import HANDOFF
from ..io import dump,sha

def run():
    from playwright.sync_api import sync_playwright
    preserve();images=DOC/'screenshots';images.mkdir(exist_ok=True);runtime=OUT/'runtime';runtime.mkdir(exist_ok=True)
    tokens={r:secrets.token_urlsafe(40) for r in ['reader','analyst','admin']};env=os.environ.copy();env.update(CUSTOMERIQ_MODE='production',CUSTOMERIQ_REQUIRE_HTTPS='0',CUSTOMERIQ_RATE_LIMIT='300',CUSTOMERIQ_AUDIT_LOG=str(runtime/'browser.audit.jsonl'),CUSTOMERIQ_MANIFEST_SHA256=sha(HANDOFF/'ARTIFACT_MANIFEST.json'),CUSTOMERIQ_V3_MANIFEST_SHA256=sha(DOC/'ARTIFACT_MANIFEST.json'),CUSTOMERIQ_PRINCIPALS=json.dumps([{'id':'v3qa-'+r,'role':r,'token_sha256':hashlib.sha256(t.encode()).hexdigest()} for r,t in tokens.items()]))
    log=(OUT/'browser_server.txt').open('w',encoding='utf-8');server=subprocess.Popen([sys.executable,'-m','uvicorn','customeriq.api:app','--host','127.0.0.1','--port','8002','--no-access-log'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT);checks=[];errors=[]
    try:
        for _ in range(60):
            try:
                with urllib.request.urlopen('http://127.0.0.1:8002/health',timeout=1) as r:
                    if r.status==200:break
            except Exception:time.sleep(.5)
        else:raise RuntimeError('V3 preview did not start')
        with sync_playwright() as p:
            browser=p.chromium.launch(channel='chrome',headless=True);page=browser.new_page(viewport={'width':1440,'height':1050});page.on('pageerror',lambda e:errors.append(str(e)))
            page.goto('http://127.0.0.1:8002/',wait_until='networkidle');page.locator('#credential').fill(tokens['admin']);page.locator('#loginform button').click();page.locator('h1').filter(has_text='Intelligence overview').wait_for();checks.append('original_model_secure_overview')
            for route in ['segments','customers','campaign','models','calibration','explain','subgroups','drift','batch','history','followup','retailv3','causalv3']:
                page.locator(f'nav button[data-page="{route}"]').click();page.wait_for_timeout(200);page.locator('.loading').wait_for(state='hidden');assert not page.locator('.error').count(),route
                if route=='retailv3':page.locator('#v3profile .metrics').wait_for();page.screenshot(path=str(images/'retail-desktop.png'),full_page=True);options=page.locator('#v3customer option').all_text_contents();page.locator('#v3customer').select_option(options[1]);page.locator('#v3profile .metrics').wait_for();checks.append('retail_customer_change_and_trained_forecasts')
                if route=='causalv3':
                    page.locator('h1').filter(has_text='Randomized marketing intelligence').wait_for();page.locator('#causalarm').select_option('Womens E-Mail');page.locator('#causalbudget').select_option('0.1');assert page.locator('#causalexplore tbody tr').count()>0;checks.append('saved_arm_budget_policy_controls');page.screenshot(path=str(images/'causal-desktop.png'),full_page=True)
                checks.append(route)
            page.locator('#signout').click();page.locator('#credential').fill(tokens['reader']);page.locator('#loginform button').click();page.locator('h1').filter(has_text='Intelligence overview').wait_for();page.locator('nav button[data-page="retailv3"]').click();page.locator('h1').filter(has_text='Temporal retail intelligence').wait_for();page.locator('.loading').wait_for(state='hidden');assert page.locator('#v3customer').count()==0;checks.append('reader_aggregate_only_no_customer_profiles')
            mobile=browser.new_page(viewport={'width':390,'height':844});mobile.goto('http://127.0.0.1:8002/',wait_until='networkidle');mobile.locator('#credential').fill(tokens['analyst']);mobile.locator('#loginform button').click();mobile.locator('h1').filter(has_text='Intelligence overview').wait_for()
            for route,title in [('retailv3','Temporal retail intelligence'),('causalv3','Randomized marketing intelligence')]:
                mobile.locator('#menu').click();mobile.locator(f'nav button[data-page="{route}"]').click();mobile.locator('h1').filter(has_text=title).wait_for();mobile.locator('.loading').wait_for(state='hidden')
                if route=='retailv3':mobile.locator('#v3profile .metrics').wait_for()
                assert not mobile.evaluate('document.documentElement.scrollWidth>window.innerWidth');mobile.screenshot(path=str(images/(route+'-mobile.png')),full_page=True);checks.append(route+'_mobile_390')
            assert mobile.evaluate('localStorage.length+sessionStorage.length')==0;browser.close()
        if errors:raise RuntimeError(str(errors))
        dump(DOC/'BROWSER_TEST_RESULTS.json',{'status':'passed','checks':checks,'page_errors':errors,'screenshots':len(list(images.glob('*.png'))),'transport':'HTTP loopback QA only; HTTPS/host semantics covered by API tests; no real TLS deployment claim'});print('V3 secure browser QA passed',len(checks),flush=True)
    finally:server.terminate();server.wait(timeout=20);log.close()

if __name__=='__main__':run()

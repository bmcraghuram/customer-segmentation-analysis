"""Secure-mode Chrome QA. Ephemeral credentials never written to disk."""
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
import urllib.request
from ..config import ROOT,HANDOFF
from ..io import dump,sha
from .common import OUT,DOC

def run():
    from playwright.sync_api import sync_playwright
    images=DOC/'screenshots';images.mkdir(exist_ok=True)
    tokens={role:secrets.token_urlsafe(40) for role in ['reader','analyst','admin']}
    env=os.environ.copy();env.update(CUSTOMERIQ_MODE='production',CUSTOMERIQ_REQUIRE_HTTPS='0',CUSTOMERIQ_RATE_LIMIT='300',CUSTOMERIQ_AUDIT_LOG=str(OUT/'browser.audit.jsonl'),CUSTOMERIQ_MANIFEST_SHA256=sha(HANDOFF/'ARTIFACT_MANIFEST.json'),CUSTOMERIQ_PRINCIPALS=json.dumps([{'id':'qa-'+r,'role':r,'token_sha256':hashlib.sha256(t.encode()).hexdigest()} for r,t in tokens.items()]))
    logs=(OUT/'browser_server.txt').open('w',encoding='utf-8');server=subprocess.Popen([sys.executable,'-m','uvicorn','customeriq.api:app','--host','127.0.0.1','--port','8001','--no-access-log'],cwd=ROOT,env=env,stdout=logs,stderr=subprocess.STDOUT)
    checks=[];errors=[]
    try:
        for _ in range(60):
            try:
                with urllib.request.urlopen('http://127.0.0.1:8001/health',timeout=1) as r:
                    if r.status==200:break
            except Exception:time.sleep(.5)
        else:raise RuntimeError('Secure preview failed to start')
        with sync_playwright() as p:
            browser=p.chromium.launch(channel='chrome',headless=True)
            page=browser.new_page(viewport={'width':1440,'height':1000});page.on('pageerror',lambda e:errors.append(str(e)))
            page.goto('http://127.0.0.1:8001/',wait_until='networkidle');page.locator('#loginform').wait_for();page.screenshot(path=str(images/'secure-login-desktop.png'),full_page=True)
            page.locator('#credential').fill(tokens['admin']);page.locator('#loginform button').click();page.locator('h1').filter(has_text='Intelligence overview').wait_for();page.screenshot(path=str(images/'overview-desktop.png'),full_page=True);checks.append({'case':'secure_login_and_real_model_overview','status':'passed'})
            routes={'segments':'Segmentation explorer','customers':'Customer profiles','campaign':'Campaign targeting simulator','models':'Model leaderboard','calibration':'Calibration & decision reliability','explain':'Explainability','subgroups':'Subgroup performance','drift':'Drift monitoring & data quality','batch':'Batch CSV scoring','history':'Experiment & model history','followup':'Follow-up research'}
            for route,title in routes.items():
                page.locator(f'nav button[data-page="{route}"]').click();page.locator('h1').filter(has_text=title).wait_for()
                assert not page.locator('.error').count(),route
                if route=='campaign':page.locator('#scenarioresults .bigvalue').wait_for();page.screenshot(path=str(images/'campaign-desktop.png'),full_page=True)
                if route=='followup':page.screenshot(path=str(images/'followup-desktop.png'),full_page=True)
                if route=='batch':
                    with page.expect_download() as download:page.locator('a[download]').click()
                    path=download.value.path();page.locator('#csvfile').set_input_files({'name':'features.csv','mimeType':'text/csv','buffer':Path(path).read_bytes()});page.locator('#scorecsv').click();page.locator('#batchresults .badge').wait_for()
                checks.append({'case':route,'status':'passed'})
            page.locator('#signout').click();page.locator('#loginform').wait_for();page.locator('#credential').fill(tokens['reader']);page.locator('#loginform button').click();page.locator('h1').filter(has_text='Intelligence overview').wait_for();assert page.locator('nav button[data-page="customers"]').is_hidden();checks.append({'case':'reader_role_navigation_and_signout','status':'passed'})
            mobile=browser.new_page(viewport={'width':390,'height':844});mobile.goto('http://127.0.0.1:8001/',wait_until='networkidle');mobile.locator('#credential').fill(tokens['analyst']);mobile.locator('#loginform button').click();mobile.locator('h1').filter(has_text='Intelligence overview').wait_for();assert not mobile.evaluate('document.documentElement.scrollWidth>window.innerWidth');mobile.screenshot(path=str(images/'overview-mobile.png'),full_page=True);mobile.locator('#menu').click();mobile.locator('nav button[data-page="campaign"]').click();mobile.locator('#scenarioresults .bigvalue').wait_for();assert not mobile.evaluate('document.documentElement.scrollWidth>window.innerWidth');mobile.screenshot(path=str(images/'campaign-mobile.png'),full_page=True);checks.append({'case':'secure_mobile_390_navigation','status':'passed'})
            # No persistent browser credential storage.
            assert mobile.evaluate('localStorage.length+sessionStorage.length')==0
            browser.close()
        if errors:raise RuntimeError(str(errors))
        dump(DOC/'BROWSER_VALIDATION.json',{'status':'passed','checks':checks,'page_errors':errors,'tls_note':'HTTP loopback for QA only; HTTPS enforcement separately tested in API suite; no real certificate/reverse proxy claim','credential_persistence':'page memory only','screenshots':len(list(images.glob('*.png')))})
    finally:
        server.terminate();server.wait(timeout=20);logs.close()
    print('secure browser QA passed',len(checks),flush=True)

if __name__=='__main__':run()

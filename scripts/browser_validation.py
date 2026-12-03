"""Actual installed Chrome against local FastAPI; desktop/mobile interactions."""
import json
from pathlib import Path
import time
from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'technical_handoff'/'screenshots';OUT.mkdir(parents=True,exist_ok=True)
checks=[];errors=[]
with sync_playwright() as p:
    browser=p.chromium.launch(channel='chrome',headless=True)
    page=browser.new_page(viewport={'width':1440,'height':1000},device_scale_factor=1)
    page.on('pageerror',lambda e:errors.append(str(e)))
    response=page.goto('http://127.0.0.1:8000/',wait_until='networkidle')
    assert response.status==200
    page.locator('h1').filter(has_text='Intelligence overview').wait_for()
    page.screenshot(path=str(OUT/'overview-desktop.png'),full_page=True)
    checks.append({'view':'overview','viewport':[1440,1000],'status':'passed'})
    sections={'segments':'Segmentation explorer','customers':'Customer profiles','campaign':'Campaign targeting simulator','models':'Model leaderboard','calibration':'Calibration & decision reliability','explain':'Explainability','subgroups':'Subgroup performance','drift':'Drift monitoring & data quality','batch':'Batch CSV scoring','history':'Experiment & model history'}
    for route,title in sections.items():
        page.locator(f'nav button[data-page="{route}"]').click()
        page.locator('h1').filter(has_text=title).wait_for()
        page.wait_for_timeout(150)
        assert not page.locator('.error').count(),(route,page.locator('.error').all_text_contents())
        checks.append({'view':route,'status':'passed'})
        if route in ['segments','campaign','models','calibration']:page.screenshot(path=str(OUT/f'{route}-desktop.png'),full_page=True)
        if route=='segments':
            page.locator('#representation').select_option('mixed_standard_2.0');assert page.locator('tbody tr').count()>0
        if route=='customers':
            page.locator('[data-key]').first.click();page.locator('#customerdetail h2').wait_for();assert 'Local' not in page.locator('#customerdetail').inner_text() or page.locator('#customerdetail table').count()>0
        if route=='campaign':
            page.locator('#scenarioresults .bigvalue').wait_for();page.locator('input[name="total_budget"]').fill('40');page.locator('button[type="submit"]').click();page.wait_for_timeout(400)
            with page.expect_download() as download:page.locator('#export').click()
            downloaded=download.value;downloaded.save_as(str(ROOT/'runs'/'v1'/'browser_targeting_export.csv'))
            assert downloaded.suggested_filename.endswith('.csv')
        if route=='batch':
            response=page.request.get('http://127.0.0.1:8000/api/template.csv');content=response.body()
            page.locator('#csvfile').set_input_files({'name':'customer-features.csv','mimeType':'text/csv','buffer':content})
            page.locator('#scorecsv').click();page.locator('#batchresults .badge').wait_for();assert '3 customers scored' in page.locator('#batchresults').inner_text()
            page.locator('#csvfile').set_input_files({'name':'invalid.csv','mimeType':'text/csv','buffer':b'invalid\n1\n'})
            page.locator('#scorecsv').click();page.locator('#batchresults .error').wait_for()
            checks.append({'interaction':'valid_and_invalid_batch_upload','status':'passed'})
    for width in [390,768]:
        mobile=browser.new_page(viewport={'width':width,'height':844},device_scale_factor=1)
        mobile.goto('http://127.0.0.1:8000/',wait_until='networkidle');mobile.locator('h1').wait_for()
        overflow=mobile.evaluate('document.documentElement.scrollWidth > window.innerWidth')
        assert not overflow,f'layout overflow at {width}'
        mobile.screenshot(path=str(OUT/f'overview-{width}.png'),full_page=True)
        if width==390:
            mobile.locator('#menu').click();mobile.locator('nav button[data-page="campaign"]').click();mobile.locator('#scenarioresults .bigvalue').wait_for()
            assert not mobile.evaluate('document.documentElement.scrollWidth > window.innerWidth')
            mobile.screenshot(path=str(OUT/'campaign-mobile.png'),full_page=True)
        checks.append({'interaction':'responsive_layout_and_navigation','viewport':[width,844],'horizontal_overflow':overflow,'status':'passed'});mobile.close()
    browser.close()
assert not errors,errors
(ROOT/'runs'/'v1'/'browser_results.json').write_text(json.dumps({'status':'passed','browser':'installed Google Chrome via Playwright','headless':True,'checks':checks,'page_errors':errors,'screenshots':[str(x.relative_to(ROOT)) for x in OUT.glob('*.png')]},indent=2),encoding='utf-8')
print('browser checks passed',len(checks))

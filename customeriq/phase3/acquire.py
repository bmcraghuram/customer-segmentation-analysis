"""Bounded public-source acquisition. Raw files are local and never served."""
import io,json,urllib.request,zipfile
from .common import OUT,DOC,preserve
from ..io import dump,sha,read

HILLSTROM_SHA256='0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece'

def download(url,path,limit):
    if path.exists():return
    req=urllib.request.Request(url,headers={'User-Agent':'CustomerIQ noncommercial reproducible research'})
    temp=path.with_suffix(path.suffix+'.part');size=0
    try:
        with urllib.request.urlopen(req,timeout=90) as response,temp.open('wb') as f:
            while chunk:=response.read(1024*1024):
                size+=len(chunk)
                if size>limit:raise ValueError('Acquisition exceeds bound')
                f.write(chunk)
        temp.replace(path)
    finally:
        if temp.exists():temp.unlink()

def run():
    preserve();folder=OUT/'data';folder.mkdir(exist_ok=True);records=[]
    prior=DOC/'DATASET_PROVENANCE.json'
    if prior.exists() and (folder/'online_retail_ii.zip').exists() and (folder/'hillstrom.csv').exists():
        old=read(prior);expected={r['dataset']:r.get('sha256') for r in old}
        if sha(folder/'online_retail_ii.zip')!=expected['Online Retail II'] or sha(folder/'hillstrom.csv')!=expected['Hillstrom']:raise ValueError('Cached source fingerprint mismatch')
        print('Cached source fingerprints verified; original transport provenance retained',flush=True);return
    url='https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip'
    archive=folder/'online_retail_ii.zip';download(url,archive,60_000_000)
    if prior.exists():
        expected=next(r['sha256'] for r in read(prior) if r['dataset']=='Online Retail II')
        if sha(archive)!=expected:raise ValueError('Retail source differs from recorded acquisition')
    workbook=folder/'online_retail_II.xlsx'
    with zipfile.ZipFile(archive) as z:
        member=z.getinfo('online_retail_II.xlsx')
        if member.file_size>60_000_000:raise ValueError('Workbook exceeds bound')
        if not workbook.exists():workbook.write_bytes(z.read(member))
    records.append({'dataset':'Online Retail II','source':url,'documentation':'https://archive.ics.uci.edu/dataset/502/online+retail+ii','doi':'10.24432/C5CG6D','license':'CC BY 4.0','author':'Daqing Chen','sha256':sha(archive),'bytes':archive.stat().st_size,'extracted_sha256':sha(workbook),'window':'2009-12-01 through 2011-12-09','outcome':'strictly subsequent gross positive spending GBP and purchase occasions','treatment':'none; observational','dictionary':{'Invoice':'invoice; C prefix cancellation','StockCode':'product code','Quantity':'units','InvoiceDate':'transaction timestamp','Price':'GBP unit price','Customer ID':'customer key','Country':'country; no channel available'}})
    filename='Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv'
    attempts=[];chosen=None
    if prior.exists() and (folder/'hillstrom.csv').exists():chosen=next(r['source'] for r in read(prior) if r['dataset']=='Hillstrom')
    for url in ['https://www.minethatdata.com/'+filename,'https://minethatdata.com/'+filename,'http://www.minethatdata.com/'+filename]:
        if chosen:break
        try:download(url,folder/'hillstrom.csv',10_000_000);chosen=url;break
        except Exception as exc:attempts.append({'url':url,'error':type(exc).__name__+': '+str(exc)})
    if chosen:
        if sha(folder/'hillstrom.csv')!=HILLSTROM_SHA256:raise ValueError('Hillstrom bytes differ from the pinned official TensorFlow Datasets checksum')
        f=folder/'hillstrom.csv';records.append({'dataset':'Hillstrom','source':chosen,'documentation':'https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html','author':'Kevin Hillstrom / MineThatData (2008)','license':'No formal redistribution license found. Author publicly invites dataset analysis. Local noncommercial analysis only; no raw redistribution or commercial permission implied.','sha256':sha(f),'bytes':f.stat().st_size,'window':'historical prior 12 months; outcomes two weeks after randomized email; calendar dates unavailable','treatment':'1/3 Mens E-Mail, 1/3 Womens E-Mail, 1/3 No E-Mail per publisher','dictionary':{'recency':'months since purchase','history':'prior year dollar spending','history_segment':'derived prior-spend category','mens':'prior mens-category purchase','womens':'prior womens-category purchase','zip_code':'Urban/Suburban/Rural','newbie':'new during prior12months','channel':'prior-year channel','segment':'random assignment arm','visit':'two-week website visit','conversion':'two-week purchase','spend':'two-week dollar spending'},'transport_attempts':attempts})
    else:records.append({'dataset':'Hillstrom','status':'blocked','attempts':attempts})
    records.append({'dataset':'Criteo Uplift','status':'not_acquired_optional','license':'CC BY-NC-SA 4.0','source':'https://ailab.criteo.com/criteo-uplift-prediction-dataset/','reason':'25M rows optional; privacy subsampling changes original incrementality; no necessary additional evidence under bounded CPU study'})
    dump(DOC/'DATASET_PROVENANCE.json',records);print('Acquisition complete',[(r['dataset'],r.get('status','acquired')) for r in records],flush=True)

if __name__=='__main__':run()

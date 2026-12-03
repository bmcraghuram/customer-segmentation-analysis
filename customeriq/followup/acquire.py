"""Audited public datasets from UCI; no arbitrary archive extraction."""
import io
import zipfile
import urllib.request
from .common import OUT,DOC
from ..io import dump,sha

def run():
    folder=OUT/'data';folder.mkdir(exist_ok=True)
    specifications=[('bank','222/bank+marketing.zip','https://archive.ics.uci.edu/dataset/222/bank+marketing','Moro, Rita and Cortez (2014), DOI 10.24432/C5K306','term deposit subscription'),('coil','125/insurance+company+benchmark+coil+2000.zip','https://archive.ics.uci.edu/dataset/125/insurance+company+benchmark+coil+2000','van der Putten (2000), DOI 10.24432/C5630S','existing caravan insurance ownership')]
    evidence=[]
    wanted={'bank-full.csv','bank-names.txt','ticdata2000.txt','ticeval2000.txt','tictgts2000.txt','ticdatadescr.txt'}
    for name,relative,source,citation,outcome in specifications:
        url='https://archive.ics.uci.edu/static/public/'+relative;archive=folder/(name+'.zip')
        if not archive.exists():
            with urllib.request.urlopen(url,timeout=60) as response:content=response.read(20_000_001)
            if len(content)>20_000_000:raise ValueError('Archive size limit')
            archive.write_bytes(content)
        extracted=[]
        def unpack(content,depth=0):
            if depth>1:raise ValueError('Excessive nesting')
            with zipfile.ZipFile(io.BytesIO(content)) as z:
                for info in z.infolist():
                    basename=info.filename.replace('\\','/').split('/')[-1]
                    if info.file_size>20_000_000:raise ValueError('Expanded member limit')
                    if basename.lower() in wanted:
                        target=folder/basename.lower();target.write_bytes(z.read(info));extracted.append({'file':target.name,'bytes':target.stat().st_size,'sha256':sha(target)})
                    elif basename=='bank.zip':unpack(z.read(info),depth+1)
        unpack(archive.read_bytes())
        evidence.append({'dataset':name,'url':url,'archive_sha256':sha(archive),'license':'CC BY 4.0 as declared by UCI dataset page','license_source':source,'citation':citation,'outcome':outcome,'purpose':'separate cross-dataset benchmark, not direct external validation','files':extracted})
    evidence[1]['license']='CONFLICT: current UCI CC BY 4.0 declaration; original enclosed TicDataDescr restricts noncommercial research/education and prohibits commercial demonstrations'
    evidence[1]['license_handling']='Use only for this noncommercial research benchmark; do not distribute acquired raw files or display COIL customer profiles in the application; redistribution/commercial rights unresolved'
    dump(DOC/'INDEPENDENT_DATASET_PROVENANCE.json',evidence)
    print('UCI acquisition complete',[(e['dataset'],len(e['files'])) for e in evidence],flush=True)

if __name__=='__main__':run()

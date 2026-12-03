"""Retain execution stdout/stderr as reviewable evidence, without live log churn."""
from pathlib import Path
import shutil
root=Path(__file__).resolve().parent.parent
out=root/'runs'/'v1'/'logs';out.mkdir(exist_ok=True)
for source in (root/'runs').glob('*.log'):
    if source.name=='server.log':continue
    shutil.copyfile(source,out/(source.stem+'.txt'))
print('preserved',len(list(out.glob('*.txt'))),'execution logs')

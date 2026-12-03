import hashlib
import numpy as np
import pandas as pd
import duckdb
from .common import OUT,DOC,preserve
from ..io import dump,csv,sha

TRAIN=['2010-09-01','2010-12-01','2011-03-01']
VALID='2011-06-01'
FINAL='2011-09-01'
FEATURES=['recency','purchase_days','spending','products','units','tenure','mean_purchase','interval_mean','interval_std','repeat_fraction','days_30','days_90','spend_30','spend_90']

def key(value):return hashlib.sha256(('customeriq-v3|'+str(value)).encode()).hexdigest()[:24]

def retail():
    preserve();path=OUT/'data/retail.parquet'
    if path.exists():
        conn=duckdb.connect();result=conn.execute('SELECT * FROM read_parquet(?)',[str(path)]).df();conn.close();return result
    workbook=OUT/'data/online_retail_II.xlsx';sheets=pd.read_excel(workbook,sheet_name=None,engine='openpyxl')
    frame=pd.concat(sheets.values(),ignore_index=True).rename(columns={'Invoice':'invoice','StockCode':'item','Description':'description','Quantity':'quantity','InvoiceDate':'date','Price':'price','Customer ID':'customer','Country':'country'})
    required={'invoice','item','quantity','date','price','customer'}
    if not required<=set(frame):raise ValueError('Unexpected Retail II schema')
    raw_n=len(frame);duplicates=int(frame.duplicated().sum());frame=frame.drop_duplicates();missing=int(frame.customer.isna().sum())
    frame['date']=pd.to_datetime(frame.date,errors='raise');frame['item']=frame.item.astype(str);frame['invoice']=frame.invoice.astype(str)
    eligible=frame.customer.notna()&(frame.quantity>0)&(frame.price>0)&~frame.invoice.str.upper().str.startswith('C')&frame.item.str.contains(r'\d',regex=True)
    clean=frame[eligible].copy();clean['customer']=clean.customer.astype('int64').astype(str).map(key);clean['sales']=clean.quantity*clean.price;clean['day']=clean.date.dt.floor('D')
    if not np.isfinite(clean[['quantity','price','sales']]).all().all():raise ValueError('Nonfinite transaction value')
    conn=duckdb.connect();conn.register('eligible_sales',clean);conn.execute('COPY eligible_sales TO ? (FORMAT PARQUET)',[str(path)]);conn.close()
    dump(DOC/'RETAIL_DATA_QUALITY.json',{'raw_lines':raw_n,'sheets':{k:len(v) for k,v in sheets.items()},'exact_duplicate_lines_removed':duplicates,'missing_customer_lines_after_dedup':missing,'eligible_positive_product_lines':len(clean),'excluded_other_lines':len(frame)-len(clean),'first_timestamp':str(clean.date.min()),'last_timestamp':str(clean.date.max()),'parquet_sha256':sha(path),'currency':'GBP; positive product gross sales only; refunds/cancellations excluded','identity':'opaque source customer ID; real identity unknown','channel':'not present; not engineered','duplicate_limitation':'Identical repeated legitimate lines may also be removed'})
    return clean

def snapshot(frame,cutoff,labels=True,horizon=90):
    cutoff=pd.Timestamp(cutoff);start=cutoff-pd.Timedelta(days=180)
    h=frame[(frame.date>=start)&(frame.date<cutoff)]
    daily=h.groupby(['customer','day'],as_index=False).agg(sales=('sales','sum'),units=('quantity','sum'))
    rows=[]
    for customer,g in daily.groupby('customer',sort=True):
        days=np.sort(g.day.to_numpy());interval=np.diff(days)/np.timedelta64(1,'D');n=len(g)
        row={'customer':customer,'cutoff':str(cutoff.date()),'recency':(cutoff-g.day.max()).days,'purchase_days':n,'spending':g.sales.sum(),'units':g.units.sum(),'tenure':(cutoff-g.day.min()).days,'mean_purchase':g.sales.mean(),'interval_mean':float(interval.mean()) if len(interval) else 180.,'interval_std':float(interval.std()) if len(interval) else 0.,'repeat_fraction':(n-1)/n}
        for window in [30,90]:
            recent=g[g.day>=cutoff-pd.Timedelta(days=window)];row['days_'+str(window)]=len(recent);row['spend_'+str(window)]=recent.sales.sum()
        rows.append(row)
    result=pd.DataFrame(rows).set_index('customer');result['products']=h.groupby('customer').item.nunique()
    all_daily=frame[frame.date<cutoff].groupby(['customer','day'],as_index=False).sales.sum()
    histories=all_daily.groupby('customer').agg(first=('day','min'),last=('day','max'),occasions=('day','count'),monetary=('sales','mean'))
    result['bg_frequency']=histories.occasions-1;result['bg_recency']=(histories['last']-histories['first']).dt.days;result['bg_age']=(cutoff-histories['first']).dt.days
    repeat=all_daily.sort_values('day').groupby('customer').cumcount()>0
    result['bg_monetary']=all_daily[repeat].groupby('customer').sales.mean().reindex(result.index).fillna(0)
    result['history_mean_purchase']=histories.monetary
    result=result.reset_index()
    if labels:result=attach_labels(frame,result,horizon)
    if result[FEATURES].isna().any().any():raise ValueError('Invalid temporal features')
    return result

def attach_labels(frame,features,horizon=90):
    result=features.copy();cutoff=pd.Timestamp(result.cutoff.iloc[0]);end=min(cutoff+pd.Timedelta(days=horizon),frame.date.max().floor('D')+pd.Timedelta(days=1))
    future=frame[(frame.date>=cutoff)&(frame.date<end)];daily=future.groupby(['customer','day'],as_index=False).sales.sum()
    sums=daily.groupby('customer').sales.sum();counts=daily.groupby('customer').size();first=daily.groupby('customer').day.min()
    result['future_spend']=result.customer.map(sums).fillna(0);result['future_count']=result.customer.map(counts).fillna(0)
    result['repeat']=(result.future_count>0).astype(int);result['inactivity']=1-result.repeat
    result['event']=result.repeat;follow=(end-cutoff).total_seconds()/86400
    result['duration']=result.customer.map((first-cutoff).dt.total_seconds()/86400).fillna(follow).clip(lower=.5)
    result['followup_days']=follow;return result

def hillstrom():
    frame=pd.read_csv(OUT/'data/hillstrom.csv')
    required={'segment','visit','conversion','spend','recency','history','mens','womens','newbie','zip_code','channel'}
    if not required<=set(frame):raise ValueError('Hillstrom schema mismatch')
    if set(frame.segment)!=set(['Mens E-Mail','Womens E-Mail','No E-Mail']):raise ValueError('Unexpected treatment arms')
    if not frame[['visit','conversion']].isin([0,1]).all().all() or (frame.spend<0).any():raise ValueError('Invalid Hillstrom outcome')
    predictors=['recency','history','mens','womens','newbie','zip_code','channel']
    frame['group']=frame[predictors].astype(str).agg('|'.join,axis=1).map(key)
    frame['customer']=[key('hillstrom-row-'+str(i)) for i in range(len(frame))]
    frame['partition']=frame.group.map(lambda s:'train' if int(hashlib.sha256(('20261203|'+s).encode()).hexdigest()[:8],16)%100<60 else 'selection' if int(hashlib.sha256(('20261203|'+s).encode()).hexdigest()[:8],16)%100<80 else 'final')
    return frame,predictors

if __name__=='__main__':
    if (OUT/'retail_final_predictions.csv').exists():raise RuntimeError('V3 temporal features are archived after final evaluation; use a new research version')
    f=retail()
    for date in TRAIN+[VALID,FINAL,'2011-11-01']:
        s=snapshot(f,date,labels=date not in [FINAL,'2011-11-01']);csv(OUT/('retail_'+date+'.csv'),s);print('Temporal snapshot',date,len(s),'labels',date not in [FINAL,'2011-11-01'],flush=True)
    h,_=hillstrom();private=OUT/'hillstrom_private';private.mkdir(exist_ok=True);csv(private/'partitions.csv',h[['customer','group','partition','segment']]);print('Hillstrom split identifiers saved locally',flush=True)

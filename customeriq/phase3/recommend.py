import os,sys,time
os.environ.setdefault('OMP_NUM_THREADS','2')
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.decomposition import TruncatedSVD
from threadpoolctl import threadpool_limits
from .common import OUT,DOC,preserve
from .data import retail,VALID,FINAL
from ..io import dump,read,csv,sha

def run(cutoff,tag):
    start=time.perf_counter();f=retail();date=pd.Timestamp(cutoff);h=f[f.date<date];future=f[(f.date>=date)&(f.date<date+pd.Timedelta(days=90))];eligible=pd.read_csv(OUT/('retail_'+cutoff+'.csv')).customer.tolist()
    customers=sorted(h.customer.unique());items=sorted(h.item.unique());ci={c:i for i,c in enumerate(customers)};ii={v:i for i,v in enumerate(items)}
    interactions=h.drop_duplicates(['customer','item','day']).groupby(['customer','item']).size().reset_index(name='n');matrix=sparse.coo_matrix((np.log1p(interactions.n),([ci[c] for c in interactions.customer],[ii[v] for v in interactions.item])),shape=(len(customers),len(items))).tocsr()
    cols=normalize(matrix.T).tocsr();similarity=(cols@cols.T).tocsr();similarity.setdiag(0);similarity.eliminate_zeros()
    # Keep 50 nearest item neighbours per item; sparse bounded candidate scoring.
    for r in range(similarity.shape[0]):
        a,b=similarity.indptr[r:r+2]
        if b-a>50:
            values=similarity.data[a:b];values[np.argpartition(values,-50)[:-50]]=0
    similarity.eliminate_zeros();model=TruncatedSVD(n_components=24,n_iter=5,random_state=17).fit(matrix);users=model.transform(matrix)
    np.savez_compressed(OUT/('recommend_'+tag+'_factors.npz'),item_factors=model.components_,customer_factors=users,items=np.asarray(items,dtype=str),customers=np.asarray(customers,dtype=str))
    sparse.save_npz(OUT/('recommend_'+tag+'_item_similarity.npz'),similarity)
    popularity=np.asarray((matrix>0).sum(axis=0)).ravel();future_sets=future.groupby('customer').item.agg(set).to_dict();rows=[];recs=[];catalog={n:set() for n in ['popularity','item_cosine','svd24']}
    for customer in eligible:
        i=ci[customer];scores={'popularity':popularity,'item_cosine':np.asarray((matrix[i]@similarity).toarray()).ravel(),'svd24':users[i]@model.components_};truth=future_sets.get(customer,set())
        for name,score in scores.items():
            order=np.lexsort((np.asarray(items),-score))[:20];pred=[items[j] for j in order];catalog[name].update(pred)
            for k in [10,20]:
                hit=np.array([v in truth for v in pred[:k]]);ideal=np.sum(1/np.log2(np.arange(2,min(len(truth),k)+2)));dcg=np.sum(hit/np.log2(np.arange(2,k+2)))
                rows.append({'customer':customer,'model':name,'k':k,'recall':float(hit.sum()/len(truth)) if truth else 0.,'ndcg':float(dcg/ideal) if ideal else 0.,'future_items':len(truth),'cold_items':len(truth-set(items))})
            recs.append({'customer':customer,'model':name,'items':'|'.join(pred),'cutoff':cutoff})
    metrics=pd.DataFrame(rows);summary=[]
    for (name,k),g in metrics.groupby(['model','k']):
        summary.append({'model':name,'k':k,'customers':len(g),'future_purchase_customers':int((g.future_items>0).sum()),'recall':g.recall.mean(),'ndcg':g.ndcg.mean(),'recall_conditional_future_purchase':g.loc[g.future_items>0,'recall'].mean(),'ndcg_conditional_future_purchase':g.loc[g.future_items>0,'ndcg'].mean(),'catalog_coverage_top20':len(catalog[name])/len(items),'catalog_size':len(items),'cold_item_fraction_of_relevance':g.cold_items.sum()/max(1,g.future_items.sum()),'cold_future_customers_without_history':len(set(future.customer)-set(customers)),'scope':'active-history customers, future-empty scores zero; repeat-item recommendation allowed'})
    csv(OUT/('recommend_'+tag+'_customer_metrics.csv'),metrics);csv(OUT/('recommend_'+tag+'_lists.csv'),recs);csv(DOC/('RECOMMENDATION_'+tag.upper()+'_RESULTS.csv'),summary)
    dump(OUT/('recommend_'+tag+'_config.json'),{'cutoff':cutoff,'horizon_days':90,'rank':24,'similarity':'cosine/log1p purchase-day counts; top50 neighbours; self-edge removed','repeat_items_allowed':True,'seed':17,'seconds':time.perf_counter()-start,'neural_status':'deferred; lightweight matrix factorization and item neighbours sufficient for bounded comparison','factors_sha256':sha(OUT/('recommend_'+tag+'_factors.npz'))});print('Recommendations complete',tag,'seconds',round(time.perf_counter()-start,1),flush=True)
    return pd.DataFrame(summary)

if __name__=='__main__':
    preserve()
    with threadpool_limits(2):
        if sys.argv[-1]=='develop':
            if (OUT/'recommend_final_customer_metrics.csv').exists():raise RuntimeError('V3 recommendation selection is frozen; use a new research version')
            metrics=run(VALID,'selection');best=metrics[metrics.k==20].sort_values(['ndcg','model'],ascending=[False,True]).iloc[0].model;dump(OUT/'recommendation_selection_freeze.json',{'winner':best,'selection_metric':'NDCG@20','selection_cutoff':VALID,'final_cutoff':FINAL,'protocol_sha256':sha(DOC/'RESEARCH_PROTOCOL.md'),'holdout_opened':False})
        else:
            if (OUT/'recommend_final_customer_metrics.csv').exists():raise RuntimeError('V3 final recommendation results already exist; use a new research version')
            read(OUT/'recommendation_selection_freeze.json');run(FINAL,'final')

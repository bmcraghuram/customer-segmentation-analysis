"""Strict chronological regression, retention, segmentation and survival study."""
import os,sys,time,traceback
os.environ.setdefault('OMP_NUM_THREADS','2')
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans,DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score,adjusted_rand_score,adjusted_mutual_info_score
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
from sklearn.linear_model import Ridge,LogisticRegression
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from .common import OUT,DOC,preserve
from .data import TRAIN,VALID,FINAL,FEATURES,retail,snapshot,attach_labels
from .portable import checked_export
from .statistics import value_metrics,binary_metrics,paired_mae,interval,cluster_draws
from ..io import dump,read,csv,sha

def transform(frame):return np.log1p(frame[FEATURES].to_numpy(float))
def read_snapshot(date):return pd.read_csv(OUT/('retail_'+date+'.csv'))

class Segments:
    def fit(self,x):
        self.models={};self.rows=[];self.pca=PCA(n_components=min(6,x.shape[1]),random_state=17).fit(x)
        for rep,z in [('raw',x),('pca',self.pca.transform(x))]:
            for family in ['kmeans','gmm']:
                for k in [3,5]:
                    m=KMeans(k,n_init=10,random_state=17).fit(z) if family=='kmeans' else GaussianMixture(k,covariance_type='diag',reg_covar=1e-4,random_state=17).fit(z)
                    labels=m.predict(z);counts=np.bincount(labels,minlength=k);score=silhouette_score(z,labels,sample_size=min(1500,len(z)),random_state=17)
                    name=f'{rep}_{family}_{k}';self.models[name]=m;self.rows.append({'model':name,'representation':rep,'k':k,'silhouette':score,'min_size_fraction':counts.min()/len(z),'selection_eligible':counts.min()/len(z)>=.02})
        eligible=[r for r in self.rows if r['model'].startswith('raw_kmeans') and r['selection_eligible']]
        self.chosen=sorted(eligible,key=lambda r:(-r['silhouette'],r['k']))[0]['model'] if eligible else 'raw_kmeans_3'
        self.density=DBSCAN(eps=1.5,min_samples=15,n_jobs=2).fit(x);return self
    def labels(self,x,name=None):
        name=name or self.chosen;z=self.pca.transform(x) if name.startswith('pca') else x
        return self.models[name].predict(z)
    def soft(self,x):return self.models['raw_gmm_3'].predict_proba(x)
    def density_labels(self,x):
        if not len(self.density.core_sample_indices_):return np.full(len(x),-1)
        from sklearn.neighbors import NearestNeighbors
        distance,idx=NearestNeighbors(n_neighbors=1).fit(self.density.components_).kneighbors(x)
        labels=self.density.labels_[self.density.core_sample_indices_][idx[:,0]];return np.where(distance[:,0]<=1.5,labels,-1)
    def state(self):
        models={}
        for name,m in self.models.items():
            models[name]={'centers':m.cluster_centers_} if hasattr(m,'cluster_centers_') else {'means':m.means_,'covariances':m.covariances_,'weights':m.weights_}
        return {'models':models,'chosen':self.chosen,'pca_mean':self.pca.mean_,'pca_components':self.pca.components_,'density_core':self.density.components_,'density_labels':self.density.labels_[self.density.core_sample_indices_],'density_eps':1.5,'inductive_density':'nearest core within eps else noise'}

def fit_models(train,evaluation,tag):
    folder=OUT/'retail_models'/tag;folder.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    scaler=StandardScaler().fit(transform(train));x=scaler.transform(transform(train));z=scaler.transform(transform(evaluation));seg=Segments().fit(x)
    dump(folder/'preprocessing.json',{'features':FEATURES,'log1p':True,'mean':scaler.mean_,'scale':scaler.scale_});dump(folder/'segments.json',seg.state());csv(folder/'segmentation_selection.csv',seg.rows)
    trainhard=seg.labels(x);evalhard=seg.labels(z);k=seg.models[seg.chosen].n_clusters
    rfm_frequency=float(train.purchase_days.median());rfm_monetary=float(train.spending.median())
    def rfm(f):return np.select([(f.recency<=30)&(f.purchase_days>=rfm_frequency)&(f.spending>=rfm_monetary),(f.recency>90)&(f.purchase_days<=2)],[0,2],default=1)
    trainrfm=rfm(train);evalrfm=rfm(evaluation)
    dump(folder/'rfm.json',{'frequency_median':rfm_frequency,'monetary_median':rfm_monetary,'recent_days':30,'inactive_days':90})
    xhard=np.c_[x,np.eye(k)[trainhard]];zhard=np.c_[z,np.eye(k)[evalhard]];xsoft=np.c_[x,seg.soft(x)];zsoft=np.c_[z,seg.soft(z)]
    predictions=evaluation[['customer','cutoff']].copy();results=[];parity=[];failures=[]
    for endpoint in ['spend','count']:
        y=train['future_'+endpoint].to_numpy();actual=evaluation.get('future_'+endpoint)
        baseline=evaluation['spending' if endpoint=='spend' else 'purchase_days'].to_numpy()/2
        predictions[endpoint+'__historical']=baseline
        rates=train.assign(rfm=trainrfm).groupby('rfm')['future_'+endpoint].mean().to_dict();rfmp=np.array([rates.get(i,float(y.mean())) for i in evalrfm]);predictions[endpoint+'__rfm_mean']=rfmp
        dump(folder/(endpoint+'__rfm_rates.json'),rates)
        if actual is not None:results.append({'endpoint':endpoint,'model':'rfm_mean',**value_metrics(actual,rfmp)})
        models={'ridge':(Ridge(alpha=10),x,z),'hist':(HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=15,l2_regularization=10,random_state=17,early_stopping=False),x,z),'hybrid_hard':(HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=15,l2_regularization=10,random_state=17,early_stopping=False),xhard,zhard),'hybrid_soft':(HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=15,l2_regularization=10,random_state=17,early_stopping=False),xsoft,zsoft)}
        from catboost import CatBoostRegressor
        models['catboost']=(CatBoostRegressor(iterations=150,depth=5,learning_rate=.05,l2_leaf_reg=10,loss_function='RMSE',verbose=False,thread_count=2,random_seed=17,allow_writing_files=False),x,z)
        for name,(model,xx,zz) in models.items():
            begin=time.perf_counter();model.fit(xx,y);p=np.maximum(model.predict(zz),0);predictions[endpoint+'__'+name]=p
            parity.append(checked_export(model,folder/(endpoint+'__'+name+'.json'),zz))
            if actual is not None:results.append({'endpoint':endpoint,'model':name,'seconds':time.perf_counter()-begin,**value_metrics(actual,p)})
        if actual is not None:results.append({'endpoint':endpoint,'model':'historical','seconds':0,**value_metrics(actual,baseline)})
    # BG/NBD population parameters use the latest earlier landmark, not repeated snapshots.
    latest=train[train.cutoff==train.cutoff.max()];bg=None;gamma=None
    try:
        from lifetimes import BetaGeoFitter,GammaGammaFitter
        bg=BetaGeoFitter(penalizer_coef=.01).fit(latest.bg_frequency,latest.bg_recency,latest.bg_age)
        count=np.asarray(bg.conditional_expected_number_of_purchases_up_to_time(90,evaluation.bg_frequency,evaluation.bg_recency,evaluation.bg_age))
        if not np.isfinite(count).all() or (count<0).any():
            dump(folder/'bgnbd_failure.json',{'parameters':bg.params_.to_dict(),'nonfinite_predictions':int((~np.isfinite(count)).sum()),'n':len(count),'reason':'Official fixed-penalty BG/NBD boundary fit produces nonfinite predictions; excluded from complete-cohort numerical comparison, no hyperparameter rescue'})
            csv(folder/'bgnbd_failed_predictions.csv',{'customer':evaluation.customer,'prediction':count})
            raise ValueError('Nonfinite official BG/NBD predictions; see recorded parameter boundary and failed predictions')
        predictions['count__bgnbd']=count
        repeat=latest[(latest.bg_frequency>0)&(latest.bg_monetary>0)];association=float(spearmanr(repeat.bg_frequency,repeat.bg_monetary).statistic)
        dump(folder/'bgnbd.json',{'official':'lifetimes','parameters':bg.params_.to_dict(),'penalizer':.01,'fit_cutoff':latest.cutoff.iloc[0],'gamma_association':association,'gamma_eligible':abs(association)<.3,'likelihood_limitation':'first observed purchase is not necessarily acquisition; fixed population dropout/purchase assumptions'})
        if abs(association)<.3:
            gamma=GammaGammaFitter(penalizer_coef=.01).fit(repeat.bg_frequency,repeat.bg_monetary)
            if gamma.params_['q']<=1:raise ValueError('Gamma-Gamma population mean not finite: fitted q <= 1; compound spending model withheld')
            money=np.asarray(gamma.conditional_expected_average_profit(evaluation.bg_frequency,evaluation.bg_monetary));dump(folder/'gamma_gamma.json',{'parameters':gamma.params_.to_dict(),'penalizer':.01,'note':'library calls this profit; supplied data are gross purchase-day spending, not margin','assumption_screen':'absolute frequency/monetary Spearman <.3, not proof of independence'})
            predictions['spend__bgnbd_gamma']=count*money
        else:failures.append({'model':'Gamma-Gamma','status':'not_eligible','reason':'Prespecified dependence diagnostic abs(Spearman)>=.3','association':association})
        predictions['spend__bgnbd_observed_mean']=count*evaluation.history_mean_purchase
    except Exception as exc:failures.append({'model':'BG/NBD or Gamma-Gamma','status':'failed','error':type(exc).__name__+': '+str(exc),'traceback':traceback.format_exc()})
    for col in predictions:
        if '__bgnbd' in col and 'future_'+col.split('__')[0] in evaluation:results.append({'endpoint':col.split('__')[0],'model':col.split('__')[1],**value_metrics(evaluation['future_'+col.split('__')[0]],predictions[col])})
    for name,model,xx,zz in [('logistic',LogisticRegression(C=1,max_iter=1000),x,z),('hist',HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=15,l2_regularization=10,random_state=17,early_stopping=False),x,z),('hybrid_hard',HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=15,l2_regularization=10,random_state=17,early_stopping=False),xhard,zhard),('hybrid_soft',HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=15,l2_regularization=10,random_state=17,early_stopping=False),xsoft,zsoft)]:
        model.fit(xx,train.repeat);p=model.predict_proba(zz)[:,1];predictions['repeat__'+name]=p;parity.append(checked_export(model,folder/('repeat__'+name+'.json'),zz))
        if 'repeat' in evaluation:results.append({'endpoint':'repeat','model':name,**binary_metrics(evaluation.repeat,p)})
    # Cox: latest earlier cohort, explicit right censoring at 90d.
    try:
        from lifelines import CoxPHFitter
        from lifelines.utils import concordance_index
        sx=scaler.transform(transform(latest));survival=pd.DataFrame(sx,columns=FEATURES);survival['duration']=latest.duration.to_numpy();survival['event']=latest.event.to_numpy()
        cox=CoxPHFitter(penalizer=.1).fit(survival,'duration','event');zz=pd.DataFrame(z,columns=FEATURES);sf=cox.predict_survival_function(zz,times=[30,60,90]);predictions['repeat__cox']=1-sf.loc[90].to_numpy()
        state={'coefficients':cox.params_.to_dict(),'norm_mean':cox._norm_mean.to_dict(),'baseline_time':cox.baseline_cumulative_hazard_.index.to_numpy(),'baseline_cumulative_hazard':cox.baseline_cumulative_hazard_.iloc[:,0].to_numpy(),'penalizer':.1,'fit_cutoff':latest.cutoff.iloc[0],'administrative_horizon':90};dump(folder/'cox.json',state)
        hazard=cox.predict_partial_hazard(zz).to_numpy();manual=np.exp((z-np.array([state['norm_mean'][f] for f in FEATURES]))@np.array([state['coefficients'][f] for f in FEATURES]));parity.append({'model':'Cox hazard','maximum_parity_error':float(np.max(np.abs(manual-hazard)))})
        if 'repeat' in evaluation:
            results.append({'endpoint':'repeat','model':'cox',**binary_metrics(evaluation.repeat,predictions['repeat__cox']),'concordance':concordance_index(evaluation.duration,-hazard,evaluation.event)})
            for horizon in [30,60,90]:
                eligible=(evaluation.event==1)|(evaluation.followup_days>=horizon);target=((evaluation.event==1)&(evaluation.duration<horizon)).astype(int)
                results.append({'endpoint':'survival_'+str(horizon),'model':'cox','horizon_days':horizon,'censored_before_horizon_excluded':int((~eligible).sum()),**binary_metrics(target[eligible],(1-sf.loc[horizon].to_numpy())[eligible])})
        # Schoenfeld global diagnostic is exploratory; never a selection criterion.
        from lifelines.statistics import proportional_hazard_test
        diagnostic=proportional_hazard_test(cox,survival,time_transform='rank').summary
        csv(folder/'cox_ph_diagnostics.csv',diagnostic.reset_index())
    except Exception as exc:failures.append({'model':'Cox','status':'failed','error':type(exc).__name__+': '+str(exc),'traceback':traceback.format_exc()})
    for name in seg.models:predictions['segment__'+name]=seg.labels(z,name)
    predictions['segment__density']=seg.density_labels(z);predictions['segment__rfm']=evalrfm
    rates=train.assign(rfm=trainrfm).groupby('rfm')['repeat'].mean().to_dict();rfmp=np.array([rates.get(i,float(train.repeat.mean())) for i in evalrfm]);predictions['repeat__rfm_rate']=rfmp
    if 'repeat' in evaluation:results.append({'endpoint':'repeat','model':'rfm_rate',**binary_metrics(evaluation.repeat,rfmp)})
    if 'future_spend' in evaluation:
        for col in ['future_spend','future_count','repeat','inactivity','duration','event','followup_days']:predictions[col]=evaluation[col].to_numpy()
    csv(folder/'predictions.csv',predictions);csv(folder/'metrics.csv',results);dump(folder/'parity.json',parity);dump(folder/'failures.json',failures)
    dump(folder/'fit_record.json',{'training_rows':len(train),'training_unique_customers':train.customer.nunique(),'evaluation_n':len(evaluation),'seconds':time.perf_counter()-start,'training_cutoffs':sorted(train.cutoff.unique()),'tag':tag,'segmentation_choice':seg.chosen,'failures':failures,'deferred_neural':'No incremental architecture evidence justified beyond V2; bounded classical value benchmarks prioritized'})
    print('Retail fit complete',tag,len(evaluation),'seconds',round(time.perf_counter()-start,1),'failures',len(failures),flush=True)
    return predictions,pd.DataFrame(results)

def develop():
    if (OUT/'retail_final_predictions.csv').exists():raise RuntimeError('V3 selection is frozen after final evaluation; use a new research version')
    preserve();train=pd.concat([read_snapshot(d) for d in TRAIN],ignore_index=True);val=read_snapshot(VALID)
    fit_models(train[train.cutoff<TRAIN[-1]],read_snapshot(TRAIN[-1]),'rolling_2011-03-01')
    predictions,metrics=fit_models(train,val,'selection');winners={}
    for endpoint in ['spend','count']:
        candidates=metrics[metrics.endpoint==endpoint].sort_values(['mae','rmse','model']);winners[endpoint]=candidates.iloc[0].model
    candidates=metrics[metrics.endpoint=='repeat'].sort_values(['ap','brier'],ascending=[False,True]);winners['repeat']=candidates.iloc[0].model
    dump(OUT/'retail_selection_freeze.json',{'protocol_sha256':sha(DOC/'RESEARCH_PROTOCOL.md'),'winners':winners,'training_cutoffs':TRAIN,'selection_cutoff':VALID,'final_cutoff':FINAL,'holdout_opened':False,'primary_spending_comparison':'selected versus historical','meaningful_mae_reduction_fraction':.05})
    csv(DOC/'RETAIL_SELECTION_RESULTS.csv',metrics)

def evaluate():
    if (OUT/'retail_final_predictions.csv').exists():raise RuntimeError('V3 final retail results already exist; use a new research version')
    preserve();freeze=read(OUT/'retail_selection_freeze.json');frame=retail();train=pd.concat([read_snapshot(d) for d in TRAIN+[VALID]],ignore_index=True);test=attach_labels(frame,read_snapshot(FINAL))
    predictions,metrics=fit_models(train,test,'final');csv(DOC/'CUSTOMER_VALUE_RESULTS.csv',metrics[metrics.endpoint.isin(['spend','count'])]);csv(DOC/'RETENTION_SURVIVAL_RESULTS.csv',metrics[~metrics.endpoint.isin(['spend','count'])])
    csv(OUT/'retail_final_predictions.csv',predictions);chosen=freeze['winners']['spend'];primary=paired_mae(test.future_spend,predictions.spend__historical,predictions['spend__'+chosen],test.customer);primary.update(selected_model=chosen,relative_mae_reduction=primary['difference_mae_improvement']/np.abs(test.future_spend-predictions.spend__historical).mean(),meaningful_reduction=.05);dump(DOC/'VALUE_PRIMARY_HYPOTHESIS.json',primary)
    ablations=[]
    for endpoint in ['spend','count']:
        for name in ['hybrid_hard','hybrid_soft']:ablations.append({'endpoint':endpoint,'comparison':name+' versus direct HistGB',**paired_mae(test['future_'+endpoint],predictions[endpoint+'__hist'],predictions[endpoint+'__'+name],test.customer)})
    csv(DOC/'SEGMENTATION_DOWNSTREAM_COMPARISON.csv',ablations)
    validation=pd.read_csv(OUT/'retail_models/selection/predictions.csv');uncertainty=[];calibration=[]
    for endpoint in ['spend','count']:
        selected=freeze['winners'][endpoint];residual=np.abs(validation['future_'+endpoint]-validation[endpoint+'__'+selected]);q=float(np.quantile(residual,min(1,np.ceil((len(residual)+1)*.9)/len(residual)),method='higher'));actual=test['future_'+endpoint].to_numpy();p=predictions[endpoint+'__'+selected].to_numpy();lo=np.maximum(0,p-q);hi=p+q
        uncertainty.append({'endpoint':endpoint,'model':selected,'validation_absolute_residual_q90':q,'final_empirical_coverage':float(np.mean((actual>=lo)&(actual<=hi))),'mean_interval_width':float((hi-lo).mean()),'scope':'historical validation residual intervals; no finite-sample guarantee under temporal shift'})
        predictions[endpoint+'__lower90']=lo;predictions[endpoint+'__upper90']=hi
        for b in range(10):
            idx=np.array_split(np.argsort(p,kind='stable'),10)[b];calibration.append({'endpoint':endpoint,'bin':b,'n':len(idx),'observed_mean':float(actual[idx].mean()),'predicted_mean':float(p[idx].mean())})
    csv(DOC/'VALUE_UNCERTAINTY.csv',uncertainty);csv(DOC/'VALUE_CALIBRATION.csv',calibration);csv(OUT/'retail_final_predictions.csv',predictions)
    profiles=[];stability=[];previous=validation.set_index('customer');common=predictions[predictions.customer.isin(previous.index)].set_index('customer')
    # Both selection and final fits have independent outcome-free representations;
    # ARI is label-permutation invariant and includes population/refit drift.
    for col in [c for c in predictions if c.startswith('segment__')]:
        a=previous.loc[common.index,col];b=common[col];stability.append({'model':col.removeprefix('segment__'),'shared_customers':len(common),'ari':adjusted_rand_score(a,b),'ami':adjusted_mutual_info_score(a,b),'noise_rate_final':float((predictions[col]==-1).mean()),'scope':'same customer profiles over time plus refitted historical representations'})
        for segment,g in predictions.groupby(col):profiles.append({'model':col.removeprefix('segment__'),'segment':segment,'n':len(g),'future_spend_mean':g.future_spend.mean(),'repeat_rate':g.repeat.mean()})
    csv(DOC/'SEGMENTATION_RESULTS.csv',pd.read_csv(OUT/'retail_models/final/segmentation_selection.csv'));csv(DOC/'SEGMENT_STABILITY.csv',stability);csv(DOC/'SEGMENT_PROFILES.csv',profiles)
    # Partial-followup November cohort: survival-only, never label as 90d non-buyers.
    censored=attach_labels(frame,read_snapshot('2011-11-01'));state=read(OUT/'retail_models/final/cox.json') if (OUT/'retail_models/final/cox.json').exists() else None
    if state:
        prep=read(OUT/'retail_models/final/preprocessing.json');x=(transform(censored)-np.asarray(prep['mean']))/np.asarray(prep['scale']);hazard=np.exp((x-np.array([state['norm_mean'][f] for f in FEATURES]))@np.array([state['coefficients'][f] for f in FEATURES]));from lifelines.utils import concordance_index
        dump(DOC/'CENSORED_COHORT_SURVIVAL.json',{'cutoff':'2011-11-01','n':len(censored),'followup_days':float(censored.followup_days.iloc[0]),'events':int(censored.event.sum()),'right_censored':int((1-censored.event).sum()),'concordance':concordance_index(censored.duration,-hazard,censored.event),'scope':'exploratory partial-followup concordance; no fully observed 90d outcome claim'})
    dump(DOC/'TEMPORAL_SPLIT_INVENTORY.json',[{'cutoff':d,'role':'final' if d==FINAL else 'selection' if d==VALID else 'partial_censoring' if d=='2011-11-01' else 'train','observation_days':180,'prediction_days':90,'n':len(read_snapshot(d)),'feature_fingerprint':sha(OUT/('retail_'+d+'.csv'))} for d in TRAIN+[VALID,FINAL,'2011-11-01']])

if __name__=='__main__':
    with threadpool_limits(2):develop() if sys.argv[-1]=='develop' else evaluate()

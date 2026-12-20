"""SKAB V2 C2 — diagnostic random endpoint split vs frozen experiment split.
The random protocol is deliberately non-independent (overlapping experiments and
windows). Never use its models/thresholds for the official evaluation.
"""
import argparse, datetime, hashlib, json, os, zipfile, time
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import numpy as np
import pandas as pd
import joblib, sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.metrics import average_precision_score, precision_recall_curve, auc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

KEY=['experiment','row_id']
SENSORS=['Accelerometer1RMS','Accelerometer2RMS','Current','Pressure','Temperature','Thermocouple','Voltage','Volume Flow RateRMS']
MODELS=['IF','T2','SPE','OCSVM','LSTM']; SEED=42
NAMES=['Isolation Forest','PCA T²','PCA SPE','One-Class SVM','LSTM AE']
COLORS=['#35618D','#238C83','#8A65A8','#D28A2F','#B95263']
ZIP='Resultados_SKAB_2_19_B_Comparacao_Protocolos.zip'
SOURCES={
 '14':('Resultados_SKAB_2_14_Avaliacao_Final_Teste.zip','b3260336174d1041b821e9cb280c006381e7f81115cf057e4f82cd0529aed5da'),
 '19A':('Resultados_SKAB_2_19_A_EDA_Clustering.zip','f6ce659cc164a4996ddfdaf5664992cbb905e9e16ec092343f3bfdc17301a467')}
RAW={
 'train':('02_preparacao_temporal/2_03_20261210T024827_046418Z/dados_preparados/dados_temporais_train_2_03.csv','fcf81c5f6414de54a2032a9346f78858058488c965deb1aa8b91b982b6c671ff'),
 'test':('02_preparacao_temporal/2_03_20261210T024827_046418Z/dados_preparados/dados_temporais_test_2_03.csv','14afb6d4918a6fc983ae04dddc9846b1c82aa6a5aca4a2aff7602df995f30529')}

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def dump(p,obj):p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')

def features(X):
    X=np.asarray(X,dtype=np.float64)
    return np.stack([X.mean(1),np.median(X,axis=1),X.std(1),X[:,-1,:],X[:,-1,:]-X[:,0,:],np.abs(np.diff(X,axis=1)).mean(1)],axis=2).reshape(len(X),48)

def score(name,m,x):
    if name in ('IF','OCSVM'):return -m.score_samples(x)
    t=m.transform(x)
    if name=='T2':
        if np.any(m.explained_variance_<=np.finfo(float).eps*max(m.explained_variance_)*8):raise ValueError('Numerically null PCA eigenvalue')
        return np.sum(t*t/m.explained_variance_,axis=1)
    return np.sum((x-m.inverse_transform(t))**2,axis=1)

def temporal_indices(d,train_mask,test_mask):
    """Position indices: training windows are complete, normal, stride 10;
    random endpoint membership determines fit/evaluation; contextual rows can overlap.
    Evaluation windows are causal with first-value left padding within each segment."""
    tr=[];te=[];ends=[]
    normal=d.anomaly.to_numpy()==0
    for _,g in d.groupby(['experiment','segmento'],sort=False):
        ids=g.index.to_numpy();n=len(ids);a=0
        while a<n:
            if not normal[ids[a]]:a+=1;continue
            b=a+1
            while b<n and normal[ids[b]]:b+=1
            for j in range(a,b-59,10):
                w=ids[j:j+60]
                if train_mask[w[-1]]:tr.append(w)
            a=b
        for j in np.flatnonzero(test_mask[ids]):
            a=max(0,j-59);w=ids[a:j+1];te.append(np.r_[np.repeat(w[0],60-len(w)),w]);ends.append(ids[j])
    return np.asarray(tr,dtype=int).reshape(-1,60),np.asarray(te,dtype=int).reshape(-1,60),np.asarray(ends,dtype=int)

def metrics(y,p,s):
    y=np.asarray(y);p=np.asarray(p);s=np.asarray(s)
    tn=int(((y==0)&(p==0)).sum());fp=int(((y==0)&(p==1)).sum());fn=int(((y==1)&(p==0)).sum());tp=int(((y==1)&(p==1)).sum())
    div=lambda a,b:a/b if b else float('nan')
    ap=pr=float('nan')
    if len(np.unique(y))==2:
        ap=float(average_precision_score(y,s));prec,rec,_=precision_recall_curve(y,s);pr=float(auc(rec,prec))
    return dict(n=len(y),n_normal=tn+fp,n_anomaly=fn+tp,TN=tn,FP=fp,FN=fn,TP=tp,FPR=div(fp,tn+fp),recall=div(tp,tp+fn),precision=div(tp,tp+fp),F1=div(2*tp,2*tp+fp+fn),accuracy=div(tp+tn,len(y)),AP=ap,AUC_PR_trapezoidal=pr)

def comparisons(group,random):
    matched=group.merge(random,on=['modelo']+KEY,suffixes=('_group','_random'),validate='one_to_one')
    assert len(matched)>0 and (matched.y_true_group==matched.y_true_random).all()
    rows=[];curves=[]
    for m in MODELS:
        a=group[group.modelo==m];b=random[random.modelo==m];c=matched[matched.modelo==m]
        for scope,protocol,y,s,p,q in [
          ('full','group',a.y_true,a.y_score,a.y_pred,a.y_pred_complementar),
          ('full','random',b.y_true,b.y_score,b.y_pred,b.y_pred_complementar),
          ('matched','group',c.y_true_group,c.y_score_group,c.y_pred_group,c.y_pred_complementar_group),
          ('matched','random',c.y_true_random,c.y_score_random,c.y_pred_random,c.y_pred_complementar_random)]:
            for policy,alarm in [('P95',p),('complementary',q)]:rows.append(dict(modelo=m,scope=scope,protocol=protocol,policy=policy,**metrics(y,alarm,s)))
            prec,rec,_=precision_recall_curve(y,s)
            curves.extend(dict(modelo=m,scope=scope,protocol=protocol,precision=float(x),recall=float(z)) for x,z in zip(prec,rec))
    df=pd.DataFrame(rows);delta=[]
    for (m,scope,policy),g in df.groupby(['modelo','scope','policy'],sort=False):
        a=g.set_index('protocol');delta.append(dict(modelo=m,scope=scope,policy=policy,**{'delta_'+col:a.loc['random',col]-a.loc['group',col] for col in ['AP','AUC_PR_trapezoidal','FPR','recall','precision','F1','accuracy']}))
    return df,pd.DataFrame(delta),pd.DataFrame(curves),matched

def figures(out,dpi,results,curves,overlap,history):
    png=out/'en/graficos_png';pdf=out/'en/graficos_pdf';png.mkdir(parents=True);pdf.mkdir(parents=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'figure.facecolor':'white','savefig.facecolor':'white'})
    def save(fig,name):
        fig.tight_layout();fig.savefig(png/f'{name}.png',dpi=dpi,bbox_inches='tight');fig.savefig(pdf/f'{name}.pdf',dpi=dpi,bbox_inches='tight');plt.close(fig);print('Figure:',name,flush=True)
    for scope in ['full','matched']:
        r=results[(results.scope==scope)&(results.policy=='P95')]
        fig,axs=plt.subplots(2,2,figsize=(10,7),sharex=True);x=np.arange(5)
        for ax,(col,label) in zip(axs.flat,[('AP','Average precision'),('recall','Recall'),('FPR','False positive rate'),('F1','F1-score')]):
            for offset,protocol,color in [(-.19,'group','#35618D'),(.19,'random','#D28A2F')]:
                vals=r[r.protocol==protocol].set_index('modelo').reindex(MODELS)[col];ax.bar(x+offset,vals,.36,label={'group':'Experiment split','random':'Random split (non-independent)'}[protocol],color=color)
            ax.set(ylabel=label,ylim=(0,1.05),xticks=x,xticklabels=['IF','T²','SPE','OCSVM','LSTM']);ax.grid(axis='y',alpha=.18)
        axs[0,0].legend(fontsize=8);fig.suptitle('P95 comparison — '+('all test rows (different cohorts)' if scope=='full' else 'identical held-out rows (matched cohort)'));save(fig,'01_full_metrics' if scope=='full' else '02_matched_metrics')
    fig,axs=plt.subplots(2,3,figsize=(11,7),sharex=True,sharey=True)
    for i,m in enumerate(MODELS):
        ax=axs.flat[i];g=curves[(curves.scope=='matched')&(curves.modelo==m)]
        for p,style,color in [('group','-','#35618D'),('random','--','#D28A2F')]:
            h=g[g.protocol==p];ax.plot(h.recall,h.precision,style,color=color,label={'group':'Experiment split','random':'Random split'}[p],lw=1.6)
        r=results[(results.scope=='matched')&(results.modelo==m)&(results.policy=='P95')].iloc[0];ax.axhline(r.n_anomaly/r.n,color='gray',ls=':',label='Prevalence');ax.set(title=NAMES[i],xlabel='Recall',ylabel='Precision',xlim=(0,1),ylim=(0,1.02));ax.grid(alpha=.15)
    axs.flat[5].axis('off');handles,labels=axs.flat[0].get_legend_handles_labels();axs.flat[5].legend(handles,labels,loc='center',frameon=False);fig.suptitle('Precision–recall curves — matched test observations');save(fig,'03_matched_pr_curves')
    fig,ax=plt.subplots(figsize=(8,4.5));labels=['Experiments in both splits','Training windows containing\nrandom test readings','Test windows sharing\ntraining-window readings'];v=[overlap['shared_experiments']/overlap['random_test_experiments'],overlap['train_windows_with_test_rows']/overlap['train_windows'],overlap['test_windows_with_train_window_rows']/overlap['test_windows']];ax.barh(labels,np.array(v)*100,color='#D28A2F');ax.set(xlabel='Fraction (%)',xlim=(0,110),title='Measured overlap in random protocol');ax.invert_yaxis()
    for i,a in enumerate(v):ax.text(a*100+1,i,f'{a*100:.1f}%',va='center')
    save(fig,'04_random_overlap')
    fig,ax=plt.subplots(figsize=(7,4));ax.plot(history.epoch,history.loss,color='#B95263');ax.set(xlabel='Epoch',ylabel='Training MSE',title='Auxiliary LSTM — random protocol only');ax.grid(alpha=.2);save(fig,'05_auxiliary_lstm_loss')

def main(root,dpi):
    v=(root/'SKAB_V2_C2').resolve();base=v/'12_resultados_consolidados';assert base.is_dir(),'V2 output directory missing'
    checks=[];inputs={}
    def check(ok,msg):
        checks.append(dict(verificacao=msg,resultado='OK' if ok else 'FALHA'))
        if not ok:raise ValueError(msg)
        print('OK',msg,flush=True)
    def pin(p,h):
        p=p.resolve();check(p.is_relative_to(v) and p.is_file(),'Source exists: '+p.name);check(sha(p)==h,'SHA-256: '+p.name);inputs[p]=h;return p
    zips={}
    for tag,(n,h) in SOURCES.items():
        matches=[p for p in v.rglob(n) if sha(p)==h];check(len(matches)==1,'Unique source '+tag);zips[tag]=pin(matches[0],h)
        with zipfile.ZipFile(zips[tag]) as z:
            check(z.testzip() is None,'ZIP CRC '+tag)
            inv=pd.read_csv(z.open('inventario_2_'+('14' if tag=='14' else '19_A')+'.csv'))
            check(inv.arquivo.is_unique and all(hashlib.sha256(z.read(r.arquivo)).hexdigest()==r.sha256 and len(z.read(r.arquivo))==r.bytes for r in inv.itertuples()),'Internal hashes '+tag)
            st=json.loads(z.read('status_2_'+('14' if tag=='14' else '19_A')+'.json'));check(st['verificacoes_falha']==0 and st['status']==('AVALIACAO_TESTE_OK' if tag=='14' else 'EDA_CLUSTERING_OK'),'Approved source '+tag)
    with zipfile.ZipFile(zips['14']) as z:
        policy=json.loads(z.read('politica_2_14.json'))['protocolo'];group=pd.read_csv(z.open('previsoes_teste_2_14.csv'));official=pd.read_csv(z.open('metricas_teste_2_14.csv'))
    with zipfile.ZipFile(zips['19A']) as z:
        eda=pd.read_csv(z.open('exploratory_assignments_2_19_A.csv'),usecols=KEY+['partition','anomaly'])
    frames=[]
    for split,(rel,h) in RAW.items():
        a=pd.read_csv(pin(v/rel,h));check(set(a.split)=={split},'Original split '+split);frames.append(a)
    d=pd.concat(frames,ignore_index=True).sort_values(KEY).reset_index(drop=True);d.datetime=pd.to_datetime(d.datetime,errors='raise')
    check(len(d)==37401 and d.experiment.nunique()==34 and not d.duplicated(KEY).any() and np.isfinite(d[SENSORS].to_numpy()).all(),'Complete raw observations')
    check(d.anomaly.isin([0,1]).all() and d.anomaly.eq(0).sum()==24334,'Original labels')
    check(d.groupby('experiment').split.nunique().eq(1).all() and d[d.split=='test'].experiment.nunique()==7,'Group split independent by experiment')
    e=d[KEY+['anomaly','split']].merge(eda,on=KEY,suffixes=('_raw','_eda'),validate='one_to_one');check(len(e)==len(d) and e.anomaly_raw.eq(e.anomaly_eda).all() and e['partition'].eq(e['split'].replace({'train':'development'})).all(),'EDA identities reproduced')
    for ex,g in d.groupby('experiment'):
        check(g.datetime.is_monotonic_increasing and g.datetime.is_unique and np.array_equal(g.datetime.diff().dt.total_seconds().gt(2).cumsum(),g.segmento),'Temporal segmentation '+ex)
    check(len(group)==39675 and not group.duplicated(['modelo']+KEY).any(),'Frozen group predictions')
    for m in MODELS:
        a=group[group.modelo==m];b=d[d.split=='test'][KEY+['anomaly']].merge(a,on=KEY,validate='one_to_one');check(len(b)==7935 and b.anomaly.eq(b.y_true).all(),'Group identity '+m)
        r=metrics(a.y_true,a.y_pred,a.y_score);old=official[(official.modelo==m)&(official.politica=='P95')].iloc[0];check(all(np.isclose(r[k],old[k],equal_nan=True) for k in ['AP','AUC_PR_trapezoidal','FPR','recall','F1','TN','FP','FN','TP']),'Frozen group metrics '+m)
    # One random, stratified endpoint split. No retuning on these test labels.
    tr,te=train_test_split(np.arange(len(d)),test_size=7935,random_state=SEED,stratify=d.anomaly)
    tm=np.zeros(len(d),bool);vm=tm.copy();tm[tr]=True;vm[te]=True
    check(not (tm&vm).any() and (tm|vm).all() and tm.sum()==29466 and vm.sum()==7935,'Random endpoint split coverage')
    shared=set(d.loc[tm,'experiment'])&set(d.loc[vm,'experiment']);check(len(shared)==34,'Deliberate experimental overlap')
    normal=tm&d.anomaly.eq(0).to_numpy();sc=StandardScaler().fit(d.loc[normal,SENSORS].to_numpy(float));x=sc.transform(d[SENSORS].to_numpy(float))
    ti,vi,ends=temporal_indices(d,tm,vm)
    check(len(ti)>0 and len(vi)==7935 and np.array_equal(ends,np.flatnonzero(vm)),'Causal test coverage')
    check(tm[ti[:,-1]].all() and vm[vi[:,-1]].all() and d.anomaly.to_numpy()[ti].sum()==0,'Normal train windows and disjoint endpoint roles')
    ex=d.experiment.to_numpy();seg=d.segmento.to_numpy()
    for ii in [ti,vi]:check((ex[ii]==ex[ii[:,-1]][:,None]).all() and (seg[ii]==seg[ii[:,-1]][:,None]).all() and (np.diff(ii,axis=1)>=0).all(),'Windows do not cross experiments or gaps')
    train_used=np.zeros(len(d),bool);train_used[ti.ravel()]=True
    overlap=dict(shared_experiments=len(shared),random_train_experiments=d.loc[tm,'experiment'].nunique(),random_test_experiments=d.loc[vm,'experiment'].nunique(),train_normal_rows=int(normal.sum()),train_windows=len(ti),test_windows=len(vi),train_windows_with_test_rows=int(vm[ti].any(1).sum()),unique_test_readings_in_train_windows=int((train_used&vm).sum()),test_windows_with_train_window_rows=int(train_used[vi].any(1).sum()),test_endpoints_in_train_windows=int(train_used[ends].sum()),matched_test_rows=int((vm&d.split.eq('test').to_numpy()).sum()))
    overlap={k:int(a) for k,a in overlap.items()};check(overlap['train_windows_with_test_rows']>0 and overlap['matched_test_rows']>0,'Overlap measured explicitly')
    print('Random overlap:',json.dumps(overlap),flush=True)
    X=x[ti].astype(np.float32);V=x[vi].astype(np.float32);f0=features(X);fsc=StandardScaler().fit(f0);f=fsc.transform(f0);fv=fsc.transform(features(V))
    check(np.isfinite(f).all() and np.isfinite(fv).all(),'Finite temporal features')
    env=dict(sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,joblib=joblib.__version__);check(env==policy['ambiente_classicos'],'Original classical package versions')
    import tensorflow as tf
    tf.config.set_visible_devices([],'GPU');tf.config.experimental.enable_op_determinism();tf.keras.utils.set_random_seed(SEED)
    envtf=dict(tf=tf.__version__,keras=str(tf.keras.__version__),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,device='CPU',gpu_names=[],determinismo=True)
    check(envtf==policy['ambiente_lstm'],'Original TensorFlow package versions')
    out=base/('2_19_B_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'));out.mkdir();mod=out/'auxiliary_random_models';mod.mkdir();joblib.dump(sc,mod/'scaler.joblib');joblib.dump(fsc,mod/'window_feature_scaler.joblib')
    predictions=[];thresholds=[];times=[];history=None
    meta=d.loc[ends,KEY+['datetime','family','segmento','anomaly','changepoint','split']].rename(columns={'anomaly':'y_true','split':'original_group_split'}).reset_index(drop=True)
    meta['historico_completo_60']=np.diff(vi,axis=1).astype(bool).all(1)
    for m in MODELS:
        start=time.monotonic();cfg=policy['detectores'][m];p=cfg['parametros'];print('Auxiliary fit:',m,flush=True)
        if m=='LSTM':
            k=tf.keras;tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(SEED)
            model=k.Sequential([k.layers.Input((60,8)),k.layers.LSTM(p['units'],return_sequences=True),k.layers.LSTM(p['latent']),k.layers.RepeatVector(60),k.layers.LSTM(p['latent'],return_sequences=True),k.layers.LSTM(p['units'],return_sequences=True),k.layers.TimeDistributed(k.layers.Dense(8))]);model.compile(optimizer=k.optimizers.Adam(learning_rate=p['learning_rate']),loss='mse')
            check(model.count_params()==17032,'LSTM architecture preserved');h=model.fit(X,X,epochs=p['epochs'],batch_size=p['batch_size'],shuffle=True,verbose=2,callbacks=[k.callbacks.TerminateOnNaN()]);history=pd.DataFrame({'epoch':np.arange(1,len(h.history['loss'])+1),'loss':h.history['loss']});check(len(history)==p['epochs'] and np.isfinite(history.loss).all(),'Auxiliary LSTM training complete')
            def mse(a):return ((a.astype(np.float64)-model.predict(a,batch_size=128,verbose=0).astype(np.float64))**2).mean((1,2))
            train_score=mse(X);s=mse(V);model.save(mod/'LSTM.keras')
        else:
            if m=='IF':model=IsolationForest(**p,contamination='auto',bootstrap=False,random_state=SEED,n_jobs=2).fit(x[normal])
            elif m in ('T2','SPE'):model=PCA(n_components=p['k'],svd_solver='full',whiten=False).fit(x[normal])
            else:model=OneClassSVM(**p,kernel='rbf',cache_size=256).fit(f)
            train_score=score(m,model,f if m=='OCSVM' else x[normal]);s=score(m,model,fv if m=='OCSVM' else x[ends]);joblib.dump(model,mod/f'{m}.joblib')
        check(len(s)==7935 and len(train_score)==(len(ti) if m in ['OCSVM','LSTM'] else normal.sum()) and np.isfinite(s).all() and np.isfinite(train_score).all(),'Finite scores '+m)
        q=cfg['quantil_complementar'];l,lc=np.quantile(train_score,[.95,q],method='linear');a=meta.copy();a['modelo']=m;a['config']=cfg['config'];a['y_score']=s;a['limiar_P95']=l;a['limiar_complementar']=lc;a['y_pred']=(s>l).astype(int);a['y_pred_complementar']=(s>lc).astype(int);predictions.append(a)
        thresholds.append(dict(modelo=m,n_calibration=len(train_score),quantile_primary=.95,quantile_complementary=q,random_threshold_P95=l,random_threshold_complementary=lc,official_threshold_P95=cfg['limiar_referencia'],official_threshold_complementary=cfg['limiar_complementar']))
        times.append(dict(modelo=m,seconds=time.monotonic()-start));pd.DataFrame({'y_score':train_score}).to_csv(out/f'auxiliary_train_scores_{m}.csv',index=False)
    pred=pd.concat(predictions,ignore_index=True);check(len(pred)==39675 and not pred.duplicated(['modelo']+KEY).any(),'Random prediction coverage')
    res,delta,curves,matched=comparisons(group,pred);check(len(res)==40 and len(delta)==20 and len(matched)==5*overlap['matched_test_rows'],'Full and matched comparisons complete')
    check(res[(res.scope=='matched')].groupby(['modelo','policy']).n.nunique().eq(1).all(),'Identical matched cohort sizes')
    manifest=d[KEY+['datetime','family','segmento','anomaly','split']].rename(columns={'split':'original_group_split'}).copy();manifest['random_split']=np.where(tm,'train','test');manifest['point_fit']=normal;manifest['in_random_train_window']=train_used
    windows=d.loc[ti[:,-1],KEY+['segmento']].reset_index(drop=True);windows['start_row_id']=d.row_id.to_numpy()[ti[:,0]];windows['random_test_rows_in_window']=vm[ti].sum(1)
    for name,tab in [('random_split_manifest',manifest),('random_train_windows',windows),('random_predictions',pred),('comparison_metrics',res),('comparison_deltas',delta),('precision_recall_curves',curves),('matched_predictions',matched),('auxiliary_thresholds',pd.DataFrame(thresholds)),('auxiliary_fit_times',pd.DataFrame(times)),('auxiliary_lstm_history',history),('overlap',pd.DataFrame([overlap]))]:tab.to_csv(out/f'{name}_2_19_B.csv',index=False)
    figures(out,dpi,res,curves,overlap,history);check(len(list((out/'en/graficos_png').glob('*.png')))==5 and len(list((out/'en/graficos_pdf').glob('*.pdf')))==5,'Five figures per format')
    for p,h in inputs.items():check(sha(p)==h,'Source preserved: '+p.name)
    pd.DataFrame(checks).to_csv(out/'auditoria_2_19_B.csv',index=False);pd.DataFrame([dict(arquivo=str(p.relative_to(v)),sha256=h) for p,h in inputs.items()]).to_csv(out/'fontes_2_19_B.csv',index=False)
    dump(out/'politica_2_19_B.json',dict(primary='Frozen V2 experiment split, unchanged',diagnostic='Random stratified endpoint split across all experiments, intentionally non-independent; no hyperparameter selection',seed=SEED,test_size=7935,fit='Random normal training endpoints only for point models/scaler; complete normal windows with stride 10 and random training endpoints for temporal models; contextual test rows may enter training windows (quantified)',evaluation='Causal windows with left padding, same experiment/segment; random test endpoints only',thresholds='Separate auxiliary in-sample normal train score quantiles, same frozen quantile levels; official thresholds unchanged',matched='Intersection of official group-test and random-test keys; same labels; random fit includes other rows from official test experiments; not an independent test',limitations=['Different cohorts for full comparison; matched comparison controls cohort but not training sample composition or deliberate dependence','Random endpoint evaluation cannot support event detection delay or daily alarm episodes; not computed','One random seed; no universal or causal estimate of inflation','V1 chronological split is not this random split; not reproduced here'],environment=env,environment_tf=envtf,official_models_modified=False))
    dump(out/'status_2_19_B.json',dict(status='COMPARACAO_PROTOCOLOS_OK',verificacoes_ok=len(checks),verificacoes_falha=0,random_auxiliary_models=5,official_models_modified=False,official_thresholds_changed=False,random_predictions=len(pred),matched_rows=overlap['matched_test_rows'],figures=5,dpi_png=dpi,language='en',overlap=overlap))
    files=[p for p in sorted(out.rglob('*')) if p.is_file()];pd.DataFrame([dict(arquivo=str(p.relative_to(out)),sha256=sha(p),bytes=p.stat().st_size) for p in files]).to_csv(out/'inventario_2_19_B.csv',index=False)
    with zipfile.ZipFile(out/ZIP,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p.name!=ZIP:z.write(p,str(p.relative_to(out)))
    print('PASTA:',out);print('RESULTADO: COMPARACAO_PROTOCOLOS_OK')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--dpi',type=int,default=600);args=ap.parse_args();main(args.root,args.dpi)

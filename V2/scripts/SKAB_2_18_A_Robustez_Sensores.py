#!/usr/bin/env python3
"""SKAB V2 C2: single-sensor failure stress test, frozen models and thresholds."""
import argparse, datetime, hashlib, json, os, zipfile
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import numpy as np
import pandas as pd
import joblib, sklearn
from sklearn.metrics import average_precision_score, precision_recall_curve, auc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
MODELS=('IF','T2','SPE','OCSVM','LSTM')
KEY=['experiment','row_id']
OUT='Resultados_SKAB_2_18_A_Robustez_Sensores.zip'
SOURCES={13:('07_calibracao_limiares','Resultados_SKAB_2_13_Calibracao_Congelamento.zip','38edd603c3903eacd53fec78bd01f830be2f44fb177e916193f24de2b34d1e30'),14:('08_avaliacao_teste','Resultados_SKAB_2_14_Avaliacao_Final_Teste.zip','b3260336174d1041b821e9cb280c006381e7f81115cf057e4f82cd0529aed5da'),16:('08_avaliacao_teste','Resultados_SKAB_2_16_Sensibilidade_Limiares.zip','814ad6091520312b3ca4ec7ec61edad050196d246425bd41d3e5e89b150a4ca1'),17:('09_interpretabilidade_XAI','Resultados_SKAB_2_17_Interpretabilidade_XAI.zip','81da25d2de9f06a216e125486fc63ec6eb1d71e68f376cbcb0c6229e8f50affa')}
TEST='02_preparacao_temporal/2_03_20261210T024827_046418Z/dados_preparados/dados_temporais_test_2_03.csv'
TESTHASH='14afb6d4918a6fc983ae04dddc9846b1c82aa6a5aca4a2aff7602df995f30529'
SHORT=['Accel. 1','Accel. 2','Current','Pressure','Temperature','Thermocouple','Voltage','Flow rate']
COLORS=['#35618D','#238C83','#8A65A8','#D28A2F','#B95263']
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def features(X):
    X=np.asarray(X,dtype=np.float64)
    return np.stack([X.mean(1),np.median(X,axis=1),X.std(1),X[:,-1,:],X[:,-1,:]-X[:,0,:],np.abs(np.diff(X,axis=1)).mean(1)],axis=2).reshape(len(X),48)
def score(name,m,x):
    if name in ('IF','OCSVM'):return -m.score_samples(x)
    t=m.transform(x)
    if name=='T2':return np.sum(t*t/m.explained_variance_,axis=1)
    return np.sum((x-m.inverse_transform(t))**2,axis=1)
def window_indices(d):
    inds=[]
    for _,g in d.groupby(['experiment','segmento'],sort=False):
        pos=g.index.to_numpy(); ix=np.maximum(np.arange(len(pos))[:,None]+np.arange(-59,1)[None,:],0)
        inds.append(pos[ix])
    return np.concatenate(inds)
def perturb(x,d,j,mode):
    a=x.copy()
    if mode=='missing_mean': a[:,j]=0.0
    elif mode=='frozen_first':
        for _,g in d.groupby('experiment',sort=False): a[g.index,j]=x[g.index[0],j]
    else: raise ValueError(mode)
    return a

def point_metrics(y,p,s):
    y=np.asarray(y); p=np.asarray(p); s=np.asarray(s)
    tn=int(((y==0)&(p==0)).sum()); fp=int(((y==0)&(p==1)).sum()); fn=int(((y==1)&(p==0)).sum()); tp=int(((y==1)&(p==1)).sum())
    div=lambda a,b:a/b if b else np.nan
    ap=pr=np.nan
    if len(np.unique(y))==2:
        ap=average_precision_score(y,s); pp,rr,_=precision_recall_curve(y,s); pr=auc(rr,pp)
    return dict(n=len(y),TN=tn,FP=fp,FN=fn,TP=tp,FPR=div(fp,tn+fp),recall=div(tp,tp+fn),precision=div(tp,tp+fp),F1=div(2*tp,2*tp+fp+fn),AP=ap,AUC_PR_trapezoidal=pr)
def temporal(g,p):
    y=g.y_true.to_numpy(); p=np.asarray(p,dtype=bool); seg=g.segmento.to_numpy(); t=g.datetime.to_numpy(dtype='datetime64[ns]'); sec=(t-t[0])/np.timedelta64(1,'s')
    dt=np.r_[0,np.diff(sec)]; same=np.r_[False,seg[1:]==seg[:-1]]; normal=y==0; prev_y=np.r_[-1,y[:-1]]; prev_p=np.r_[False,p[:-1]]
    exposure=float(dt[same&normal&(prev_y==0)].sum()); f=normal&p; starts=np.flatnonzero(f&(~np.r_[False,f[:-1]]|~same))
    onset=int((same[starts]&~prev_p[starts]).sum()); carry=int((same[starts]&(prev_y[starts]==1)&prev_p[starts]).sum())
    a=np.flatnonzero((y==1)&(prev_y!=1)); b=np.flatnonzero((y==1)&(np.r_[y[1:],-1]!=1)); assert len(a)==len(b)==1 and g.changepoint.iloc[a[0]]==1
    a,b=int(a[0]),int(b[0]); hit=np.flatnonzero(p[a:b+1]); h=a+int(hit[0]) if len(hit) else None
    pre=np.flatnonzero((np.arange(len(y))<a)&normal&p&(seg==seg[a])&(sec[a]-sec<=60))
    return dict(detectado=int(h is not None),atraso_s=float(sec[h]-sec[a]) if h is not None else np.nan,detecao_apos_lacuna=int(h is not None and seg[h]!=seg[a]),n_pre_alertas=len(pre),antecedencia_s=float(sec[a]-sec[pre[0]]) if len(pre) else np.nan,exposicao_normal_s=exposure,episodios_FP=len(starts),inicios_observados=onset,persistentes_apos_anomalia=carry,inicios_segmento_indeterminados=len(starts)-onset-carry)
def evaluate(meta,s,threshold,info):
    p=s>threshold; rows=[]
    for e,g in meta.groupby('experiment',sort=False):
        i=g.index.to_numpy(); rows.append(dict(**info,experiment=e,family=g.family.iloc[0],**point_metrics(g.y_true,p[i],s[i]),**temporal(g,p[i])))
    df=pd.DataFrame(rows); exp=df.exposicao_normal_s.sum(); delays=df.atraso_s.dropna()
    totals=dict(**info,limiar=threshold,**point_metrics(meta.y_true,p,s),eventos=len(df),detectados=int(df.detectado.sum()),recall_eventos=df.detectado.mean(),atraso_mediano_s=delays.median(),atraso_medio_s=delays.mean(),exposicao_normal_s=exp,episodios_FP=int(df.episodios_FP.sum()),inicios_observados=int(df.inicios_observados.sum()),episodios_FP_por_dia=df.episodios_FP.sum()*86400/exp,inicios_observados_por_dia=df.inicios_observados.sum()*86400/exp,eventos_com_pre_alerta=int(df.n_pre_alertas.gt(0).sum()))
    return totals,df

def figures(df,sensors,out,dpi):
    png=out/'en/graficos_png'; pdf=out/'en/graficos_pdf'; png.mkdir(parents=True); pdf.mkdir(parents=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'figure.facecolor':'white','axes.facecolor':'white','pdf.fonttype':42,'savefig.facecolor':'white'})
    def save(fig,name):
        fig.savefig(png/(name+'.png'),dpi=dpi,bbox_inches='tight'); fig.savefig(pdf/(name+'.pdf'),bbox_inches='tight'); plt.close(fig)
    specs=[('delta_recall','Change in pointwise recall (percentage points)',100),('delta_FPR','Change in false positive rate (percentage points)',100),('delta_AP','Change in average precision',1),('delta_detectados','Change in detected events',1),('delta_episodios_FP_por_dia','Change in false alarm episodes per day',1),('paired_delay_median_s','Median paired detection-delay change (s)',1)]
    for k,(col,title,scale) in enumerate(specs,1):
        for policy in ['P95','complementar']:
            q=df[(df.politica==policy)&(df.modo!='baseline')]; mats=[]
            for mode in ['missing_mean','frozen_first']:
                mats.append(q[q.modo==mode].pivot(index='modelo',columns='sensor',values=col).reindex(index=MODELS,columns=sensors).to_numpy()*scale)
            values=np.concatenate([a.ravel() for a in mats]); finite=values[np.isfinite(values)]; vmax=max(np.abs(finite).max() if len(finite) else 0,1e-6)
            fig,ax=plt.subplots(2,1,figsize=(10.5,6.6),layout='constrained')
            cmap=plt.get_cmap('RdBu_r').copy(); cmap.set_bad('#eeeeee')
            for a,mat,label in zip(ax,mats,['Missing sensor (training-mean imputation)','Frozen sensor (first reading)']):
                im=a.imshow(mat,cmap=cmap,vmin=-vmax,vmax=vmax,aspect='auto'); a.set_title(label);a.set_xticks(range(8),SHORT,rotation=22,ha='right');a.set_yticks(range(5),MODELS)
                for i in range(5):
                    for j in range(8):
                        val=mat[i,j]; txt=f'{val:+.0f}' if col=='delta_detectados' or col=='delta_episodios_FP_por_dia' else f'{val:+.2f}';a.text(j,i,txt if np.isfinite(val) else 'N/A',ha='center',va='center',fontsize=8,color='white' if np.isfinite(val) and abs(val)>.6*vmax else '#222222')
            fig.colorbar(im,ax=ax,shrink=.8,label='Difference from intact baseline');fig.suptitle(title+' — '+('P95' if policy=='P95' else 'Frozen complementary policy'))
            save(fig,f'{k:02d}_{col}_{policy}')

def main(root,dpi):
    v=(root/'SKAB_V2_C2').resolve(); assert v.is_dir(),'Mount Drive and verify root'; checks=[]; inputs={}
    def ck(ok,msg):
        checks.append(dict(verificacao=msg,resultado='OK' if bool(ok) else 'FALHA'))
        if not ok:raise RuntimeError(msg)
    def pin(rel,h):
        p=(v/rel).resolve();ck(p.is_relative_to(v) and p.is_file(),'File: '+str(rel));ck(sha(p)==h,'SHA256: '+str(rel));inputs[p]=h;return p
    zs={}
    for st,(folder,name,h) in SOURCES.items():
        matches=[p for p in (v/folder).rglob(name) if sha(p)==h];ck(bool(matches),f'Approved ZIP {st} found');p=pin(matches[0].relative_to(v),h);z=zipfile.ZipFile(p);zs[st]=z;ck(z.testzip() is None,f'CRC {st}');inv=pd.read_csv(z.open(f'inventario_2_{st}.csv'));ck(set(inv.arquivo)==set(z.namelist())-{f'inventario_2_{st}.csv'},f'Inventory {st}')
        for r in inv.itertuples():
            b=z.read(r.arquivo);ck(hashlib.sha256(b).hexdigest()==r.sha256 and len(b)==r.bytes,f'Internal hash {st}: {r.arquivo}')
        ck(json.loads(z.read(f'status_2_{st}.json'))['verificacoes_falha']==0,f'Audit {st}')
    pol=json.loads(zs[13].read('protocolo_congelado_2_13.json')); sensors=pol['sensores']; old=pd.read_csv(zs[14].open('previsoes_teste_2_14.csv'),float_precision='round_trip'); old.datetime=pd.to_datetime(old.datetime); prev=pd.read_csv(zs[16].open('sensibilidade_integral_2_16.csv'));ck(len(old)==39675 and not old.duplicated(['modelo']+KEY).any(),'Original prediction coverage')
    for z in zs.values():z.close()
    env=dict(sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,joblib=joblib.__version__);ck(env==pol['ambiente_classicos'],'Classical environment differs: preserve original versions: '+str(pol['ambiente_classicos']))
    import tensorflow as tf
    tf.config.set_visible_devices([],'GPU');tf.config.experimental.enable_op_determinism();tf.keras.utils.set_random_seed(pol['seed'])
    envtf=dict(tf=tf.__version__,keras=str(tf.keras.__version__),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,device='CPU',gpu_names=[],determinismo=True);ck(envtf==pol['ambiente_lstm'],'LSTM environment differs: '+str(pol['ambiente_lstm']))
    scalers={n:joblib.load(pin(c['arquivo'],c['sha256'])) for n,c in pol['normalizadores'].items()};models={}
    for m,c in pol['detectores'].items():
        p=pin(c['modelo'],c['modelo_sha256']);models[m]=tf.keras.models.load_model(p,compile=False) if m=='LSTM' else joblib.load(p)
    d=pd.read_csv(pin(TEST,TESTHASH)).sort_values(KEY).reset_index(drop=True);d.datetime=pd.to_datetime(d.datetime);meta=d[KEY+['datetime','family','segmento','anomaly','changepoint']].rename(columns={'anomaly':'y_true'});ck(len(meta)==7935 and meta.y_true.sum()==2764 and meta.experiment.nunique()==7 and not meta.duplicated(KEY).any(),'Test identity');ck(meta.groupby(['experiment','segmento']).ngroups==43,'43 temporal segments')
    orig={m:old[old.modelo==m].sort_values(KEY).reset_index(drop=True) for m in MODELS}
    for m,g in orig.items():ck(meta.equals(g[meta.columns].astype(meta.dtypes.to_dict())),f'Original labels and keys: {m}')
    x=scalers['standard_scaler_final'].transform(d[sensors].to_numpy(float));idx=window_indices(d);ck(idx.shape==(7935,60) and np.array_equal(idx[:,-1],np.arange(len(d))),'Causal window endpoints');ck(np.all(d.segmento.to_numpy()[idx]==d.segmento.to_numpy()[:,None]) and np.all(d.experiment.to_numpy()[idx]==d.experiment.to_numpy()[:,None]),'No window crosses a gap or experiment');ck(np.isfinite(x).all(),'Finite normalized inputs')
    out=v/'10_robustez_e_incerteza'/datetime.datetime.now(datetime.timezone.utc).strftime('2_18_A_%Y%m%dT%H%M%S_%fZ');out.mkdir(parents=True)
    summaries=[]; details=[]; predictions=[]
    scenarios=[('baseline','none',None)]+[(mode,s,j) for mode in ('missing_mean','frozen_first') for j,s in enumerate(sensors)]
    for k,(mode,sensor,j) in enumerate(scenarios,1):
        print(f'Scenario {k}/17: {mode} — {sensor}',flush=True);a=x if j is None else perturb(x,d,j,mode)
        if j is not None:
            ck(np.array_equal(np.delete(a,j,axis=1),np.delete(x,j,axis=1)),f'Only selected sensor modified: {mode} {sensor}')
            ck(np.all(a[:,j]==0) if mode=='missing_mean' else all(np.all(a[g.index,j]==x[g.index[0],j]) for _,g in d.groupby('experiment')),f'Failure rule: {mode} {sensor}')
        X=a[idx].astype(np.float32);f=scalers['scaler_atributos_OCSVM'].transform(features(X));ck(np.isfinite(X).all() and np.isfinite(f).all(),f'Finite scenario: {mode} {sensor}')
        for m in MODELS:
            c=pol['detectores'][m]
            if m=='LSTM':
                rec=models[m].predict(X,batch_size=128,verbose=0);s=((X.astype(np.float64)-rec.astype(np.float64))**2).mean((1,2))
            else:s=score(m,models[m],f if m=='OCSVM' else a)
            ck(s.shape==(7935,) and np.isfinite(s).all(),f'Scores: {mode} {sensor} {m}')
            if mode=='baseline':
                ck(np.allclose(s,orig[m].y_score,rtol=1e-5,atol=1e-7),f'Baseline score reproduction {m}; max error {np.max(np.abs(s-orig[m].y_score))}')
            pred=meta[KEY].copy();pred['modo']=mode;pred['sensor']=sensor;pred['modelo']=m;pred['y_score']=s
            for policy,q in [('P95',.95),('complementar',c['quantil_complementar'])]:
                threshold=c['limiares'][str(q)];pred['y_pred_'+policy]=(s>threshold).astype(np.int8)
                if mode=='baseline':ck(np.array_equal(pred['y_pred_'+policy],orig[m]['y_pred_'+policy]),f'Baseline decisions {m} {policy}')
                info=dict(modo=mode,sensor=sensor,modelo=m,politica=policy,quantil=q);r,det=evaluate(meta,s,threshold,info)
                ck(r['exposicao_normal_s']==5436 and r['eventos']==7 and r['TN']+r['FP']==5171 and r['TP']+r['FN']==2764,f'Coverage {mode} {sensor} {m} {policy}')
                if mode=='baseline':
                    ref=prev[(prev.modelo==m)&np.isclose(prev.quantil,q)].iloc[0]
                    for col in ['FP','TP','FPR','recall','AP','AUC_PR_trapezoidal','detectados','atraso_mediano_s','episodios_FP','episodios_FP_por_dia','inicios_observados']:
                        ck(np.isclose(r[col],ref[col],rtol=1e-6,atol=1e-8,equal_nan=True),f'Baseline metric {m} {policy} {col}')
                summaries.append(r);details.append(det)
            predictions.append(pred);print('  '+m+' OK',flush=True)
    sm=pd.DataFrame(summaries);de=pd.concat(details,ignore_index=True);pr=pd.concat(predictions,ignore_index=True)
    ck(len(sm)==170 and len(de)==1190 and len(pr)==674475,'All 85 model-scenarios and both policies');ck(not pr.duplicated(['modo','sensor','modelo']+KEY).any(),'Unique predictions')
    base=sm[sm.modo=='baseline'].set_index(['modelo','politica']);base_ev=de[de.modo=='baseline'][['modelo','politica','experiment','detectado','atraso_s']].rename(columns={'detectado':'baseline_detectado','atraso_s':'baseline_atraso_s'});de=de.merge(base_ev,on=['modelo','politica','experiment'],validate='many_to_one');de['paired_delay_change_s']=np.where((de.detectado==1)&(de.baseline_detectado==1),de.atraso_s-de.baseline_atraso_s,np.nan);de['event_lost']=(de.baseline_detectado==1)&(de.detectado==0);de['event_gained']=(de.baseline_detectado==0)&(de.detectado==1)
    for col in ['recall','FPR','precision','F1','AP','AUC_PR_trapezoidal','detectados','episodios_FP_por_dia','inicios_observados_por_dia','atraso_mediano_s']:
        sm['delta_'+col]=[r[col]-base.loc[(r.modelo,r.politica),col] for _,r in sm.iterrows()]
    pairs=de.groupby(['modo','sensor','modelo','politica'],as_index=False).agg(paired_events=('paired_delay_change_s','count'),paired_delay_median_s=('paired_delay_change_s','median'),events_lost=('event_lost','sum'),events_gained=('event_gained','sum'));sm=sm.merge(pairs,on=['modo','sensor','modelo','politica'],validate='one_to_one')
    for p,h in inputs.items():ck(sha(p)==h,'Source unchanged: '+str(p.relative_to(v)))
    figures(sm,sensors,out,dpi)
    for name,frame in [('resumo_robustez',sm),('robustez_experimentos',de),('previsoes_robustez',pr),('auditoria',pd.DataFrame(checks)),('fontes',pd.DataFrame([dict(arquivo=str(p.relative_to(v)),sha256=h) for p,h in inputs.items()]))]:frame.to_csv(out/f'{name}_2_18_A.csv',index=False)
    policy=dict(failure_modes={'missing_mean':'Unavailable sensor replaced with zero in training-standardized units (training mean); no dimensions removed','frozen_first':'First observed value held for entire experiment, including across gaps; no future or label information'},scope='Single sensor failure for entire experiment; synthetic stress test, not actual measured sensor failure',training=False,threshold_changes=False,thresholds='Frozen P95 and complementary policies',window='60 observations; causal first-row padding; no crossing gaps',delay='Detected events only; paired delay compares events detected in both runs',false_alarms='Episodes separated by gaps or non-FP rows; daily rate extrapolated from 5436 seconds of normal exposure',environment=env,environment_lstm=envtf)
    (out/'politica_2_18_A.json').write_text(json.dumps(policy,indent=2));status=dict(status='ROBUSTEZ_OK',verificacoes_ok=len(checks),verificacoes_falha=0,cenarios_falha=16,modelos=5,combinacoes_falha_modelo=80,previsoes=len(pr),figuras=12,dpi_png=dpi,idioma='en',treinamento_realizado=False,limiares_alterados=False)
    (out/'status_2_18_A.json').write_text(json.dumps(status,indent=2));files=sorted(p for p in out.rglob('*') if p.is_file());pd.DataFrame([dict(arquivo=str(p.relative_to(out)),sha256=sha(p),bytes=p.stat().st_size) for p in files]).to_csv(out/'inventario_2_18_A.csv',index=False)
    with zipfile.ZipFile(out/OUT,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p.name!=OUT:z.write(p,p.relative_to(out))
    print(json.dumps(status,indent=2));print('PASTA:',out);print('RESULTADO: ROBUSTEZ_OK')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--dpi',type=int,default=600);a=p.parse_args();main(a.root,a.dpi)

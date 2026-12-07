"""Cenario A: LSTM treinada do zero e avaliacao de 5 detectores no sufixo oficial.
Sem selecao por rotulos, sem ajuste pelo teste, sem reutilizar pesos/limiares de B.
"""
from pathlib import Path
import os, hashlib, json, zipfile, importlib.util, gc
os.environ.setdefault('TF_DETERMINISTIC_OPS','1')
import numpy as np
import pandas as pd
import sklearn, joblib
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import precision_recall_curve, auc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/content/drive/MyDrive/Processamento_IA_Trabalho_C2/SKAB_V1_C2')
ID=['experiment','row_id']
MODELS=['Isolation_Forest','PCA_T2','PCA_SPE','One_Class_SVM','LSTM_Autoencoder']
S=['Accelerometer1RMS','Accelerometer2RMS','Current','Pressure','Temperature','Thermocouple','Voltage','Volume Flow RateRMS']
SEED=42

def check(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def readj(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def writej(p,obj):
    p=Path(p); tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8');tmp.replace(p)
def loadz(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def attrs(w,order):
    w=np.asarray(w,dtype=np.float64)
    a=[w.mean(1),np.median(w,axis=1),w.std(1,ddof=0),w[:,-1,:],w[:,-1,:]-w[:,0,:],np.abs(np.diff(w,axis=1)).mean(1)]
    return np.concatenate(a,axis=1) if order=='estatistica' else np.stack(a,axis=2).reshape(len(w),48)
def windows(x,t):
    dt=np.diff(t)/np.timedelta64(1,'s');check(np.all(dt>0),'Timestamps nao crescentes')
    w=np.empty((len(x),60,8),np.float32);pads=np.empty(len(x),int);start=0
    for j in range(len(x)):
        if j and dt[j-1]>2:start=j
        lo=max(start,j-59);k=60-(j-lo+1);pads[j]=k;w[j,:k]=x[lo];w[j,k:]=x[lo:j+1]
    return w,pads

def classical(obj,x,w):
    xp=obj['scaler_pca'].transform(x);pc=obj['pca'].transform(xp)
    return {'PCA_T2':np.sum(pc**2/obj['pca'].explained_variance_,axis=1), 'PCA_SPE':np.sum((xp-obj['pca'].inverse_transform(pc))**2,axis=1), 'Isolation_Forest':-obj['isolation_forest'].score_samples(obj['scaler_if'].transform(attrs(w,'estatistica'))), 'One_Class_SVM':-obj['one_class_svm'].score_samples(obj['scaler_svm'].transform(attrs(w,'sensor')))}

def event(g,cp1row,cp1time):
    """CP1 original, nunca substituido por um CP posterior ao corte."""
    g=g.sort_values('row_id');y=g.y_true.to_numpy(int);pr=g.y_pred.to_numpy(int);r=g.row_id.to_numpy(int);t=pd.DatetimeIndex(g.datetime);dt=np.r_[np.inf,np.diff(t)/np.timedelta64(1,'s')]
    hit=np.flatnonzero((y==1)&(pr==1));false=(y==0)&(pr==1);prev=np.r_[False,false[:-1]]; eligible=bool(y.sum()>0); cp_inside=bool(cp1row is not None and cp1row in r and eligible and y[0]==0)
    lead=np.nan;delay=np.nan;active=False;left_alarm=False
    if cp_inside:
        i=int(np.flatnonzero(r==cp1row)[0]);h=hit[hit>=i]
        if len(h):delay=(t[h[0]]-t[i]).total_seconds()
        active=bool(i>0 and pr[i-1] and pr[i] and dt[i]<=2)
        if active:
            j=i
            while j>0 and pr[j-1] and dt[j]<=2:j-=1
            sec=(t[i]-t[j]).total_seconds();left_alarm=(j==0)
            if j>0 and 0<sec<=60 and y[j]==0:lead=sec
    n=int(false.sum());episodes=int((false&~prev).sum());strict=int((false&(~prev|(dt!=1))).sum());exposure=int((y==0).sum())
    return dict(CP1_original_row=cp1row,CP1_original=cp1time,CP1_observavel=cp_inside,Evento_em_teste=eligible,Evento_detectado=bool(len(hit)),TP_evento=len(hit),Atraso_s=delay,Alarme_ja_ativo_CP1=active,Alarme_censurado_esquerda=left_alarm,Antecedencia_candidata_s=lead,FP=n,Episodios_falsos=episodes,Episodios_falsos_estritos=strict,Exposicao_normal_s=exposure,FA_dia=86400*episodes/exposure if exposure else np.nan,FA_dia_estrito=86400*strict/exposure if exposure else np.nan,CP_reais=int(g.changepoint.sum()))

def main(root=ROOT,download=True):
    root=Path(root);R=root/'02_resultados_C2';P=root/'01_pacote_extraido/SKAB_V1_SHARED';rawdir=P/'01_Data/data';F=R/'07_avaliacao_validacao/congelamento_cenario_B_1_28';B=R/'09_teste_independente_B_1_29_B';base=R/'10_benchmark_A_1_30';A=base/'01_preparacao_classicos';out=base/'02_lstm_avaliacao';result=out/'resultados';out.mkdir(parents=True,exist_ok=True)
    check(not result.exists(),f'Resultados A ja existem: {result}; nao sobrescrever.')
    polpath=A/'politica_SKAB_1_30_A.json';pol=readj(polpath);fp=readj(F/'politica_congelamento_SKAB_1_28.json');bp=readj(B/'politica_teste_SKAB_1_29_B.json');inv=pd.read_csv(F/'inventario_hashes_SKAB_1_28.csv')
    check(pol['cenario']=='A' and not pol['teste_A_avaliado'] and not pol['rotulos_usados_no_ajuste'] and pol['n_treino']==13600 and pol['janelas']==1167 and pol['anomalias_treino']==296,'Politica A invalida')
    check(sha(B/'politica_teste_SKAB_1_29_B.json')==pol['sha256_politica_B'] and bp['sha256_congelamento']==sha(F/'politica_congelamento_SKAB_1_28.json') and bp['teste_utilizado'] and not bp['recalibracao'],'Politicas B divergentes')
    check(len(inv)==47 and dict(zip(inv.arquivo,inv.sha256))==fp['hashes'],'Inventario B invalido')
    for r in inv.itertuples():check(sha(root/r.arquivo)==r.sha256,f'Hash B divergente: {r.arquivo}')
    for n,h in pol['hashes_produtos'].items():check(sha(A/n)==h,f'Produto A divergente: {n}')
    check(pol['sha256_script']==sha(root/'scripts_C2/SKAB_1_30_A_Preparacao_Classicos_Cenario_A.py'),'Script A divergente')
    for n,h in pol['hashes_raw'].items():check(sha(rawdir/n)==h,f'Dado bruto divergente: {n}')
    check(sklearn.__version__==pol['versoes']['sklearn'],'Versao sklearn diferente do ajuste A')
    man=pd.read_csv(P/'02_Protocol/SKAB_V1_split_manifest.csv');tr=man[(man.scenario=='A')&(man.split=='train')];te=man[(man.scenario=='A')&(man.split=='test')].sort_values('experiment')
    check(len(tr)==len(te)==34 and tr.experiment.is_unique and te.experiment.is_unique and set(tr.experiment)==set(te.experiment)==set(pol['hashes_raw']) and tr.start_row.eq(0).all() and tr.end_row_exclusive.eq(400).all() and te.start_row.eq(400).all() and (te.end_row_exclusive-te.start_row).sum()==23801,'Manifesto A divergente')
    z=loadz(A/'dados_treino_SKAB_1_30_A.npz');X=z['X'];x=z['X_pontual'];groups=z['experimentos'];check(list(z['sensores'])==S and X.shape==(1167,60,8) and x.shape==(13600,8) and np.isfinite(X).all() and np.isfinite(x).all(),'Treino A invalido')
    check(len(set(groups))==34 and set(groups)==set(tr.experiment) and (z['fim']-z['inicio']==59).all() and (z['inicio']>=0).all() and (z['fim']<400).all(),'Janelas A invalidas')
    obj=joblib.load(A/'modelos_classicos_SKAB_1_30_A.joblib');check(list(obj['sensores'])==S,'Sensores modelo divergentes');st=loadz(A/'scores_treino_classicos_SKAB_1_30_A.npz');limits={k:float(v) for k,v in obj['limiares'].items()}
    for k,v in classical(obj,x,X).items():
        check(np.allclose(v,st[k],rtol=1e-8,atol=1e-8) and np.isclose(np.percentile(st[k],95),limits[k],rtol=1e-10,atol=1e-10) and np.array_equal(v>limits[k],st[k]>limits[k]),f'Referencia A divergente: {k}')
    print('Hashes conferidos; 4 detectores classicos reproduzidos no treino A.',flush=True)
    import tensorflow as tf
    keras=tf.keras;tf.config.experimental.enable_op_determinism()
    env=dict(sklearn=sklearn.__version__,tensorflow=tf.__version__,numpy=np.__version__,pandas=pd.__version__)
    def reset():keras.backend.clear_session();gc.collect();keras.utils.set_random_seed(SEED)
    def build():
        inp=keras.Input(shape=(60,8));h=keras.layers.LSTM(64,return_sequences=True)(inp);h=keras.layers.LSTM(32)(h);h=keras.layers.RepeatVector(60)(h);h=keras.layers.LSTM(32,return_sequences=True)(h);h=keras.layers.LSTM(64,return_sequences=True)(h);m=keras.Model(inp,keras.layers.TimeDistributed(keras.layers.Dense(8))(h));m.compile(optimizer=keras.optimizers.Adam(learning_rate=.001,clipnorm=1.),loss='mse');check(m.count_params()==64776,'Arquitetura divergente');return m
    def score(m,W):
        rec=m.predict(W,batch_size=32,verbose=0);check(rec.shape==W.shape,'Reconstrucao invalida');v=((W.astype(np.float64)-rec.astype(np.float64))**2).mean(axis=(1,2));check(np.isfinite(v).all(),'MSE invalido');return v
    i,j=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(X,groups=groups));check(not set(groups[i])&set(groups[j]),'Grupos internos sobrepostos')
    identity=dict(sha256_politica_A=sha(polpath),sha256_script=sha(Path(__file__)),versoes=env,ajuste=sorted(set(groups[i])),monitoramento=sorted(set(groups[j])),n_ajuste=len(i),n_monitoramento=len(j))
    ih=out/'historico_interno_SKAB_1_30_B.csv';fh=out/'historico_final_SKAB_1_30_B.csv';mp=out/'modelo_LSTM_SKAB_1_30_B.keras';sp=out/'scores_treino_LSTM_SKAB_1_30_B.npz';im=out/'interno_concluido.json';freeze=out/'politica_congelamento_A_SKAB_1_30_B.json'
    if im.exists():
        state=readj(im);check(state['identidade']==identity and state['sha256_historico']==sha(ih),'Monitoramento salvo divergente');h=pd.read_csv(ih);print('Monitoramento interno recuperado.',flush=True)
    else:
        reset();m=build();print('Ajuste interno:',len(i),'janelas; monitoramento:',len(j),'janelas',flush=True);h=pd.DataFrame(m.fit(X[i],X[i],validation_data=(X[j],X[j]),epochs=200,batch_size=32,shuffle=True,callbacks=[keras.callbacks.EarlyStopping(monitor='val_loss',patience=25,restore_best_weights=True,mode='min'),keras.callbacks.TerminateOnNaN()],verbose=2).history);h.insert(0,'epoca',np.arange(1,len(h)+1));check(len(h)>0 and np.isfinite(h[['loss','val_loss']]).all().all(),'Historico interno invalido');h.to_csv(ih,index=False);writej(im,dict(identidade=identity,sha256_historico=sha(ih)));del m;reset()
    best=int(h.loc[h.val_loss.idxmin(),'epoca']);check(1<=best<=200,'Melhor epoca invalida');print('Melhor epoca:',best,flush=True)
    if freeze.exists():
        fr=readj(freeze);check(fr['identidade']==identity and fr['melhor_epoca']==best,'Congelamento A divergente');check(all(sha(out/n)==v for n,v in fr['hashes'].items()),'Produto LSTM divergente');limits=fr['limiares'];m=keras.models.load_model(mp,compile=False);print('Modelo A congelado recuperado.',flush=True)
    else:
        reset();m=build();hf=pd.DataFrame(m.fit(X,X,epochs=best,batch_size=32,shuffle=True,callbacks=[keras.callbacks.TerminateOnNaN()],verbose=2).history);hf.insert(0,'epoca',np.arange(1,len(hf)+1));check(len(hf)==best and np.isfinite(hf.loss).all(),'Historico final invalido');hf.to_csv(fh,index=False);m.save(mp);del m;reset();m=keras.models.load_model(mp,compile=False);s=score(m,X);limits['LSTM_Autoencoder']=float(np.percentile(s,95));np.savez_compressed(sp,scores=s,limiar=limits['LSTM_Autoencoder'],experimentos=groups,inicio=z['inicio'],fim=z['fim']);fr=dict(etapa='1.30.B',cenario='A',identidade=identity,melhor_epoca=best,epocas_internas=len(h),menor_val_loss=float(h.val_loss.min()),limiares=limits,percentil=95,regra='score > limiar',treino_sem_selecao_rotulos=True,teste_A_avaliado=False,normalizacao_monitoramento='preprocessamento ajustado em todo treino A, monitoramento interno apenas para epocas; nao estimativa independente',hashes={p.name:sha(p) for p in [ih,fh,mp,sp,im]});writej(freeze,fr)
    check(set(limits)==set(MODELS),'Limiares A incompletos');s=score(m,X);saved=loadz(sp);check(np.allclose(s,saved['scores'],rtol=1e-6,atol=1e-6) and np.isclose(np.percentile(saved['scores'],95),limits['LSTM_Autoencoder'],atol=1e-10,rtol=1e-10) and np.array_equal(s>limits['LSTM_Autoencoder'],saved['scores']>limits['LSTM_Autoencoder']),'LSTM A nao reproduz treino')
    print('5 detectores congelados. Iniciando inferencia A, sem ajuste pelo teste.',flush=True)
    # Nenhum rotulo de teste entra na inferencia; janelas reiniciam na linha 400.
    raw=[]
    for r in te.itertuples():
        df=pd.read_csv(rawdir/r.experiment,sep=';',usecols=S+['datetime']);check(len(df)==r.end_row_exclusive,'Comprimento bruto divergente');d=df.iloc[r.start_row:r.end_row_exclusive].copy();d['datetime']=pd.to_datetime(d.datetime);d['experiment']=r.experiment;d['row_id']=np.arange(r.start_row,r.end_row_exclusive);raw.append(d)
    raw=pd.concat(raw,ignore_index=True).sort_values(ID).reset_index(drop=True);check(len(raw)==23801 and not raw.duplicated(ID).any(),'Cobertura A invalida');xt=(raw[S].to_numpy(float)-z['mediana'])/z['escala'];check(np.isfinite(xt).all(),'Entradas invalidas');ws=[];ps=[];prep=[]
    for exp,g in raw.groupby('experiment',sort=False):
        w,p=windows(xt[g.index],g.datetime.to_numpy());ws.append(w);ps.append(p);prep.append(dict(experiment=exp,Observacoes=len(g),Janelas_preenchidas=int((p>0).sum()),Primeiro_row_id=int(g.row_id.iloc[0])))
    W=np.concatenate(ws);pads=np.concatenate(ps);scores=classical(obj,xt,W);scores['LSTM_Autoencoder']=score(m,W);pred=[]
    for k,v in scores.items():
        check(v.shape==(23801,) and np.isfinite(v).all(),'Scores teste invalidos');g=raw[ID].copy();g['Modelo']=k;g['y_score']=v;g['y_pred']=(v>limits[k]).astype(int);g['Limiar']=limits[k];g['linhas_preenchidas']=0 if k.startswith('PCA_') else pads;pred.append(g);print('Inferencia A:',k,len(g),flush=True)
    pred=pd.concat(pred,ignore_index=True);check(len(pred)==119005 and not pred.duplicated(['Modelo']+ID).any(),'Predicoes A invalidas')
    # Rotulos consultados somente agora, inclusive CP1 original para reconhecer censura no corte.
    cpinfo={}
    for exp in te.experiment:
        d=pd.read_csv(rawdir/exp,sep=';',usecols=['datetime','changepoint']);ix=np.flatnonzero(d.changepoint.to_numpy()==1);cpinfo[exp]=(int(ix[0]),str(pd.Timestamp(d.datetime.iloc[ix[0]]))) if len(ix) else (None,None)
    spec=importlib.util.spec_from_file_location('avaliador_A',P/'03_Evaluation/SKAB_V1_evaluation.py');av=importlib.util.module_from_spec(spec);spec.loader.exec_module(av)
    metrics=[];per=[];ev=[];temporal=[];families=[];evaluated=[];truth=None
    for k,g in pred.groupby('Modelo'):
        met,pe,v=av.evaluate_predictions(g,rawdir,man,'A','test',require_full_coverage=True);v=v.merge(g[ID+['Limiar','linhas_preenchidas']],on=ID,validate='one_to_one').sort_values(ID);check(len(v)==23801 and v._merge.eq('both').all(),'Cobertura avaliador A invalida');md=v[ID+['datetime','y_true','changepoint']].reset_index(drop=True)
        if truth is None:truth=md
        else:pd.testing.assert_frame_equal(truth,md)
        v['Modelo']=k;v['Familia']=v.experiment.str.split('/').str[0];evaluated.append(v);per.append(pe.assign(Modelo=k));pr,rc,_=precision_recall_curve(v.y_true,v.y_score);met['AUC_PR_trapezoidal']=auc(rc,pr);met['Limiar']=limits[k];local=[];cps=[];pcs=[]
        for exp,a in v.groupby('experiment'):
            a=a.sort_values('row_id');d=event(a,*cpinfo[exp]);local.append(dict(Modelo=k,experiment=exp,**d));t=pd.DatetimeIndex(a.datetime);cps.append(pd.Series(a.changepoint.to_numpy(int),index=t));pcs.append(pd.Series(np.abs(np.diff(a.y_pred.to_numpy(int),prepend=0)),index=t))
        l=pd.DataFrame(local);ev.extend(local);met.update(Eventos_em_teste=int(l.Evento_em_teste.sum()),Eventos_detectados=int(l.Evento_detectado.sum()),Eventos_CP1_observavel=int(l.CP1_observavel.sum()),Eventos_com_atraso=int(l.Atraso_s.notna().sum()),Atraso_medio_s=l.Atraso_s.mean(),Antecedencias_candidatas=int(l.Antecedencia_candidata_s.notna().sum()),Episodios_falsos=int(l.Episodios_falsos.sum()),Episodios_falsos_estritos=int(l.Episodios_falsos_estritos.sum()),Exposicao_normal_s=int(l.Exposicao_normal_s.sum()));met['FA_dia']=86400*met['Episodios_falsos']/met['Exposicao_normal_s'] if met['Exposicao_normal_s'] else np.nan;met['FA_dia_estrito']=86400*met['Episodios_falsos_estritos']/met['Exposicao_normal_s'] if met['Exposicao_normal_s'] else np.nan
        tm=dict(Modelo=k,CP_reais=int(l.CP_reais.sum()),CP_previstos=int(sum(a.sum() for a in pcs)))
        try:
            a=av.temporal_metrics(cps,pcs);ad=a['ADD_official'];nb=a['NAB_official'];check(int(ad[3])==tm['CP_reais'],'CP oficial divergente');n=tm['CP_reais']-int(ad[1]);tm.update(Status='OK',ADD_s=pd.Timedelta(ad[0]).total_seconds() if n>0 and not pd.isna(ad[0]) else np.nan,CP_detectados=n,CP_perdidos=int(ad[1]),FP_temporais=int(ad[2]),NAB_Standard=float(nb['Standard']),NAB_LowFP=float(nb['LowFP']),NAB_LowFN=float(nb['LowFN']))
        except Exception as e:tm.update(Status='ERRO',Erro=repr(e))
        temporal.append(tm);metrics.append(dict(Modelo=k,**met));
        for fam,a in v.groupby('Familia'):families.append(dict(Modelo=k,Familia=fam,**av.binary_metrics(a.y_true,a.y_pred,a.y_score)))
    met=pd.DataFrame(metrics).merge(pd.DataFrame(temporal),on='Modelo',validate='one_to_one');ev=pd.DataFrame(ev);evaluated=pd.concat(evaluated,ignore_index=True);check(len(met)==5 and len(ev)==170 and len(evaluated)==119005 and not evaluated.duplicated(['Modelo']+ID).any(),'Contagens finais divergentes')
    result.mkdir();tables={'metricas_gerais':met,'metricas_experimentos':pd.concat(per,ignore_index=True),'metricas_familias':pd.DataFrame(families),'eventos_temporais':ev,'metricas_ADD_NAB':pd.DataFrame(temporal),'previsoes_avaliadas':evaluated,'auditoria_preparacao':pd.DataFrame(prep),'limiares':pd.DataFrame([dict(Modelo=k,Limiar=v) for k,v in limits.items()])}
    for n,t in tables.items():t.to_csv(result/f'{n}_SKAB_1_30_B.csv',index=False)
    for p in [ih,fh,freeze]: (result/p.name).write_bytes(p.read_bytes())
    fig,ax=plt.subplots(figsize=(9,5));met.set_index('Modelo')[['F1','average_precision','AUC_PR_trapezoidal']].plot.bar(ax=ax,rot=20);ax.axhline(.78,ls='--',color='gray',label='F1 referencia do protocolo (nao equivalencia)');ax.legend();ax.set_ylim(0,1);ax.set_title('Cenario A — particionamento oficial, pipeline proprio');fig.tight_layout();fig.savefig(result/'metricas_SKAB_1_30_B.png',dpi=300);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));ax.plot(h.epoca,h.loss,label='Ajuste interno');ax.plot(h.epoca,h.val_loss,label='Monitoramento');ax.axvline(best,ls='--',label='Melhor epoca');ax.set(xlabel='Epoca',ylabel='MSE');ax.legend();fig.tight_layout();fig.savefig(result/'curva_LSTM_SKAB_1_30_B.png',dpi=300);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4));met.set_index('Modelo')[['FAR_pct','MAR_pct']].plot.bar(ax=ax,rot=20);ax.set_ylabel('%');fig.tight_layout();fig.savefig(result/'FAR_MAR_SKAB_1_30_B.png',dpi=300);plt.close(fig)
    final=dict(etapa='1.30.B',cenario='A',particao='test',n_teste=23801,n_previsoes=119005,n_experimentos=34,configuracoes=5,teste_A_avaliado=True,ajuste_pelo_teste=False,rotulos_usados_no_ajuste=False,anomalias_treino=296,pesos_B_reutilizados=False,limiares_B_reutilizados=False,sha256_politica_A=sha(polpath),sha256_congelamento_A=sha(freeze),sha256_politica_B=pol['sha256_politica_B'],sha256_script=sha(Path(__file__)),versoes=env,regra='score > limiar P95; reinicio na linha 400; janela causal sem atravessar particoes',CP1='primeiro changepoint do experimento completo; atraso/antecedencia ausentes quando CP1 anterior ao corte ou evento ja ativo no inicio; nao confundir CP posterior com inicio',FA_dia='exposicao nominal 1s por observacao normal',ADD_NAB='avaliador oficial no sufixo; transicoes com prepend=0 conforme B; pode incluir ativacao na fronteira; sem inventar metricas quando avaliador falha',limitacoes=['Cenarios compartilham observacoes; A nao e teste de experimentos independentes nem divisao aleatoria','Particao oficial nao garante equivalencia aos algoritmos do leaderboard','Monitoramento interno da LSTM usa normalizacao do treino A completo','Alarmes candidatos nao comprovam precursor fisico'],hashes_produtos={p.name:sha(p) for p in sorted(result.iterdir())});writej(result/'politica_avaliacao_SKAB_1_30_B.json',final)
    zp=result/'Resultados_SKAB_1_30_B_LSTM_Avaliacao.zip'
    with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED) as f:
        for p in sorted(result.iterdir()):
            if p!=zp:f.write(p,p.name)
    print('ETAPA 1.30.B CONCLUIDA | 5 configuracoes | 119005 previsoes | 170 diagnosticos | 15 arquivos',flush=True);print(met[['Modelo','F1','average_precision','FAR_pct','MAR_pct','Eventos_detectados','Eventos_em_teste','Status']].to_string(index=False));print('ZIP:',zp)
    if download:
        from google.colab import files
        files.download(str(zp))
    return zp
if __name__=='__main__':main()

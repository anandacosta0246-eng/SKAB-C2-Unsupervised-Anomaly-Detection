# C2 - SKAB V1 | 1.22.D.2 - Ablacao efetiva da LSTM
# Executar no Google Colab. Configuracoes definidas antes da avaliacao.
from pathlib import Path
from google.colab import drive, files
import os, json, hashlib, importlib.util, zipfile, gc, traceback
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras

# 1. Configuracao. Pode ser alterado pela celula de chamada.
MAX_NOVOS = int(os.environ.get('SKAB_D2_MAX_NOVOS', '2'))
assert 1 <= MAX_NOVOS <= 16
if not Path('/content/drive/MyDrive').is_dir():
    drive.mount('/content/drive', timeout_ms=180000)
RAIZ = Path('/content/drive/MyDrive/Processamento_IA_Trabalho_C2/SKAB_V1_C2')
R = RAIZ / '02_resultados_C2'
N = R / '08_experimento_normal'
BASE = R / '07_avaliacao_validacao/robustez_sensores_1_22'
OFICIAL = RAIZ / '01_pacote_extraido/SKAB_V1_SHARED/03_Evaluation'
OUT = BASE / '05_ablacao_lstm'
OUT.mkdir(parents=True, exist_ok=True)
S = ['Accelerometer1RMS','Accelerometer2RMS','Current','Pressure','Temperature','Thermocouple','Voltage','Volume Flow RateRMS']
REG = ['Original','Normal']
# Ordem de execucao apenas: todos os oito sensores serao retirados.
ORDEM = ['Pressure','Voltage','Accelerometer1RMS','Accelerometer2RMS','Current','Temperature','Thermocouple','Volume Flow RateRMS']
MON = {'other/1.csv','other/11.csv','valve1/7.csv','valve1/9.csv'}
KEY = ['experiment','row_id']; CFG = ['Modelo','Regime','Sensor_retirado']
MODEL = 'LSTM_Autoencoder'; SUF = 'SKAB_1_22_D2'
keras.utils.set_random_seed(42)
try:
    tf.config.experimental.enable_op_determinism()
    DET = True
except Exception as exc:
    DET = False
    print('Aviso determinismo:', repr(exc))
ENV = {'tensorflow':tf.__version__, 'keras':getattr(keras,'__version__','ND'), 'gpus':[str(x) for x in tf.config.list_physical_devices('GPU')], 'determinismo_solicitado':DET}
print('ETAPA 1.22.D.2 | Ambiente:', ENV)

def readj(p):
    with open(p, encoding='utf-8') as f: return json.load(f)
def writej(p, data):
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    tmp.replace(p)
def sha(p):
    h = hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()
def locate(p, name):
    if (p/name).is_file(): return p
    matches = [x for x in p.parent.glob(p.name+'_*') if (x/name).is_file()]
    assert len(matches)==1, (p, matches)
    return matches[0]
def save_npz(p, **kwargs):
    tmp = p.with_name(p.stem+'.tmp.npz')
    np.savez_compressed(tmp, **kwargs)
    tmp.replace(p)
def save_model(m,p):
    tmp = p.with_name(p.stem+'.tmp.keras')
    m.save(tmp); tmp.replace(p)
def reset():
    keras.backend.clear_session(); gc.collect(); keras.utils.set_random_seed(42)

# 2. Políticas anteriores e avaliador congelado.
D1 = locate(BASE/'04_ablacao_classicos','politica_ablacao_SKAB_1_22_D1.json')
C = locate(BASE/'03_avaliacao_comparativa','politica_robustez_SKAB_1_22_C.json')
E = locate(N/'04_avaliacao_comparativa_1_20_E','previsoes_avaliadas_SKAB_1_20_E.csv')
P = locate(N/'01_preparacao_1_20_B','janelas_treino_normal_SKAB_1_20_B.npz')
LO = R/'06_modelos_nao_supervisionados/lstm_autoencoder_1_14'
LN = locate(N/'03_lstm_1_20_D','modelo_LSTM_Normal_SKAB_1_20_D.keras')
pd1 = readj(D1/'politica_ablacao_SKAB_1_22_D1.json'); pc = readj(C/'politica_robustez_SKAB_1_22_C.json')
assert pd1['configuracoes_totais']==72 and pd1['avaliacoes_temporais_OK']==72
assert pc['configuracoes']==170 and pc['avaliacoes_temporais_OK']==170
for pol in [pd1,pc]: assert pol['cenario']=='B' and not pol['teste_utilizado']
lock=readj(OFICIAL/'SKAB_V1_metric_lock.json'); assert lock['metric_status']=='frozen'
hashes={n:sha(OFICIAL/n) for n in ['SKAB_V1_evaluation.py','SKAB_V1_official_metrics.py','SKAB_V1_metric_config.json']}
for n,h in hashes.items(): assert h==lock['products'][n]==pd1['hashes_avaliador'][n]==pc['hashes_avaliador'][n]
mc=readj(OFICIAL/'SKAB_V1_metric_config.json')['temporal_evaluation']; assert mc['window_width']=='60s' and mc['window_destination']=='righter'
spec=importlib.util.spec_from_file_location('avaliador_SKAB_122D2',OFICIAL/'SKAB_V1_evaluation.py'); av=importlib.util.module_from_spec(spec); spec.loader.exec_module(av)
ref_file=E/'previsoes_avaliadas_SKAB_1_20_E.csv'
ref=pd.read_csv(ref_file,usecols=KEY+['Modelo','Regime','y_pred','y_score']); ref=ref.loc[ref.Modelo.eq(MODEL)].copy()
assert len(ref)==15322 and not ref.duplicated(['Regime']+KEY).any()
ids_ref=ref.loc[ref.Regime.eq('Original'),KEY].sort_values(KEY).reset_index(drop=True)
FONTES={
 'Original':{'t':R/'04_janelas_normalizadas/janelas_treino_SKAB_1_6.npz','v':R/'05_cobertura_integral/janelas_validacao_integral_SKAB_1_7.npz','meta':R/'05_cobertura_integral/metadados_validacao_integral_SKAB_1_7.csv','modelo':LO/'modelo_LSTM_SKAB_1_14.keras','pol':LO/'politica_LSTM_SKAB_1_14.json','st':LO/'scores_treinamento_LSTM_SKAB_1_14.npz','n':2054,'aj':1664,'mon':390},
 'Normal':{'t':P/'janelas_treino_normal_SKAB_1_20_B.npz','v':P/'janelas_validacao_normal_SKAB_1_20_B.npz','meta':P/'metadados_validacao_SKAB_1_20_B.csv','modelo':LN/'modelo_LSTM_Normal_SKAB_1_20_D.keras','pol':LN/'politica_LSTM_Normal_SKAB_1_20_D.json','st':LN/'scores_treinamento_LSTM_Normal_SKAB_1_20_D.npz','n':1204,'aj':973,'mon':231}}
pols={r:readj(FONTES[r]['pol']) for r in REG}
for r,pol in pols.items():
    assert pol['sensores']==S and pol['janela_observacoes']==60 and not pol['teste_utilizado']
    assert pol['encoder']==[64,32] and pol['decoder']==[32,64]
    assert pol['seed']==42 and pol['batch_size']==32 and pol['epocas_maximas']==200 and pol['early_stopping_patience']==25
    assert pol['learning_rate']==0.001 and pol['clipnorm']==1.0 and pol['limiar_percentil']==95
    assert set(pol['experimentos_monitoramento_interno'])==MON
# 3. Dados sem rotulos de validacao. Verificar IDs e preservar normalizacao.
def dados(r):
    f=FONTES[r]
    with np.load(f['t'],allow_pickle=False) as d:
        Xt=d['X'].astype(np.float32); exp=d['experimentos'].astype(str); ini=d['inicio']; fim=d['fim']; assert d['sensores'].astype(str).tolist()==S
    with np.load(f['v'],allow_pickle=False) as d:
        Xv=d['X'].astype(np.float32); ids=pd.DataFrame({'experiment':d['experimentos'].astype(str),'row_id':d['row_id']}); assert d['sensores'].astype(str).tolist()==S
    assert Xt.shape==(f['n'],60,8) and Xv.shape==(7661,60,8)
    assert np.isfinite(Xt).all() and np.isfinite(Xv).all() and np.all(fim-ini+1==60) and np.all(ini%10==0)
    assert len(set(exp))==20 and not set(exp).intersection(ids.experiment)
    assert ids.sort_values(KEY).reset_index(drop=True).equals(ids_ref)
    mt=pd.DataFrame({'experiment':exp,'inicio':ini,'fim':fim}); assert not mt.duplicated().any()
    mv=ids.merge(pd.read_csv(f['meta'],usecols=KEY+['linhas_preenchidas']),on=KEY,how='left',validate='one_to_one',indicator='_audit',sort=False)
    assert mv._audit.eq('both').all() and mv.linhas_preenchidas.gt(0).sum()==720 and mv.linhas_preenchidas.between(0,59).all(); mv=mv.drop(columns='_audit')
    if r=='Normal':
        a=pd.read_csv(P/'metadados_treino_normal_SKAB_1_20_B.csv'); assert len(a)==len(mt) and a.Observacoes_anomalas.eq(0).all()
        assert np.array_equal(a.Experimento.astype(str),exp) and np.array_equal(a.Linha_inicio,ini) and np.array_equal(a.Linha_fim,fim)
    mon=mt.experiment.isin(MON).to_numpy(); assert mon.sum()==f['mon'] and (~mon).sum()==f['aj']
    assert mt.loc[mon,'experiment'].nunique()==4 and mt.loc[~mon,'experiment'].nunique()==16
    return Xt,Xv,mt,mv,mon
D={r:dados(r) for r in REG}
source_hash={r:{k:sha(v) for k,v in FONTES[r].items() if isinstance(v,Path)} for r in REG}
source_hash['referencia']=sha(ref_file)
source_hash['normal_meta']=sha(P/'metadados_treino_normal_SKAB_1_20_B.csv')
# Impedir reutilizacao acidental de resultados gerados com dados diferentes.
protocol={'versao':1,'fontes_sha256':source_hash,'sensores':S,'regimes':REG,'janela':60,'seed':42,'batch_size':32,'epocas_maximas':200,'patience':25,'learning_rate':0.001,'clipnorm':1.0,'monitoramento':sorted(MON),'percentil':95,'parametros':64455}
prot=OUT/'protocolo_execucao.json'
if prot.exists(): assert readj(prot)==protocol, 'Protocolo/dados alterados; nao misturar resultados.'
else: writej(prot,protocol)

# 4. Arquitetura e inferencia.
def construir():
    inp=keras.Input(shape=(60,7)); x=keras.layers.LSTM(64,return_sequences=True)(inp); x=keras.layers.LSTM(32)(x); x=keras.layers.RepeatVector(60)(x); x=keras.layers.LSTM(32,return_sequences=True)(x); x=keras.layers.LSTM(64,return_sequences=True)(x); out=keras.layers.TimeDistributed(keras.layers.Dense(7))(x)
    m=keras.Model(inp,out); m.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001,clipnorm=1.0),loss='mse'); assert m.count_params()==64455; return m

def erros(m,X):
    rec=m.predict(X,batch_size=32,verbose=0); assert rec.shape==X.shape
    e=(X.astype(np.float64)-rec.astype(np.float64))**2; es=e.mean(axis=1); st=e.mean(axis=(1,2)); assert np.isfinite(es).all() and np.allclose(st,es.mean(axis=1),atol=1e-12); return st,es

def load_scores(p):
    with np.load(p,allow_pickle=False) as d: return {k:d[k] for k in d.files}

def pasta(r,s): return OUT/r/('referencia' if s=='Nenhum' else f'sem_{S.index(s)+1:02d}')

def conferir_salvo(r,s):
    p=pasta(r,s); marker=p/'resultado.json'
    if not marker.exists(): return False
    a=readj(marker); assert a['Regime']==r and a['Sensor_retirado']==s
    assert a['sha256_scores']==sha(p/'scores.npz')
    if s!='Nenhum':
        for k,n in [('sha256_modelo','modelo.keras'),('sha256_hist_interno','historico_interno.csv'),('sha256_hist_final','historico_final.csv')]: assert a[k]==sha(p/n)
    return True

# 5. Auditar as duas referencias apenas uma vez.
for r in REG:
    p=pasta(r,'Nenhum'); p.mkdir(parents=True,exist_ok=True)
    if conferir_salvo(r,'Nenhum'): print('Referencia recuperada:',r); continue
    Xt,Xv,mt,mv,mon=D[r]; f=FONTES[r]; reset(); m=keras.models.load_model(f['modelo'],compile=False); assert m.count_params()==64776
    st,et=erros(m,Xt); sv,ev=erros(m,Xv)
    with np.load(f['st'],allow_pickle=False) as d:
        sr=d['scores'].astype(float); assert np.array_equal(d['experimentos'].astype(str),mt.experiment) and np.array_equal(d['inicio'],mt.inicio) and np.array_equal(d['fim'],mt.fim)
    lim=float(pols[r]['limiar']); assert np.isclose(np.percentile(sr,95),lim,atol=1e-7,rtol=1e-7)
    rr=mv[KEY].merge(ref.loc[ref.Regime.eq(r),KEY+['y_score','y_pred']],on=KEY,how='left',validate='one_to_one',indicator='_audit',sort=False); assert rr._audit.eq('both').all()
    vr=rr.y_score.to_numpy(float); assert np.allclose(st,sr,atol=2e-6,rtol=2e-5) and np.allclose(sv,vr,atol=2e-6,rtol=2e-5)
    assert np.array_equal(sv>lim,rr.y_pred.to_numpy(bool)) and np.array_equal(vr>lim,rr.y_pred.to_numpy(bool))
    save_npz(p/'scores.npz',st=sr,sv=vr,et=et,ev=ev,limiar=np.asarray(lim))
    writej(p/'resultado.json',{'Regime':r,'Sensor_retirado':'Nenhum','Novo_treinamento':False,'Sensores':S,'Parametros_treinaveis':64776,'Melhor_epoca':pols[r]['melhor_epoca'],'Epocas_internas':pols[r]['epocas_treinamento_interno'],'Janelas_ajuste_interno':int((~mon).sum()),'Janelas_monitoramento':int(mon.sum()),'Erro_maximo_treino':float(np.max(np.abs(st-sr))),'Erro_maximo_validacao':float(np.max(np.abs(sv-vr))),'sha256_scores':sha(p/'scores.npz'),'ambiente':ENV})
    del m; reset(); print('Referencia reproduzida:',r)

# 6. Novo ajuste em sete sensores. Cada fase concluida fica no Drive.
def treinar(r,s):
    p=pasta(r,s); p.mkdir(parents=True,exist_ok=True); Xt,Xv,mt,mv,mon=D[r]
    ix=[i for i,k in enumerate(S) if k!=s]; restantes=[S[i] for i in ix]; T=Xt[:,:,ix].copy(); V=Xv[:,:,ix].copy(); assert T.shape==(len(Xt),60,7) and V.shape==(7661,60,7)
    assert np.array_equal(T,Xt[:,:,ix]) and np.array_equal(V,Xv[:,:,ix]); print('\nRegime:',r,'| Retirado:',s,'| Ajuste:',T[~mon].shape,'| Monitor:',T[mon].shape,flush=True)
    hi=p/'historico_interno.csv'; hf=p/'historico_final.csv'; interno=p/'interno_concluido.json'; final=p/'final_concluido.json'; arq_m=p/'modelo.keras'
    if interno.exists():
        a=readj(interno); assert a['sha256_historico']==sha(hi); h=pd.read_csv(hi); print('Treinamento interno recuperado.')
    else:
        reset(); m=construir(); cb=keras.callbacks.EarlyStopping(monitor='val_loss',mode='min',patience=25,min_delta=0.,restore_best_weights=True)
        h=pd.DataFrame(m.fit(T[~mon],T[~mon],validation_data=(T[mon],T[mon]),epochs=200,batch_size=32,shuffle=True,callbacks=[cb,keras.callbacks.TerminateOnNaN()],verbose=2).history)
        h.insert(0,'epoca',np.arange(1,len(h)+1)); assert len(h)>0 and np.isfinite(h[['loss','val_loss']]).all().all()
        h.to_csv(hi,index=False); a={'melhor_epoca':int(h.loc[h.val_loss.idxmin(),'epoca']),'epocas_internas':len(h),'menor_val_loss':float(h.val_loss.min()),'sha256_historico':sha(hi),'ambiente':ENV}; writej(interno,a); del m; reset()
    best=int(a['melhor_epoca']); assert 1<=best<=200 and len(h)==a['epocas_internas'] and best==int(h.loc[h.val_loss.idxmin(),'epoca'])
    print('Melhor epoca:',best,flush=True)
    if final.exists():
        b=readj(final); assert b['sha256_modelo']==sha(arq_m) and b['sha256_historico']==sha(hf) and b['melhor_epoca']==best; h2=pd.read_csv(hf); print('Treinamento final recuperado.')
    else:
        reset(); m=construir(); h2=pd.DataFrame(m.fit(T,T,epochs=best,batch_size=32,shuffle=True,callbacks=[keras.callbacks.TerminateOnNaN()],verbose=2).history)
        h2.insert(0,'epoca',np.arange(1,len(h2)+1)); assert len(h2)==best and np.isfinite(h2.loss).all(); h2.to_csv(hf,index=False); save_model(m,arq_m); b={'melhor_epoca':best,'sha256_modelo':sha(arq_m),'sha256_historico':sha(hf),'ambiente':ENV}; writej(final,b); del m; reset()
    assert len(h2)==best and np.isfinite(h2.loss).all()
    reset(); m=keras.models.load_model(arq_m,compile=False); assert m.count_params()==64455 and m.input_shape[-2:]==(60,7) and m.output_shape[-2:]==(60,7)
    st,et=erros(m,T); sv,ev=erros(m,V); lim=float(np.percentile(st,95)); save_npz(p/'scores.npz',st=st,sv=sv,et=et,ev=ev,limiar=np.asarray(lim))
    writej(p/'resultado.json',{'Regime':r,'Sensor_retirado':s,'Novo_treinamento':True,'Sensores':restantes,'Parametros_treinaveis':64455,'Melhor_epoca':best,'Epocas_internas':len(h),'Menor_val_loss':a['menor_val_loss'],'Loss_inicial':float(h2.loss.iloc[0]),'Loss_final':float(h2.loss.iloc[-1]),'Janelas_ajuste_interno':int((~mon).sum()),'Janelas_monitoramento':int(mon.sum()),'sha256_scores':sha(p/'scores.npz'),'sha256_modelo':sha(arq_m),'sha256_hist_interno':sha(hi),'sha256_hist_final':sha(hf),'ambiente_interno':a['ambiente'],'ambiente_final':b['ambiente'],'ambiente_inferencia':ENV})
    del m; reset(); print('CONFIGURACAO CONCLUIDA:',r,s,flush=True)

# 7. Lotes: todos os sensores nos dois regimes. Nenhuma escolha baseada nos rotulos.
configs=[(r,s) for s in ORDEM for r in REG]
pend=[(r,s) for r,s in configs if not conferir_salvo(r,s)]
print('Novos modelos ja concluidos:',16-len(pend),'/16 | Neste lote:',min(MAX_NOVOS,len(pend)))
for r,s in pend[:MAX_NOVOS]: treinar(r,s)
concl=[(r,s) for r,s in configs if conferir_salvo(r,s)]
progress=pd.DataFrame([{'Regime':r,'Sensor_retirado':s,'Concluido':(r,s) in concl} for r,s in configs]); progress.to_csv(OUT/'progresso.csv',index=False)
print('\nPROGRESSO:',len(concl),'/16 novos modelos')
print(progress.to_string(index=False))

# 8. Consolidar somente quando TODOS os novos modelos estiverem prontos.
def consolidar():
    # Rotulos oficiais da validacao sao consultados somente apos concluir o conjunto de ajustes.
    labels=pd.read_csv(ref_file,usecols=KEY+['Modelo','Regime','datetime','y_true','changepoint','Familia'])
    labels=labels.loc[labels.Modelo.eq('Isolation_Forest')&labels.Regime.eq('Original')].drop(columns=['Modelo','Regime']); labels['datetime']=pd.to_datetime(labels.datetime)
    assert len(labels)==7661 and not labels.duplicated(KEY).any() and labels.y_true.sum()==2674 and labels.changepoint.sum()==28
    rob=pd.read_csv(C/'metricas_robustez_consolidadas_SKAB_1_22_C.csv'); rob=rob.loc[rob.Modelo.eq(MODEL)].copy(); base=rob.loc[rob.Intervencao.eq('Referencia')].set_index('Regime'); assert len(base)==2
    pred=[]; rows=[]; events=[]; fam=[]; train=[]; sensor_rows=[]; h_in=[]; h_fin=[]; audit=[]; exp_scores={}; temporal_errors=[]
    for r,s in [(r,'Nenhum') for r in REG]+configs:
        p=pasta(r,s); info=readj(p/'resultado.json'); a=load_scores(p/'scores.npz'); st,sv,et,ev,lim=a['st'],a['sv'],a['et'],a['ev'],float(a['limiar']); Xt,Xv,mt,mv,mon=D[r]; n=len(info['Sensores']); assert n==(8 if s=='Nenhum' else 7)
        assert st.shape==(len(mt),) and sv.shape==(7661,) and et.shape==(len(mt),n) and ev.shape==(7661,n)
        assert np.isfinite(st).all() and np.isfinite(sv).all() and np.isfinite(et).all() and np.isfinite(ev).all() and (et>=0).all() and (ev>=0).all()
        assert np.allclose(et.mean(axis=1),st,atol=2e-6,rtol=2e-5) and np.allclose(ev.mean(axis=1),sv,atol=2e-6,rtol=2e-5) and np.isclose(np.percentile(st,95),lim,atol=1e-7,rtol=1e-7)
        ident={'Modelo':MODEL,'Regime':r,'Sensor_retirado':s}; g=mv.copy(); g=g.merge(labels,on=KEY,how='left',validate='one_to_one',indicator='_audit',sort=False); assert g._audit.eq('both').all() and g[KEY].equals(mv[KEY]); g=g.drop(columns='_audit')
        for k,v in ident.items(): g[k]=v
        g['Sensores_entrada']=n; g['Limiar']=lim; g['y_score']=sv; g['y_pred']=(sv>lim).astype(np.int8); pred.append(g)
        prefix=f'{r}__{s}'; exp_scores.update({prefix+'__scores':st,prefix+'__limiar':np.asarray(lim),prefix+'__experimentos':mt.experiment.to_numpy(dtype=str),prefix+'__inicio':mt.inicio.to_numpy(),prefix+'__fim':mt.fim.to_numpy()})
        train.append({**ident,'Novo_treinamento':s!='Nenhum','Sensores_entrada':n,'Parametros_treinaveis':info['Parametros_treinaveis'],'Janelas_treino':len(st),'Janelas_ajuste_interno':info['Janelas_ajuste_interno'],'Janelas_monitoramento':info['Janelas_monitoramento'],'Epocas_internas':info['Epocas_internas'],'Melhor_epoca':info['Melhor_epoca'],'Menor_val_loss':info.get('Menor_val_loss',np.nan),'Loss_inicial':info.get('Loss_inicial',np.nan),'Loss_final':info.get('Loss_final',np.nan),'Limiar':lim,'Sinalizadas_treino':int((st>lim).sum()),'MSE_medio_treino':float(st.mean()),'MSE_medio_validacao':float(sv.mean())})
        if s=='Nenhum': audit.append({**ident,'Erro_maximo_treino':info['Erro_maximo_treino'],'Erro_maximo_validacao':info['Erro_maximo_validacao'],'Previsoes_reproduzidas':True})
        else:
            for nm,dest in [('historico_interno.csv',h_in),('historico_final.csv',h_fin)]:
                h=pd.read_csv(p/nm)
                for k,v in ident.items(): h[k]=v
                dest.append(h)
        for j,sensor in enumerate(info['Sensores']):
            sensor_rows.append({**ident,'Sensor_reconstruido':sensor,'MSE_medio_treino':float(et[:,j].mean()),'MSE_medio_validacao':float(ev[:,j].mean()),'MSE_medio_validacao_normal':float(ev[g.y_true.eq(0).to_numpy(),j].mean()),'MSE_medio_validacao_anomala':float(ev[g.y_true.eq(1).to_numpy(),j].mean())})
        met=av.binary_metrics(g.y_true.to_numpy(int),g.y_pred.to_numpy(int),g.y_score.to_numpy(float))
        for f,h in g.groupby('Familia'): fam.append({**ident,'Familia':f,**av.binary_metrics(h.y_true.to_numpy(int),h.y_pred.to_numpy(int),h.y_score.to_numpy(float))})
        cps=[]; predcps=[]; local=[]
        for exp,h in g.groupby('experiment',sort=True):
            h=h.sort_values('row_id'); y=h.y_true.to_numpy(int); pr=h.y_pred.to_numpy(int); cp=h.changepoint.to_numpy(int); t=pd.DatetimeIndex(h.datetime); ix=np.flatnonzero(cp==1); hit=np.flatnonzero((y==1)&(pr==1)); false=(y==0)&(pr==1); assert len(ix)==4 and t.is_monotonic_increasing and not t.has_duplicates
            rr={**ident,'experiment':exp,'Evento_detectado':bool(len(hit)),'TP_evento':len(hit),'Atraso_s':(t[hit[0]]-t[ix[0]]).total_seconds() if len(hit) else np.nan,'Alarme_ja_ativo_CP1':bool(ix[0]>0 and pr[ix[0]-1]==1 and pr[ix[0]]==1),'Episodios_falsos':int((false&~np.r_[False,false[:-1]]).sum()),'Exposicao_normal_s':int((y==0).sum())}; events.append(rr); local.append(rr); cps.append(pd.Series(cp,index=t)); predcps.append(pd.Series(np.abs(np.diff(pr,prepend=0)),index=t))
        l=pd.DataFrame(local); assert l.Exposicao_normal_s.sum()==4987; n_ev=int(l.Evento_detectado.sum()); nf=int(l.Episodios_falsos.sum()); sig=int(g.y_pred.sum())
        rr={**ident,**met,'Sensores_entrada':n,'Limiar':lim,'Sinalizadas':sig,'Saturacao_positiva':sig==7661,'Saturacao_negativa':sig==0,'Eventos_detectados':n_ev,'Eventos_perdidos':7-n_ev,'Atraso_medio_s':l.Atraso_s.mean(),'Episodios_falsos':nf,'FA_dia':nf*86400/4987}
        try:
            tm=av.temporal_metrics(cps,predcps); ad=tm['ADD_official']; nb=tm['NAB_official']; assert int(ad[3])==28; ncp=int(ad[3])-int(ad[1]); rr.update({'Status_ADD_NAB':'OK','ADD_s':pd.Timedelta(ad[0]).total_seconds() if ncp>0 and not pd.isna(ad[0]) else np.nan,'CP_detectados':ncp,'CP_perdidos':int(ad[1]),'FP_temporais':int(ad[2]),'NAB_Standard':float(nb['Standard']),'NAB_LowFP':float(nb['LowFP']),'NAB_LowFN':float(nb['LowFN'])})
        except Exception as exc:
            rr.update({'Status_ADD_NAB':'ERRO',**{k:np.nan for k in ['ADD_s','CP_detectados','CP_perdidos','FP_temporais','NAB_Standard','NAB_LowFP','NAB_LowFN']}}); temporal_errors.append({**ident,'erro':repr(exc),'traceback':traceback.format_exc()})
        if s=='Nenhum':
            for k in ['TP','TN','FP','FN','F1','average_precision','FAR_pct','MAR_pct','MCC','Eventos_detectados','Atraso_medio_s','Episodios_falsos']:
                assert np.isclose(rr[k],base.loc[r,k],atol=1e-8,rtol=0,equal_nan=True),(r,k)
            if rr['Status_ADD_NAB']=='OK':
                for k in ['ADD_s','CP_detectados','CP_perdidos','FP_temporais','NAB_Standard','NAB_LowFP','NAB_LowFN']: assert np.isclose(rr[k],base.loc[r,k],atol=1e-8,rtol=0,equal_nan=True),(r,k)
        rows.append(rr); print('Avaliado:',r,s,'| F1:',round(rr['F1'],4),'| ADD/NAB:',rr['Status_ADD_NAB'])
    m=pd.DataFrame(rows); pr=pd.concat(pred,ignore_index=True); e=pd.DataFrame(events); f=pd.DataFrame(fam); tr=pd.DataFrame(train); sr=pd.DataFrame(sensor_rows)
    assert len(m)==18 and len(pr)==137898 and len(e)==126 and len(f)==54 and len(tr)==18 and len(sr)==128 and len(audit)==2
    assert not pr.duplicated(CFG+KEY).any() and np.array_equal(pr.y_pred,(pr.y_score>pr.Limiar).astype(int))
    metrics=['F1','average_precision','MCC','FAR_pct','MAR_pct','Eventos_detectados','NAB_Standard']
    for k in metrics:
        m['Referencia__'+k]=m.Regime.map(base[k]); m['Delta__'+k]=m[k]-m['Referencia__'+k]
    imp=m.loc[m.Sensor_retirado.ne('Nenhum')].copy(); assert len(imp)==16
    for a,b in [('Perda_F1','F1'),('Perda_AP','average_precision'),('Perda_MCC','MCC'),('Perda_NAB','NAB_Standard')]: imp[a]=-imp['Delta__'+b]
    imp['Aumento_FAR_pp']=imp['Delta__FAR_pct']
    comp=['F1','average_precision','MCC','FAR_pct','NAB_Standard']
    for inter,tag in [('Indisponivel_mediana','Indisponivel'),('Congelado_primeira','Congelado')]:
        z=rob.loc[rob.Intervencao.eq(inter),['Modelo','Regime','Sensor']+comp].rename(columns={'Sensor':'Sensor_retirado',**{k:tag+'__'+k for k in comp}})
        imp=imp.merge(z,on=CFG,how='left',validate='one_to_one',indicator='_audit'); assert imp._audit.eq('both').all(); imp=imp.drop(columns='_audit')
    # Exportacao em pasta separada; nao duplicar modelos Keras no ZIP.
    dest=OUT/'consolidado'; dest.mkdir(exist_ok=True)
    tables={'metricas_ablacao':m,'impacto_ablacao':imp,'eventos_temporais':e,'metricas_familias':f,'previsoes_ablacao':pr,'diagnostico_treinamento':tr,'diagnostico_sensores':sr,'auditoria_reproducao':pd.DataFrame(audit),'historico_interno':pd.concat(h_in,ignore_index=True),'historico_final':pd.concat(h_fin,ignore_index=True)}
    paths=[]
    for name,df in tables.items():
        p=dest/f'{name}_{SUF}.csv'; df.to_csv(p,index=False); paths.append(p)
    p=dest/f'scores_treino_{SUF}.npz'; save_npz(p,**exp_scores); paths.append(p)
    for met in ['Perda_F1','Perda_AP','Perda_MCC','Aumento_FAR_pp','Perda_NAB']:
        mat=imp.pivot(index='Regime',columns='Sensor_retirado',values=met).reindex(index=REG,columns=S); a=mat.to_numpy(float); finite=a[np.isfinite(a)]; lim=max(np.abs(finite).max(),1e-6) if len(finite) else 1.
        fig,ax=plt.subplots(figsize=(14,4)); cmap=plt.get_cmap('RdBu_r').copy(); cmap.set_bad('lightgray'); im=ax.imshow(np.ma.masked_invalid(a),cmap=cmap,vmin=-lim,vmax=lim,aspect='auto'); ax.set_xticks(range(8),S,rotation=30,ha='right'); ax.set_yticks(range(2),REG)
        for i in range(2):
            for j in range(8): ax.text(j,i,f'{a[i,j]:.3f}' if np.isfinite(a[i,j]) else 'ND',ha='center',va='center',color='white' if np.isfinite(a[i,j]) and abs(a[i,j])>0.65*lim else 'black')
        ax.set_title('LSTM - Ablacao efetiva | '+met); fig.colorbar(im,ax=ax); fig.tight_layout(); p=dest/f'{met}_{SUF}.png'; fig.savefig(p,dpi=300,bbox_inches='tight'); plt.show(); plt.close(fig); paths.append(p)
    pol={'dataset':'SKAB V1','cenario':'B','etapa':'1.22.D.2','particao':'validation','modelos':[MODEL],'regimes':REG,'sensores_originais':S,'sensores_por_novo_modelo':7,'exclusao_efetiva':True,'janela_observacoes':60,'percentil':95,'novos_ajustes':16,'novas_configuracoes':16,'referencias':2,'configuracoes_totais':18,'previsoes_totais':137898,'avaliacoes_temporais_OK':int(m.Status_ADD_NAB.eq('OK').sum()),'erros_temporais':temporal_errors,'hashes_avaliador':hashes,'protocolo':protocol,'normalizacao_robusta_preservada':True,'normalizacao_interna_independente':False,'selecao_normal_assistida_por_rotulos_treino':True,'rotulos_validacao_usados_somente_na_avaliacao':True,'teste_utilizado':False,'persistencia_temporal':False,'limiar_recalibrado_no_treino':True,'score':'MSE medio dos sensores restantes e de toda a janela','sensores_finais_selecionados':False,'limitacoes':['Ablacao altera a dimensao e a funcao de erro','Treino e limiar reajustados; nao e falha operacional','Uma seed; diferencas numericas por hardware','Avaliacao exploratoria na validacao','Normalizacao herdada do treino completo inclusive monitoramento interno'],'registros_treinamento':[readj(pasta(r,s)/'resultado.json') for r,s in configs]}
    p=dest/f'politica_ablacao_{SUF}.json'; writej(p,pol); paths.append(p)
    assert len(paths)==17 and all(p.is_file() and p.stat().st_size>0 for p in paths)
    zip_path=Path('/content/Resultados_SKAB_1_22_D2_Ablacao_LSTM.zip')
    with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
        for p in paths: z.write(p,p.name)
    with zipfile.ZipFile(zip_path) as z: assert z.testzip() is None and len(z.namelist())==17
    print(m[CFG+['F1','average_precision','FAR_pct','MCC','Eventos_detectados','NAB_Standard']].round(5).to_string(index=False))
    print('ETAPA 1.22.D.2 -', 'CONCLUIDA' if not temporal_errors else 'TEMPORAL PARCIAL'); print('Novos modelos: 16 | Configuracoes: 18 | Previsoes:',len(pr)); print('ADD/NAB OK:',pol['avaliacoes_temporais_OK'],'/18 | Arquivos: 17'); print('Teste utilizado: NAO | ZIP:',zip_path); files.download(str(zip_path))

if len(concl)==16:
    consolidar()
else:
    print('LOTE CONCLUIDO. Resultados individuais salvos em:',OUT)
    print('Execute novamente a mesma celula para processar o proximo lote. ZIP final somente apos 16/16.')

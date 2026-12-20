"""SKAB V2 C2 2.12 - LSTM final, somente desenvolvimento normal.
Reutiliza janelas e scaler auditados em 2.11; nenhum acesso aos dados de teste.
"""
import argparse, hashlib, json, os, time, zipfile, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn

ZIP11='Resultados_SKAB_2_11_Ajuste_Final_Classicos.zip'
ZIP12='Resultados_SKAB_2_12_LSTM_Final.zip'
HASH11='30e23951f89a48df2eeb6177108c28822d3d74f9aa48bc30708e637188bc1414'
HASHCV='91960e24455ac8101117bc9ed33a365754dafddb58b51149889bd327fcb3b89f'
HASH_SPLIT='b7d124b8a042ff7ba6bc6bf16ffea5010f10ec722a5a8a376ce8f02aa5e7ebd6'
HASH_CV='ea440bad96b842b809c5d9dd88d4336899d9c81030fd1b464c4f5a5f6c45257c'
HASH_TRAIN='fcf81c5f6414de54a2032a9346f78858058488c965deb1aa8b91b982b6c671ff'
SENSORS=['Accelerometer1RMS','Accelerometer2RMS','Current','Pressure','Temperature','Thermocouple','Voltage','Volume Flow RateRMS']
P=dict(units=32,latent=16,learning_rate=.0005,epochs=40,batch_size=64)
ENV=dict(tf='2.21.0',keras='3.15.1',numpy='2.4.6',pandas='2.2.3',sklearn='1.6.1',device='CPU',gpu_names=[],determinismo=True)
KEY=['experiment','row_id']
SEED=42

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def dump(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')

def build_model(tf):
    k=tf.keras
    m=k.Sequential([k.layers.Input((60,8)),
        k.layers.LSTM(P['units'],return_sequences=True),
        k.layers.LSTM(P['latent']),k.layers.RepeatVector(60),
        k.layers.LSTM(P['latent'],return_sequences=True),
        k.layers.LSTM(P['units'],return_sequences=True),
        k.layers.TimeDistributed(k.layers.Dense(8))])
    m.compile(optimizer=k.optimizers.Adam(learning_rate=P['learning_rate']),loss='mse')
    return m

def errors(m,x):
    rec=m.predict(x,batch_size=128,verbose=0)
    if rec.shape!=x.shape or not np.isfinite(rec).all(): raise ValueError('Reconstrucao invalida')
    e=np.square(x.astype(np.float64)-rec.astype(np.float64))
    return e.mean(axis=(1,2)),e.mean(axis=1)

def load_inputs(v,check):
    inputs={}
    def pin(p,h):
        p=p.resolve()
        check(p.is_relative_to(v) and p.is_file(),'Entrada: '+str(p.relative_to(v)) if p.is_relative_to(v) else 'Caminho invalido')
        check(sha(p)==h,'SHA256: '+p.name)
        inputs[p]=h
        return p
    matches=[p for p in (v/'06_modelos_finais').rglob(ZIP11) if sha(p)==HASH11]
    check(len(matches)==1,'ZIP 2.11 auditado identificado sem ambiguidade')
    zp=pin(matches[0],HASH11); run=zp.parent
    with zipfile.ZipFile(zp) as z:
        check(z.testzip() is None,'CRC ZIP 2.11')
        inv=pd.read_csv(z.open('inventario_2_11.csv'))
        st=json.loads(z.read('status_2_11.json'))
        pol=json.loads(z.read('politica_2_11.json'))
        au=pd.read_csv(z.open('auditoria_2_11.csv'))
        check(inv.arquivo.is_unique and len(inv)==20,'Inventario 2.11')
        check(st['status']=='CLASSICOS_FINAIS_OK' and st['verificacoes_falha']==0 and len(au)==94 and au.resultado.eq('OK').all() and not st['teste_lido'] and not st['LSTM_ajustado'],'Status 2.11')
        for n in z.namelist():
            if n!='inventario_2_11.csv':
                check(hashlib.sha256(z.read(n)).hexdigest()==inv.set_index('arquivo').loc[n,'sha256'],'Hash interno '+n)
        check((run/'inventario_2_11.csv').read_bytes()==z.read('inventario_2_11.csv'),'Inventario no Drive igual ao auditado')
    for r in inv.itertuples(index=False):
        p=pin(run/r.arquivo,r.sha256)
        check(p.stat().st_size==r.bytes,'Tamanho: '+r.arquivo)
    cfg=pol['detectores']['LSTM']
    check(cfg['config']=='LSTM_02' and cfg['parametros']==P and cfg['quantil_referencia']==.95 and cfg['quantil_operacional_candidato']==.995,'Configuracao LSTM preservada')
    check(pol['sensores']==SENSORS and pol['janela']==60 and pol['stride_treino']==10 and pol['gap_maximo_s']==2 and not pol['teste_lido'],'Politica temporal preservada')
    check(pol['origem_2_10_sha256']==HASHCV and pol['split_sha256']==HASH_SPLIT and pol['cv_sha256']==HASH_CV and pol['train_sha256']==HASH_TRAIN,'Cadeia de origem')
    pin(Path(pol['origem_2_10']),HASHCV)
    proto=v/'00_protocolo_compartilhado_C1_C2'
    m=pd.read_csv(pin(proto/'SKAB_V2_B_split_manifest.csv',HASH_SPLIT))
    pin(proto/'SKAB_V2_internal_cv_manifest.csv',HASH_CV)
    dev=set(m[m.split=='train'].experiment); test=set(m[m.split=='test'].experiment)
    check(len(dev)==27 and len(test)==7 and not dev&test,'Particoes preservadas (apenas manifesto)')
    raw=pd.read_csv(pin(Path(pol['train_csv']),HASH_TRAIN))
    check(len(raw)==29466 and set(raw.experiment)==dev and set(raw.split)=={'train'} and not raw.duplicated(KEY).any(),'Dados de desenvolvimento')
    norm=pd.read_csv(run/'dados_ajuste/normais_normalizados.csv')
    check(len(norm)==19163 and not norm.duplicated(KEY).any() and set(norm.experiment)==dev,'Normais normalizados')
    rn=raw[raw.anomaly.eq(0)].set_index(KEY)
    nn=norm.set_index(KEY)
    check(len(rn)==len(nn) and rn.index.is_unique and set(rn.index)==set(nn.index),'Identidade de todas as observacoes normais')
    idx=pd.read_csv(run/'dados_ajuste/indice_janelas_treino.csv')
    with np.load(run/'dados_ajuste/janelas_treino.npz',allow_pickle=False) as f:
        X=f['X']; I=f['row_ids_origem']; ex=f['experimentos']
        check(X.shape==(1625,60,8) and X.dtype==np.float32 and np.isfinite(X).all() and f['sensores'].tolist()==SENSORS,'Dimensoes e sensores')
        check(len(idx)==1625 and not idx.duplicated(KEY).any() and set(ex)==dev and np.array_equal(ex,idx.experiment.to_numpy()) and np.array_equal(f['row_id'],idx.row_id) and np.array_equal(f['inicio'],idx.row_id_inicio) and np.array_equal(f['fim'],idx.row_id),'Alinhamento de indices')
        check(I.shape==(1625,60) and np.all(np.diff(I,axis=1)==1) and np.array_equal(I[:,0],idx.row_id_inicio) and np.array_equal(I[:,-1],idx.row_id),'Janelas consecutivas')
        check(f['historico_completo'].all() and not f['linhas_preenchidas'].any() and idx.historico_completo_60.eq(True).all() and idx.linhas_reais.eq(60).all() and idx.linhas_preenchidas.eq(0).all(),'Sem padding no ajuste')
    for e,g in idx.groupby('experiment'):
        pos=g.index.to_numpy(); ids=I[pos]; mi=pd.MultiIndex.from_arrays([np.repeat(e,ids.size),ids.ravel()],names=KEY)
        nr=rn.loc[mi]; nv=nn.loc[mi]
        ts=pd.to_datetime(nr.datetime).to_numpy().reshape(-1,60)
        gap=np.diff(ts,axis=1)/np.timedelta64(1,'s')
        check((nr.anomaly==0).all() and (gap>0).all() and (gap<=2).all() and (nr.segmento.to_numpy().reshape(-1,60)==g.segmento.to_numpy()[:,None]).all() and (nr.segmento_normal_treino.to_numpy().reshape(-1,60)==g.segmento_normal_treino.to_numpy()[:,None]).all() and np.allclose(nv[SENSORS].to_numpy(np.float32).reshape(-1,60,8),X[pos],rtol=1e-6,atol=1e-7),'Proveniencia normal e temporal: '+e)
    return X,idx,inputs,zp,cfg

def main(root):
    v=(root/'SKAB_V2_C2').resolve()
    if not (v/'06_modelos_finais').is_dir(): raise ValueError('Estrutura V2 nao encontrada')
    checks=[]
    def check(ok,msg):
        checks.append(dict(verificacao=msg,resultado='OK' if ok else 'FALHA'))
        if not ok: raise ValueError(msg)
    print('Auditando entradas 2.11...',flush=True)
    X,idx,inputs,zp,cfg=load_inputs(v,check)
    print('Janelas auditadas:',X.shape,flush=True)
    # Preserva CPU e versoes usadas na busca. Nenhum ajuste automatico do ambiente.
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    import tensorflow as tf
    tf.config.set_visible_devices([],'GPU')
    tf.config.experimental.enable_op_determinism()
    tf.keras.utils.set_random_seed(SEED)
    env=dict(tf=tf.__version__,keras=str(tf.keras.__version__),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,device='CPU',gpu_names=[],determinismo=True)
    print('Ambiente:',env,flush=True)
    check(env==ENV,'Ambiente diferente do CV; preserve as versoes, nao apague os resultados')
    out=v/'06_modelos_finais'/'2_12_final_v1';out.mkdir(exist_ok=True)
    lock=dict(zip_2_11_sha256=HASH11,config=P,seed=SEED,environment=env,script_sha256=sha(Path(__file__)))
    lp=out/'run_lock.json'
    if lp.exists(): check(json.loads(lp.read_text())==lock,'Run lock preservado')
    else: dump(lp,lock); check(True,'Run lock criado')
    ck=out/'ajuste_concluido'
    if ck.exists():
        c=json.loads((ck/'checkpoint.json').read_text())
        check(c['lock']==lock and all(sha(ck/n)==h for n,h in c['hashes'].items()) and set(c['hashes'])=={'LSTM.keras','curva_treinamento_2_12.csv'},'Checkpoint final integro')
        model=tf.keras.models.load_model(ck/'LSTM.keras')
        hist=pd.read_csv(ck/'curva_treinamento_2_12.csv')
        elapsed=c['tempo_ajuste_s']
        print('Treinamento anterior recuperado; sem novo fit.',flush=True)
    else:
        tmp=out/'ajuste_em_andamento'
        if tmp.exists():
            # Preserva tentativa incompleta para auditoria.
            import datetime
            tmp.rename(out/('tentativa_incompleta_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')))
        tmp.mkdir()
        tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(SEED)
        model=build_model(tf)
        check(model.count_params()==17032,'17032 parametros')
        print('Treinamento final: LSTM_02, 40 epocas, 1625 janelas normais',flush=True)
        t=time.monotonic()
        h=model.fit(X,X,epochs=P['epochs'],batch_size=P['batch_size'],shuffle=True,verbose=2,callbacks=[tf.keras.callbacks.TerminateOnNaN()])
        elapsed=time.monotonic()-t
        hist=pd.DataFrame({'epoca':np.arange(1,len(h.history['loss'])+1),'loss':h.history['loss']})
        check(len(hist)==40 and np.isfinite(hist.loss).all(),'40 epocas finitas')
        hist.to_csv(tmp/'curva_treinamento_2_12.csv',index=False)
        model.save(tmp/'LSTM.keras')
        dump(tmp/'checkpoint.json',dict(lock=lock,tempo_ajuste_s=elapsed,hashes={n:sha(tmp/n) for n in ['LSTM.keras','curva_treinamento_2_12.csv']}))
        tmp.rename(ck)
        print('Modelo e curva salvos no Drive.',flush=True)
    check(model.count_params()==17032 and len(hist)==40 and np.array_equal(hist.epoca,np.arange(1,41)) and np.isfinite(hist.loss).all(),'Arquitetura e historico finais')
    s,e=errors(model,X)
    loaded=tf.keras.models.load_model(ck/'LSTM.keras')
    s2,e2=errors(loaded,X)
    check(np.allclose(s,s2,rtol=1e-6,atol=1e-8) and np.allclose(e,e2,rtol=1e-6,atol=1e-8),'Reproducao apos serializacao')
    check(s.shape==(1625,) and e.shape==(1625,8) and np.isfinite(s).all() and np.all(s>=0) and np.allclose(s,e.mean(1)),'Escores e erros por sensor')
    (out/'modelos').mkdir(exist_ok=True);(out/'scores_treino').mkdir(exist_ok=True)
    shutil.copyfile(ck/'LSTM.keras',out/'modelos/LSTM.keras')
    hist.to_csv(out/'curva_treinamento_2_12.csv',index=False)
    d=idx[['experiment','row_id','datetime','family']].copy();d['y_score']=s
    d.to_csv(out/'scores_treino/LSTM_scores_normais.csv',index=False)
    for i,name in enumerate(SENSORS):d['MSE__'+name]=e[:,i]
    d.to_csv(out/'scores_treino/LSTM_erros_sensores_normais.csv',index=False)
    pd.DataFrame(dict(sensor=SENSORS,mse_medio=e.mean(0),mse_mediano=np.median(e,axis=0),mse_max=e.max(0))).to_csv(out/'erros_sensores_2_12.csv',index=False)
    pd.DataFrame([dict(modelo='LSTM',config='LSTM_02',n_ajuste=len(X),parametros=model.count_params(),epocas=40,loss_inicial=hist.loss.iloc[0],loss_final=hist.loss.iloc[-1],score_min=s.min(),score_medio=s.mean(),score_mediano=np.median(s),score_max=s.max(),tempo_ajuste_s=elapsed)]).to_csv(out/'resumo_modelo_2_12.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8,4));plt.plot(hist.epoca,hist.loss);plt.xlabel('Epoca');plt.ylabel('MSE de treinamento');plt.title('SKAB V2 - LSTM final');plt.grid(alpha=.25);plt.tight_layout();plt.savefig(out/'curva_treinamento_2_12.png',dpi=160);plt.close()
    for p,h in inputs.items():check(sha(p)==h,'Entrada preservada: '+p.name)
    dump(out/'politica_2_12.json',dict(etapa='2.12',config='LSTM_02',parametros=P,seed=SEED,sensores=SENSORS,janela=60,stride_treino=10,score='MSE da janela inteira',fit='somente janelas normais completas, 40 epocas fixas, sem early stopping',quantil_referencia=.95,quantil_operacional_candidato=.995,limiares_numericos='adiados para 2.13',teste_lido=False,teste_usado_para_ajuste=False,origem_2_11=str(zp),origem_2_11_sha256=HASH11,origem_2_10_sha256=HASHCV,split_sha256=HASH_SPLIT,cv_sha256=HASH_CV,ambiente=env,aprovacao_professor='pendente'))
    pd.DataFrame(checks).to_csv(out/'auditoria_2_12.csv',index=False)
    dump(out/'status_2_12.json',dict(status='LSTM_FINAL_OK',verificacoes_ok=len(checks),verificacoes_falha=0,n_janelas=len(X),epocas=40,parametros=model.count_params(),teste_lido=False,limiares_calibrados=False))
    reports=['auditoria_2_12.csv','politica_2_12.json','status_2_12.json','run_lock.json','curva_treinamento_2_12.csv','curva_treinamento_2_12.png','erros_sensores_2_12.csv','resumo_modelo_2_12.csv']
    files=reports+['modelos/LSTM.keras','scores_treino/LSTM_scores_normais.csv','scores_treino/LSTM_erros_sensores_normais.csv']
    pd.DataFrame([dict(arquivo=n,sha256=sha(out/n),bytes=(out/n).stat().st_size) for n in files]).to_csv(out/'inventario_2_12.csv',index=False)
    # Scores de treino sao pequenos; incluidos para auditoria e futura calibracao.
    with zipfile.ZipFile(out/(ZIP12+'.tmp'),'w',zipfile.ZIP_DEFLATED) as z:
        for n in reports+['inventario_2_12.csv','scores_treino/LSTM_scores_normais.csv','scores_treino/LSTM_erros_sensores_normais.csv']:z.write(out/n,n)
    (out/(ZIP12+'.tmp')).replace(out/ZIP12)
    print('Verificacoes aprovadas:',len(checks));print('Pacote:',out/ZIP12);print('RESULTADO: LSTM_FINAL_OK')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True,type=Path);a=ap.parse_args();main(a.root)

"""SKAB C2 V2 — 2.09: LSTM Autoencoder, busca em 3 folds auditados.
Fit somente em janelas normais; sem early stopping na validacao externa.
Retomada por ajuste concluido, sem ler sensores do teste, sem modificar V1.
"""
import argparse, datetime, hashlib, json, os, re, shutil, time, uuid, zipfile
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, precision_recall_curve, auc, confusion_matrix

SENSORS=['Accelerometer1RMS','Accelerometer2RMS','Current','Pressure','Temperature','Thermocouple','Voltage','Volume Flow RateRMS']
KEY=['experiment','row_id']
SEED=42
QUANTILES=[.90,.95,.97,.99,.995]
# Busca pequena, com epocas fixas: nenhuma observacao de validacao controla o fit.
GRID=[dict(units=u,latent=l,learning_rate=lr,epochs=40,batch_size=64) for (u,l),lr in product([(32,16),(64,32)],[.001,.0005])]
ZIP='Resultados_SKAB_2_09_LSTM.zip'
RUN_A='2_05_A_20261210T125305_896398Z'
RUN_B='2_05_B_20261210T131949_613461Z'
RUN_CV='2_04_20261210T123450_947965Z'
EXPECTED={'04_normalizacao_e_janelas/2_05_A_20261210T125305_896398Z/status_2_05_A.json': '5b3857906cffc3c54cd10b23d3ab2f2fff0bd9b30715b793ecffb54a7792eb83', '04_normalizacao_e_janelas/2_05_B_20261210T131949_613461Z/status_2_05_B.json': '1fef163c44a51fde89c41d8bba72b85e3ccac6ffe55c5a0b8b7b118975dd8d82', '03_validacao_cruzada/2_04_20261210T123450_947965Z/status_2_04.json': '79a5a463975b142cce9916a5ab3c321de0d7263a3b71f6042c2bf54932f60c22', '04_normalizacao_e_janelas/2_05_B_20261210T131949_613461Z/fontes_2_05_B.json': '24fd9cde603928a400e77189a951afb795ae4ebd62dc9ac56dc33647b6af8052', '04_normalizacao_e_janelas/2_05_A_20261210T125305_896398Z/fontes_2_05_A.json': '92994400f8de62df4926e608b5bebaf7e8315da785bac33a0d32d736eb4c365e', '00_protocolo_compartilhado_C1_C2/SKAB_V2_protocol_lock.json': 'db8632884fd31442a20a4931916c1484fdccf4b7961f0805a1e2dd35a3587da2', '00_protocolo_compartilhado_C1_C2/SKAB_V2_B_split_manifest.csv': 'b7d124b8a042ff7ba6bc6bf16ffea5010f10ec722a5a8a376ce8f02aa5e7ebd6', '00_protocolo_compartilhado_C1_C2/SKAB_V2_internal_cv_manifest.csv': 'ea440bad96b842b809c5d9dd88d4336899d9c81030fd1b464c4f5a5f6c45257c', '04_normalizacao_e_janelas/2_05_B_20261210T131949_613461Z/inventario_janelas_2_05_B.csv': 'fc39a5df9116d0e48a3966f896aeceed41dccb7858863d6a712c16192e302cd2', '03_validacao_cruzada/2_04_20261210T123450_947965Z/inventario_indices_2_04.csv': 'a510608a64bb6e6d6a482e8a58581a2de282c630168caac932b8c84a2b00c94d', '04_normalizacao_e_janelas/2_05_B_20261210T131949_613461Z/janelas/fold_1/indice_janelas_treino.csv': 'c8f75341ff38ce76bc0baed822a2bf4b806921a75facf4525ef103ea3698fa3c', '04_normalizacao_e_janelas/2_05_B_20261210T131949_613461Z/janelas/fold_1/indice_janelas_validacao_integral.csv': '0fd1814b26f17da5ee572d820d1de191a1c20496f77edd46ef253821a9563256', '04_normalizacao_e_janelas/2_05_B_20261210T131949_613461Z/janelas/fold_1/rotulos_validacao.csv': '351c9f34c97397e3828afd48096a6bbb7cb62bbdfdc2c702c8cc6e7f02f941c7', '03_validacao_cruzada/2_04_20261210T123450_947965Z/indices/fold_1_ajuste_normal.csv': 'd735944bc7b8f4c81cc4b1056633c1fc840d4e5231cfbdb531169aa42b9a50f7', '03_validacao_cruzada/2_04_20261210T123450_947965Z/indices/fold_1_validacao_integral.csv': '73a60cb6d23fa0321f14dd455d5549118a538bb25b3ba9c26b41a1621b86d296', '03_validacao_cruzada/2_04_20261210T123450_947965Z/indices/fold_1_rotulos_validacao.csv': '351c9f34c97397e3828afd48096a6bbb7cb62bbdfdc2c702c8cc6e7f02f941c7', '04_normalizacao_e_janelas/2_05_B_20261210T131949_613461Z/janelas/fold_1/janelas_treino.npz': '361b4b1ed726a3b091a7edd0ebb6b085774c0c39edc5cd4bd5e5d0e375516d89', '04_normalizacao_e_janelas/2_05_B_20261210T131949_613461Z/janelas/fold_1/janelas_validacao_integral.npz': '16406b4db6590326ac1ff3eea3dbb68cf21336995002d0d6aefefc8a395bf2e9', '04_normalizacao_e_janelas/2_05_B_20261210T131949_613461Z/janelas/fold_2/indice_janelas_treino.csv': '105a41000303b1b024275105e4e6b8df4eba23ae4082bedb406c506932c7cb20', '04_normalizacao_e_janelas/2_05_B_20261210T131949_613461Z/janelas/fold_2/indice_janelas_validacao_integral.csv': '33630a925fd25c600e638eb2cf10d6bd25d237f07839923347aeb4c54d0678cd', '04_normalizacao_e_janelas/2_05_B_20261210T131949_613461Z/janelas/fold_2/rotulos_validacao.csv': '95fbe47c2eab413626958547f740ed7935dc1af350cbf5110dc3d95cf3c18e57', '03_validacao_cruzada/2_04_20261210T123450_947965Z/indices/fold_2_ajuste_normal.csv': '778ffbe8a6f008d3b9c4db73d4ebd0f387606e213881dc0a29a64913e57fd3c7', '03_validacao_cruzada/2_04_20261210T123450_947965Z/indices/fold_2_validacao_integral.csv': '0b56d1db859f2b61366341bcb1dc09fdc2044cd9f2cda785c55f06cbcb18c32e', '03_validacao_cruzada/2_04_20261210T123450_947965Z/indices/fold_2_rotulos_validacao.csv': '95fbe47c2eab413626958547f740ed7935dc1af350cbf5110dc3d95cf3c18e57', '04_normalizacao_e_janelas/2_05_B_20261210T131949_613461Z/janelas/fold_2/janelas_treino.npz': '38313e02de71ee4554cda45259d2f0a5b496db28087c68e64318662b46c3b250', '04_normalizacao_e_janelas/2_05_B_20261210T131949_613461Z/janelas/fold_2/janelas_validacao_integral.npz': '6155d282ab7bc0a4df6b0e7f9f93e10efdaaa6f4cd12920d0417005ee4bd3e9f', '04_normalizacao_e_janelas/2_05_B_20261210T131949_613461Z/janelas/fold_3/indice_janelas_treino.csv': '28c37a46ec8e212fe898ff4705a288ef87a9d0863c2508d635a145d18e343fae', '04_normalizacao_e_janelas/2_05_B_20261210T131949_613461Z/janelas/fold_3/indice_janelas_validacao_integral.csv': '751353b9efa65f43efefcb427e8128617ceb61d2e036375a28201bbac6f109c4', '04_normalizacao_e_janelas/2_05_B_20261210T131949_613461Z/janelas/fold_3/rotulos_validacao.csv': '626625bdbe7b0811b4b97b207124281ccd7ad4022a70b1f23b0488e9e6c24208', '03_validacao_cruzada/2_04_20261210T123450_947965Z/indices/fold_3_ajuste_normal.csv': 'ca67e9b3377347262025bb754e2df1d0c6d1ad9913c32d362d587d4cf5d5b66b', '03_validacao_cruzada/2_04_20261210T123450_947965Z/indices/fold_3_validacao_integral.csv': '66f265359197dcc53f32c70c5d8b7024652295e027b8016cf2e3490deee53572', '03_validacao_cruzada/2_04_20261210T123450_947965Z/indices/fold_3_rotulos_validacao.csv': '626625bdbe7b0811b4b97b207124281ccd7ad4022a70b1f23b0488e9e6c24208', '04_normalizacao_e_janelas/2_05_B_20261210T131949_613461Z/janelas/fold_3/janelas_treino.npz': 'e8a76dd5c0a49754b83278db239344d73ec090ccb1afbdba3d8332a3197b07eb', '04_normalizacao_e_janelas/2_05_B_20261210T131949_613461Z/janelas/fold_3/janelas_validacao_integral.npz': 'c3a8ea937a6882061759e395824d4daa5221de7ffe833cff7b363087f7df1e68', '03_validacao_cruzada/2_04_20261210T123450_947965Z/indices/oof_rotulos_2_04.csv': 'fc9e4614cbebd7adf0a5607ffa73161430a28e53f67ce6a066f33d8d9e0106e6'}
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def dump(p,obj): p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
def percentile(ref,s): return np.searchsorted(np.sort(ref),s,side='right')/len(ref)
def metrics(y,s,alarm):
    tn,fp,fn,tp=confusion_matrix(y,alarm,labels=[0,1]).ravel()
    p,r,_=precision_recall_curve(y,s)
    return dict(AP=float(average_precision_score(y,s)),AUC_PR_trapezoidal=float(auc(r,p)),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp),FPR=float(fp/(fp+tn)),recall=float(tp/(tp+fn)),precision=float(tp/(tp+fp)) if tp+fp else 0.,F1=float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0.)

def build_model(tf,p):
    k=tf.keras
    model=k.Sequential([
        k.layers.Input((60,8)),
        k.layers.LSTM(p['units'],return_sequences=True),
        k.layers.LSTM(p['latent']),
        k.layers.RepeatVector(60),
        k.layers.LSTM(p['latent'],return_sequences=True),
        k.layers.LSTM(p['units'],return_sequences=True),
        k.layers.TimeDistributed(k.layers.Dense(8))])
    model.compile(optimizer=k.optimizers.Adam(learning_rate=p['learning_rate']),loss='mse')
    return model

def errors(model,x):
    rec=model.predict(x,batch_size=128,verbose=0)
    if rec.shape!=x.shape or not np.isfinite(rec).all(): raise ValueError('Reconstrucao invalida')
    e=np.square(x.astype(np.float64)-rec.astype(np.float64))
    return e.mean(axis=(1,2)),e.mean(axis=1)

def load_inputs(v2,checks):
    norm=v2/'04_normalizacao_e_janelas'; ar=norm/RUN_A; br=norm/RUN_B; cr=v2/'03_validacao_cruzada'/RUN_CV; proto=v2/'00_protocolo_compartilhado_C1_C2'
    inputs={}; data={}
    def check(ok,msg):
        checks.append(dict(verificacao=msg,resultado='OK' if ok else 'FALHA'))
        if not ok: raise ValueError(msg)
    def pin(p,expected=None):
        rel=str(p.relative_to(v2)); check(p.is_file() and p.resolve()==p and p.is_relative_to(v2),'Arquivo: '+rel)
        h=sha(p); check(rel in EXPECTED and h==EXPECTED[rel] and (expected is None or h==expected),'SHA256 auditado 2.08: '+rel); inputs[p]=h; return p
    def listed(run,inventory,rel):
        r=inventory[inventory.arquivo==rel]; check(len(r)==1,'Inventario: '+rel); return pin(run/rel,r.iloc[0].sha256)
    def samekeys(x,y): return x[KEY].reset_index(drop=True).equals(y[KEY].reset_index(drop=True))
    if not all(p.is_dir() and p.resolve()==p for p in (v2,ar,br,cr,proto)): raise ValueError('Runs auditados ausentes ou caminho invalido.')
    for run,file,expected in [(ar,'status_2_05_A.json','NORMALIZACAO_FOLDS_OK'),(br,'status_2_05_B.json','JANELAS_FOLDS_OK'),(cr,'status_2_04.json','FOLDS_COMPARTILHADOS_OK')]:
        st=json.loads(pin(run/file).read_text()); check(st['status']==expected and st['verificacoes_falha']==0 and not st['teste_usado_para_ajuste'],expected)
    bsrc=json.loads(pin(br/'fontes_2_05_B.json').read_text()); asrc=json.loads(pin(ar/'fontes_2_05_A.json').read_text()); lock=json.loads(pin(proto/'SKAB_V2_protocol_lock.json').read_text())
    check(Path(bsrc['etapa_2_05_A'])==ar and Path(bsrc['etapa_2_04'])==cr and Path(asrc['etapa_2_04'])==cr,'Cadeia de runs auditados')
    check(bsrc['split_sha256']==asrc['split_sha256']==lock['split_manifest_sha256'] and bsrc['cv_sha256']==asrc['cv_sha256']==lock['cv_manifest_sha256'],'Hashes compartilhados')
    m=pd.read_csv(pin(proto/'SKAB_V2_B_split_manifest.csv',lock['split_manifest_sha256'])); cv=pd.read_csv(pin(proto/'SKAB_V2_internal_cv_manifest.csv',lock['cv_manifest_sha256']))
    dev=set(m[m.split=='train'].experiment); test=set(m[m.split=='test'].experiment)
    check(len(m)==34 and m.experiment.is_unique and len(dev)==27 and len(test)==7 and not dev&test,'Particao principal')
    check(len(cv)==81 and not cv.duplicated(['fold','experiment']).any() and set(cv.fold)=={1,2,3} and set(cv.experiment)==dev,'CV intacta')
    ni=pd.read_csv(pin(br/'inventario_janelas_2_05_B.csv','fc39a5df9116d0e48a3966f896aeceed41dccb7858863d6a712c16192e302cd2')); ci=pd.read_csv(pin(cr/'inventario_indices_2_04.csv'))
    check(ni.arquivo.is_unique and ci.arquivo.is_unique,'Inventarios unicos')
    sources=dict(run_normalizacao=str(ar),run_janelas=str(br),run_folds=str(cr),split_sha256=lock['split_manifest_sha256'],cv_sha256=lock['cv_manifest_sha256'],sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__)
    all_keys=[]
    for f,nt,nv,nn,inc in [(1,1086,9908,6327,708),(2,1076,9702,6364,531),(3,1088,9856,6472,838)]:
        tr=set(cv[(cv.fold==f)&(cv.cv_split=='train')].experiment); va=set(cv[(cv.fold==f)&(cv.cv_split=='validation')].experiment)
        check(len(tr)==18 and len(va)==9 and not tr&va and tr|va==dev,f'Fold {f}: grupos')
        def get(name): return listed(br,ni,f'janelas/fold_{f}/'+name)
        t=pd.read_csv(get('indice_janelas_treino.csv')); v=pd.read_csv(get('indice_janelas_validacao_integral.csv')); r=pd.read_csv(get('rotulos_validacao.csv'))
        ti=pd.read_csv(listed(cr,ci,f'indices/fold_{f}_ajuste_normal.csv')); vi=pd.read_csv(listed(cr,ci,f'indices/fold_{f}_validacao_integral.csv')); ri=pd.read_csv(listed(cr,ci,f'indices/fold_{f}_rotulos_validacao.csv'))
        for d in (t,v,r,ti,vi,ri): check(not d.duplicated(KEY).any(),f'Fold {f}: chaves unicas')
        check(len(t)==nt and len(v)==nv and set(t.experiment)<=tr and set(v.experiment)==va and samekeys(v,vi) and samekeys(v,r) and samekeys(r,ri),f'Fold {f}: indices alinhados')
        check(set(r.fold)=={f} and r.anomaly.isin([0,1]).all() and r.changepoint.isin([0,1]).all() and r.anomaly.eq(0).sum()==nn and r[['anomaly','changepoint']].equals(ri[['anomaly','changepoint']]),f'Fold {f}: rotulos alinhados')
        def read_windows(role,df,n):
            with np.load(get('janelas_'+role+'.npz'),allow_pickle=False) as z:
                X=z['X']; ids=z['row_ids_origem']; pads=z['linhas_preenchidas']; full=z['historico_completo']
                check(X.shape==(n,60,8) and X.dtype==np.float32 and np.isfinite(X).all() and z['sensores'].tolist()==SENSORS,f'Fold {f}: {role} dimensoes e sensores')
                check(np.array_equal(z['experimentos'],df.experiment.to_numpy()) and np.array_equal(z['row_id'],df.row_id) and np.array_equal(z['inicio'],df.row_id_inicio) and np.array_equal(z['fim'],df.row_id),f'Fold {f}: {role} identificadores')
                check(ids.shape==(n,60) and np.array_equal(pads,df.linhas_preenchidas) and np.array_equal(full,df.historico_completo_60) and np.array_equal(full,pads==0) and np.all((pads>=0)&(pads<=59)),f'Fold {f}: {role} historico')
                expected=np.maximum(np.arange(60)[None,:]-pads[:,None],0)+df.row_id_inicio.to_numpy()[:,None]
                check(np.array_equal(ids,expected) and np.array_equal(ids[:,-1],df.row_id),f'Fold {f}: {role} causalidade')
                if role=='treino':
                    check(np.all(pads==0),f'Fold {f}: treino sem padding')
                    lookup=ti.set_index(KEY).segmento_normal_treino
                    for e,ix in df.groupby('experiment').groups.items():
                        ix=np.asarray(ix); flat=ids[ix].ravel(); ns=lookup.loc[e].reindex(flat).to_numpy().reshape(-1,60)
                        check(pd.notna(ns).all() and np.all(ns==ns[:,-1:]) and np.array_equal(ns[:,-1],df.iloc[ix].segmento_normal_treino),f'Fold {f}: {e} treino integralmente normal')
                else:
                    check(int((~full).sum())==inc,f'Fold {f}: cobertura integral')
                return X
        x=read_windows('treino',t,nt); zv=read_windows('validacao_integral',v,nv)
        meta=v[KEY+['datetime','family','segmento','historico_completo_60','linhas_preenchidas']].copy(); meta['fold']=f
        data[f]=(x,zv,r.anomaly.to_numpy(int),r.changepoint.to_numpy(int),meta,t[KEY].copy()); all_keys.append(meta[KEY])
    oo=pd.concat(all_keys,ignore_index=True).sort_values(KEY).reset_index(drop=True); oi=pd.read_csv(listed(cr,ci,'indices/oof_rotulos_2_04.csv')).sort_values(KEY).reset_index(drop=True)
    check(len(oo)==29466 and not oo.duplicated(KEY).any() and samekeys(oo,oi),'OOF 100%')
    check(len(inputs)==len(EXPECTED),'Todas as entradas da auditoria 2.08 foram conferidas')
    return data,oi,inputs,sources


def run_fit(tf,p,f,x,z,y,folder):
    # Uma pasta temporaria por ajuste: somente ajustes completos sao reutilizados.
    tmp=folder.parent/(folder.name+'.tmp_'+uuid.uuid4().hex); tmp.mkdir()
    start=time.perf_counter()
    tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(SEED+f)
    model=build_model(tf,p)
    hist=model.fit(x,x,epochs=p['epochs'],batch_size=p['batch_size'],shuffle=True,verbose=2,callbacks=[tf.keras.callbacks.TerminateOnNaN()])
    losses=np.asarray(hist.history['loss'])
    if len(losses)!=p['epochs'] or not np.isfinite(losses).all(): raise ValueError('Treinamento incompleto ou perda nao finita')
    st,_=errors(model,x); sv,es=errors(model,z)
    if not np.isfinite(st).all() or not np.isfinite(sv).all() or np.ptp(st)<=0: raise ValueError('Escores invalidos')
    model.save(tmp/'model.keras')
    restored=tf.keras.models.load_model(tmp/'model.keras',compile=False)
    rs,_=errors(restored,z[:128])
    if not np.allclose(rs,sv[:128],rtol=1e-5,atol=1e-7): raise ValueError('Modelo serializado nao reproduz escores')
    np.savez_compressed(tmp/'scores.npz',train=st,val=sv,sensor=es)
    pd.DataFrame({'epoch':np.arange(1,len(losses)+1),'loss':losses}).to_csv(tmp/'history.csv',index=False)
    meta=dict(fold=f,params=p,seed=SEED+f,n_train=len(x),n_val=len(z),n_params=model.count_params(),tempo_s=time.perf_counter()-start,files={n:sha(tmp/n) for n in ('model.keras','scores.npz','history.csv')})
    dump(tmp/'complete.json',meta)
    tmp.rename(folder)
    return meta


def read_fit(folder,p,f,nt,nv):
    m=json.loads((folder/'complete.json').read_text())
    if m['params']!=p or m['fold']!=f or m['seed']!=SEED+f or m['n_train']!=nt or m['n_val']!=nv: raise ValueError('Checkpoint incompativel: '+str(folder))
    if set(m['files'])!={'model.keras','scores.npz','history.csv'} or any(sha(folder/n)!=h for n,h in m['files'].items()): raise ValueError('Checkpoint alterado: '+str(folder))
    with np.load(folder/'scores.npz',allow_pickle=False) as file:
        st,sv,es=file['train'],file['val'],file['sensor']
    if st.shape!=(nt,) or sv.shape!=(nv,) or es.shape!=(nv,8) or not all(np.isfinite(a).all() for a in (st,sv,es)) or np.ptp(st)<=0 or not np.allclose(es.mean(1),sv): raise ValueError('Escores invalidos no checkpoint')
    return m,st,sv,es


def summaries(data,oi,results,out,checks):
    rows=[]; rank=[]
    for i,p in enumerate(GRID,1):
        cid=f'LSTM_{i:02d}'
        for f,(_,_,y,_,_,_) in data.items():
            m,st,sv,es=results[(cid,f)]; q=float(np.quantile(st,.95)); rate=float((sv[y==0]>q).mean())
            rows.append(dict(config=cid,fold=f,**p,n_params=m['n_params'],limiar_P95=q,FPR_normal_validacao=rate,desvio_alvo_P95=abs(rate-.05),taxa_treino=float((st>q).mean()),tempo_s=m['tempo_s']))
        rr=rows[-3:]; dev=[r['desvio_alvo_P95'] for r in rr]
        rank.append(dict(config=cid,**p,MAE_FPR_alvo=float(np.mean(dev)),pior_desvio=float(max(dev)),FPR_media=float(np.mean([r['FPR_normal_validacao'] for r in rr])),n_params=rr[0]['n_params']))
    rank.sort(key=lambda r:(r['MAE_FPR_alvo'],r['pior_desvio'],r['n_params'],r['config']))
    for i,r in enumerate(rank,1): r['rank']=i
    pd.DataFrame(rows).to_csv(out/'busca_folds_2_09.csv',index=False); pd.DataFrame(rank).to_csv(out/'ranking_configuracoes_2_09.csv',index=False)
    winner=rank[0]; cid=winner['config']; params={k:winner[k] for k in GRID[0]}
    dump(out/'selecao_congelada_2_09.json',dict(config=cid,parametros=params,quantil=.95,criterio='MAE FPR normal P95, pior desvio, numero de parametros, ID',rotulos='normais identificados na validacao, nenhuma anomalia participa do fit ou da selecao',teste_usado=False,modelo_final=False))
    evals=[]; sensitivity=[]; frames=[]; sensors=[]; history=[]
    for (cfg,f),(m,st,sv,es) in results.items():
        h=pd.read_csv(out/'ajustes'/f'{cfg}_fold_{f}'/'history.csv'); history.append(h.assign(config=cfg,fold=f))
    pd.concat(history,ignore_index=True).to_csv(out/'curvas_treinamento_2_09.csv',index=False)
    for f,(_,_,y,cp,meta,tk) in data.items():
        m,st,sv,es=results[(cid,f)]; q=float(np.quantile(st,.95))
        frames.append(meta.assign(y_true=y,changepoint=cp,y_score=sv,score_percentil_treino=percentile(st,sv),limiar=q,y_pred=(sv>q).astype(int)))
        evals.append(dict(escopo=f'fold_{f}',tipo_score='bruto',n=len(y),**metrics(y,sv,sv>q)))
        for quant in QUANTILES:
            lim=float(np.quantile(st,quant)); sensitivity.append(dict(fold=f,quantil=quant,limiar=lim,**metrics(y,sv,sv>lim)))
        for j,name in enumerate(SENSORS):
            for label in (0,1):
                mask=y==label; sensors.append(dict(fold=f,sensor=name,y_true=label,n=int(mask.sum()),MSE_medio=float(es[mask,j].mean())))
        tk.assign(y_score=st,fold=f).to_csv(out/f'escores_treino_fold_{f}_2_09.csv',index=False)
        # Contribuicoes por observacao mantidas no Drive para futura interpretabilidade.
        sf=meta[KEY].copy(); sf['fold']=f
        for j,name in enumerate(SENSORS): sf[name]=es[:,j]
        sd=out/'contribuicoes'; sd.mkdir(exist_ok=True); sf.to_csv(sd/f'erros_sensores_fold_{f}.csv',index=False)
    oof=pd.concat(frames,ignore_index=True).sort_values(KEY).reset_index(drop=True)
    if not (len(oof)==29466 and not oof.duplicated(KEY).any() and oof[KEY].equals(oi[KEY]) and np.array_equal(oof.y_true,oi.anomaly) and np.array_equal(oof.changepoint,oi.changepoint) and np.array_equal(oof.fold,oi.fold)):
        raise ValueError('OOF desalinhado')
    checks.append(dict(verificacao='OOF 29466, chaves, rotulos e folds alinhados',resultado='OK'))
    evals.append(dict(escopo='OOF',tipo_score='percentil_empirico_treino',n=len(oof),**metrics(oof.y_true,oof.score_percentil_treino,oof.y_pred)))
    oof.to_csv(out/'previsoes_OOF_LSTM_2_09.csv',index=False)
    pd.DataFrame(evals).to_csv(out/'metricas_validacao_2_09.csv',index=False); pd.DataFrame(sensitivity).to_csv(out/'sensibilidade_limiar_2_09.csv',index=False); pd.DataFrame(sensors).to_csv(out/'erros_sensores_2_09.csv',index=False)
    strat=[]
    for col in ['family','historico_completo_60']:
        for key,g in oof.groupby(col):
            strat.append(dict(estrato=col,grupo=str(key),n=len(g),**metrics(g.y_true,g.score_percentil_treino,g.y_pred)))
    pd.DataFrame(strat).to_csv(out/'metricas_estratificadas_2_09.csv',index=False)
    return cid


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=Path('/content/drive/MyDrive/Processamento_IA_Trabalho_C2')); ap.add_argument('--max-new-fits',type=int,default=3); ap.add_argument('--run-id',default='cv_v1'); a=ap.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',a.run_id) or not 1<=a.max_new_fits<=12: raise ValueError('Argumentos invalidos')
    v2=a.root.resolve()/'SKAB_V2_C2'; base=v2/'05_otimizacao_hiperparametros'
    if not base.is_dir() or base.resolve()!=base: raise ValueError('Estrutura V2 ausente')
    out=base/('2_09_'+a.run_id); out.mkdir(exist_ok=True); assert out.resolve()==out
    folder=out/'ajustes'; folder.mkdir(exist_ok=True); checks=[]; results={}; selected=None
    try:
        print('Auditando entradas da etapa 2.05.B...',flush=True)
        data,oi,inputs,sources=load_inputs(v2,checks)
        # TensorFlow so e importado apos auditoria das entradas.
        os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
        import tensorflow as tf
        tf.config.threading.set_intra_op_parallelism_threads(4); tf.config.threading.set_inter_op_parallelism_threads(2)
        gpus=tf.config.list_physical_devices('GPU')
        for gpu in gpus: tf.config.experimental.set_memory_growth(gpu,True)
        tf.config.experimental.enable_op_determinism(); tf.keras.utils.set_random_seed(SEED)
        env=dict(tf=tf.__version__,keras=str(tf.keras.__version__),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,device='GPU' if gpus else 'CPU',gpu_names=[tf.config.experimental.get_device_details(g).get('device_name',g.name) for g in gpus],determinismo=True)
        signature=dict(script_sha256=sha(Path(__file__).resolve()),grid=GRID,seed=SEED,environment=env,inputs={str(p.relative_to(v2)):h for p,h in inputs.items()})
        lock=out/'run_lock.json'
        if lock.exists():
            if json.loads(lock.read_text())!=signature: raise ValueError('Ambiente, codigo ou entradas mudaram; retome no mesmo ambiente ou use --run-id novo (sem misturar resultados).')
        else: dump(lock,signature)
        print('Ambiente:',env,flush=True)
        dump(out/'fontes_2_09.json',dict(**sources,**{'environment':env}))
        pd.DataFrame([dict(arquivo=str(p.relative_to(v2)),sha256=h) for p,h in inputs.items()]).to_csv(out/'inventario_entradas_2_09.csv',index=False)
        dump(out/'politica_2_09.json',dict(grid=GRID,sensores=SENSORS,janela=60,score='MSE de toda a janela, incluindo padding na validacao',quantis=QUANTILES,alarme='score > quantil treino normal',criterio='MAE FPR normal P95, pior desvio, numero de parametros, ID',fit='janelas normais completas apenas; epocas fixas, sem early stopping',limitacoes='selecao usa rotulos de normais; limiares in-sample; percentis empiricos podem saturar; padding pode afetar MSE; OOF apos selecao nao independente; busca limitada a 40 epocas e duas arquiteturas',teste='nao lido',modelo_final=False,aprovacao_professor='PENDENTE_CONFORME_2_01'))
        new=0
        for i,p in enumerate(GRID,1):
            cid=f'LSTM_{i:02d}'
            for f,(x,z,y,cp,meta,tk) in data.items():
                dest=folder/f'{cid}_fold_{f}'
                if not dest.exists():
                    if new>=a.max_new_fits: continue
                    print(f'Configuracao {i}/4, fold {f}/3: {p}',flush=True)
                    run_fit(tf,p,f,x,z,y,dest); new+=1
                results[(cid,f)]=read_fit(dest,p,f,len(x),len(z))
                checks.append(dict(verificacao=f'{cid} fold {f}: checkpoint, hashes e escores validos',resultado='OK'))
                print(f'Ajuste confirmado: {cid} fold {f} ({len(results)}/12 nesta leitura)',flush=True)
        if not all(sha(p)==h for p,h in inputs.items()): raise ValueError('Entradas alteradas durante execucao')
        checks.append(dict(verificacao='Entradas preservadas',resultado='OK'))
        if len(results)==12:
            selected=summaries(data,oi,results,out,checks)
            status='LSTM_CV_OK'
        else: status='LSTM_CV_PARCIAL'
        pd.DataFrame(checks).to_csv(out/'auditoria_2_09.csv',index=False)
        dump(out/'status_2_09.json',dict(etapa='2.09',status=status,ajustes_concluidos=len(results),ajustes_planejados=12,selecionado=selected,verificacoes_ok=sum(c['resultado']=='OK' for c in checks),verificacoes_falha=0,teste_usado_para_ajuste=False,modelo_final=False))
        if status=='LSTM_CV_OK':
            inv=[]
            for p in sorted(out.rglob('*')):
                if p.is_file() and '.tmp_' not in str(p.relative_to(out)) and p.name not in [ZIP,'inventario_2_09.csv'] and not p.name.endswith('.tmp'):
                    inv.append(dict(arquivo=str(p.relative_to(out)),sha256=sha(p)))
            pd.DataFrame(inv).to_csv(out/'inventario_2_09.csv',index=False)
            tmp=out/(ZIP+'.tmp')
            with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as zz:
                for p in sorted(out.iterdir()):
                    if p.is_file() and p.suffix in {'.csv','.json'}: zz.write(p,p.name)
            tmp.replace(out/ZIP)
            print('Pacote:',out/ZIP,flush=True)
        print(f'Ajustes concluidos: {len(results)}/12',flush=True); print('RESULTADO:',status,flush=True)
        if status=='LSTM_CV_PARCIAL': print('Execute novamente a mesma celula para continuar; os ajustes completos serao reutilizados.',flush=True)
    except Exception as e:
        checks.append(dict(verificacao=f'{type(e).__name__}: {e}',resultado='FALHA'))
        pd.DataFrame(checks).to_csv(out/'auditoria_2_09_falha.csv',index=False)
        dump(out/'status_2_09_falha.json',dict(status='LSTM_CV_COM_FALHAS',erro=str(e),ajustes_confirmados=len(results)))
        print('FALHA:',type(e).__name__,e,flush=True); raise

if __name__=='__main__': main()

"""C2 SKAB V2, etapa 2.11. Ajuste final classico, sem ler o teste.
Utiliza o ZIP 2.10 efetivamente auditado e os dados temporais de treino da 2.03.
"""
import argparse, hashlib, json, zipfile, datetime, time, io
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.svm import OneClassSVM

SENSORS=['Accelerometer1RMS','Accelerometer2RMS','Current','Pressure','Temperature','Thermocouple','Voltage','Volume Flow RateRMS']
FEATURES=[f'{s}__{f}' for s in SENSORS for f in ['media','mediana','desvio_padrao','ultimo_valor','diferenca_fim_inicio','variacao_media_absoluta']]
ZIP='Resultados_SKAB_2_11_Ajuste_Final_Classicos.zip'
HASH_CV='91960e24455ac8101117bc9ed33a365754dafddb58b51149889bd327fcb3b89f'
HASH_TRAIN='fcf81c5f6414de54a2032a9346f78858058488c965deb1aa8b91b982b6c671ff'
HASH_SPLIT='b7d124b8a042ff7ba6bc6bf16ffea5010f10ec722a5a8a376ce8f02aa5e7ebd6'
HASH_CVM='ea440bad96b842b809c5d9dd88d4336899d9c81030fd1b464c4f5a5f6c45257c'
EXPECTED={'IF':('IF_08',dict(n_estimators=200,max_samples=128,max_features=1.0),.97),'T2':('PCA_T2_k2',{'k':2},.95),'SPE':('PCA_SPE_k1',{'k':1},.97),'OCSVM':('OCSVM_11',dict(nu=.1,gamma=.005),.995),'LSTM':('LSTM_02',dict(units=32,latent=16,learning_rate=.0005,epochs=40,batch_size=64),.995)}

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def dump(p,x): p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
def features(X):
    X=np.asarray(X,dtype=np.float64)
    return np.stack([X.mean(1),np.median(X,axis=1),X.std(1),X[:,-1,:],X[:,-1,:]-X[:,0,:],np.abs(np.diff(X,axis=1)).mean(1)],axis=2).reshape(len(X),48)
def windows(d):
    xs=[]; ids=[]; rows=[]
    for (e,ns),g in d.groupby(['experiment','segmento_normal_treino'],sort=False):
        v=g[SENSORS].to_numpy(np.float32); ri=g.row_id.to_numpy(np.int64)
        assert g.anomaly.eq(0).all() and g.segmento.nunique()==1 and np.all(np.diff(ri)==1), f'Segmento normal invalido {e}/{ns}'
        for i in range(0,len(g)-59,10):
            xs.append(v[i:i+60]); ids.append(ri[i:i+60]); rows.append(dict(experiment=e,segmento_normal_treino=int(ns),segmento=int(g.segmento.iloc[0]),row_id_inicio=int(ri[i]),row_id=int(ri[i+59]),datetime=g.datetime.iloc[i+59],datetime_inicio=g.datetime.iloc[i],family=g.family.iloc[0],historico_completo_60=True,linhas_reais=60,linhas_preenchidas=0,duracao_historico_s=float((g.datetime.iloc[i+59]-g.datetime.iloc[i]).total_seconds())))
    return np.asarray(xs,dtype=np.float32).reshape(-1,60,8),np.asarray(ids,dtype=np.int64).reshape(-1,60),pd.DataFrame(rows)
def score(name,m,x):
    if name in ('IF','OCSVM'): return -m.score_samples(x)
    t=m.transform(x)
    if name=='T2':
        lam=m.explained_variance_
        if np.any(lam<=np.finfo(float).eps*max(lam)*8): raise ValueError('Autovalor numericamente nulo')
        return np.sum(t*t/lam,axis=1)
    r=x-m.inverse_transform(t);return np.sum(r*r,axis=1)
def fit_models(x,f,params,jobs):
    for name in ['IF','T2','SPE','OCSVM']:
        p=params[name]['parametros']; t=time.monotonic()
        if name=='IF': m=IsolationForest(**p,contamination='auto',bootstrap=False,random_state=42,n_jobs=jobs).fit(x)
        elif name in ('T2','SPE'): m=PCA(n_components=p['k'],svd_solver='full',whiten=False).fit(x)
        else: m=OneClassSVM(**p,kernel='rbf',cache_size=256).fit(f)
        a=f if name=='OCSVM' else x
        yield name,m,score(name,m,a),time.monotonic()-t

def main(root,jobs):
    v=(root/'SKAB_V2_C2').resolve(); base=v/'06_modelos_finais'
    if not v.is_dir() or not base.is_dir(): raise ValueError('Estrutura V2 nao encontrada')
    checks=[]; inputs={}
    def check(ok,msg):
        checks.append(dict(verificacao=msg,resultado='OK' if ok else 'FALHA'));print(checks[-1]['resultado'],msg,flush=True)
        if not ok: raise ValueError(msg)
    def pin(p,h):
        p=p.resolve(); check(p.is_relative_to(v) and p.is_file(),f'Entrada localizada: {p.name}');check(sha(p)==h,f'SHA-256: {p.name}');inputs[p]=h;return p
    candidates=sorted((v/'05_otimizacao_hiperparametros').rglob('Resultados_SKAB_2_10_Consolidacao_CV.zip'))
    matches=[p for p in candidates if sha(p)==HASH_CV];check(bool(matches),'ZIP 2.10 auditado identificado pelo hash exato');zp=pin(matches[-1],HASH_CV)
    with zipfile.ZipFile(zp) as z:
        check(z.testzip() is None,'CRC do ZIP 2.10'); inv=pd.read_csv(z.open('inventario_2_10.csv'))
        check(inv.arquivo.is_unique and all(hashlib.sha256(z.read(r.arquivo)).hexdigest()==r.sha256 for r in inv.itertuples()),'Hashes internos 2.10')
        st=json.loads(z.read('status_2_10.json'));au=pd.read_csv(z.open('auditoria_2_10.csv'));pol=json.loads(z.read('protocolo_consolidado_2_10.json'))
        check(st['status']=='CONSOLIDACAO_CV_OK' and st['verificacoes_falha']==0 and len(au)==139 and au.resultado.eq('OK').all() and not st['teste_lido'] and not st['ajuste_realizado'],'Consolidacao aprovada')
    params=pol['detectores'];check(set(params)==set(EXPECTED),'Cinco configuracoes congeladas')
    for name,(config,p,q) in EXPECTED.items():
        a=params[name];check(a['config']==config and a['parametros']==p and a['quantil_referencia']==.95 and a['quantil_operacional_candidato']==q,f'Configuracao preservada: {name}')
    proto=v/'00_protocolo_compartilhado_C1_C2';mp=pin(proto/'SKAB_V2_B_split_manifest.csv',HASH_SPLIT);pin(proto/'SKAB_V2_internal_cv_manifest.csv',HASH_CVM)
    check(pol['origem']['split_sha256']==HASH_SPLIT and pol['origem']['cv_sha256']==HASH_CVM,'Origem do protocolo')
    m=pd.read_csv(mp); tr=m[m.split=='train'];te=m[m.split=='test'];check(m.experiment.is_unique and len(tr)==27 and len(te)==7 and not set(tr.experiment)&set(te.experiment),'Particoes sem sobreposicao')
    trp=pin(v/'02_preparacao_temporal'/'2_03_20261210T024827_046418Z'/'dados_preparados'/'dados_temporais_train_2_03.csv',HASH_TRAIN)
    d=pd.read_csv(trp).sort_values(['experiment','row_id']).reset_index(drop=True);d['datetime']=pd.to_datetime(d.datetime,errors='raise')
    check(len(d)==29466 and set(d.experiment)==set(tr.experiment) and set(d.split)=={'train'} and not d.duplicated(['experiment','row_id']).any(),'Identidade do desenvolvimento')
    check(d.anomaly.isin([0,1]).all() and d.anomaly.eq(0).sum()==19163 and d.segmento_normal_treino.notna().equals(d.anomaly.eq(0)),'Elegibilidade exclusivamente normal')
    check(np.isfinite(d[SENSORS].to_numpy(float)).all(),'Sensores finitos')
    for r in tr.itertuples(index=False):
        g=d[d.experiment==r.experiment]; delta=g.datetime.diff().dt.total_seconds(); n=g.anomaly.eq(0);seg=delta.gt(2).cumsum();ns=(n&(delta.gt(2)|~n.shift(1,fill_value=False))).cumsum().sub(1).where(n)
        check(len(g)==r.n_samples and n.sum()==r.n_normal and g.anomaly.sum()==r.n_anomaly and g.changepoint.sum()==r.changepoints and set(g.family)=={r.family} and np.array_equal(g.row_id,np.arange(r.start_row,r.end_row_exclusive)) and g.datetime.is_monotonic_increasing and g.datetime.is_unique and np.array_equal(seg,g.segmento) and np.array_equal(ns.fillna(-1),g.segmento_normal_treino.fillna(-1)),f'Contagens e segmentos: {r.experiment}')
    normal=d[d.anomaly.eq(0)].copy().reset_index(drop=True);raw=normal[SENSORS].to_numpy(float);sc=StandardScaler().fit(raw);x=sc.transform(raw)
    check(x.shape==(19163,8) and np.isfinite(x).all() and np.allclose(x.mean(0),0,atol=1e-9) and np.allclose(x.std(0),1,atol=1e-9),'Scaler final: 19163 normais, 8 sensores')
    normal[SENSORS]=x;X,I,idx=windows(normal)
    check(X.shape==(1625,60,8) and I.shape==(1625,60) and np.isfinite(X).all() and not idx.duplicated(['experiment','row_id']).any(),'1625 janelas normais completas')
    for e,g in idx.groupby('experiment'):
        pp=g.index.to_numpy(); lookup=normal[normal.experiment==e].set_index('row_id'); ii=I[pp]; rr=lookup.loc[ii.ravel()];check(np.array_equal(rr[SENSORS].to_numpy(np.float32).reshape(-1,60,8),X[pp]) and (rr.anomaly==0).all() and (np.diff(ii,axis=1)==1).all() and (rr.segmento.to_numpy().reshape(-1,60)==g.segmento.to_numpy()[:,None]).all(),'Proveniencia de janelas: '+e)
    fraw=features(X);fs=StandardScaler().fit(fraw);f=fs.transform(fraw);check(f.shape==(1625,48) and np.isfinite(f).all(),'48 atributos temporais finitos')
    out=base/('2_11_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'));out.mkdir();(out/'modelos').mkdir();(out/'dados_ajuste').mkdir();(out/'scores_treino').mkdir()
    def save_model(m,name,a,fn):
        p=out/'modelos'/f'{name}.joblib';joblib.dump(m,p);check(np.allclose(fn(joblib.load(p),a),fn(m,a),rtol=1e-10,atol=1e-10),'Reproducao apos serializacao: '+name)
    save_model(sc,'standard_scaler_final',raw,lambda m,a:m.transform(a));save_model(fs,'scaler_atributos_OCSVM',fraw,lambda m,a:m.transform(a))
    keys=['experiment','row_id','datetime','family','segmento','segmento_normal_treino'];normal[keys+SENSORS].to_csv(out/'dados_ajuste'/'normais_normalizados.csv',index=False)
    idx.to_csv(out/'dados_ajuste'/'indice_janelas_treino.csv',index=False)
    np.savez_compressed(out/'dados_ajuste'/'janelas_treino.npz',X=X,sensores=np.array(SENSORS),experimentos=idx.experiment.to_numpy(dtype=str),row_id=idx.row_id.to_numpy(np.int64),inicio=idx.row_id_inicio.to_numpy(np.int64),fim=idx.row_id.to_numpy(np.int64),row_ids_origem=I,historico_completo=np.ones(len(X),bool),linhas_preenchidas=np.zeros(len(X),np.int64))
    np.savez_compressed(out/'dados_ajuste'/'atributos_OCSVM.npz',X=f,atributos=np.array(FEATURES))
    pd.DataFrame({'sensor':SENSORS,'media_original':sc.mean_,'desvio_original':sc.scale_,'media_normalizada':x.mean(0),'desvio_normalizado':x.std(0)}).to_csv(out/'estatisticas_scaler_2_11.csv',index=False)
    summary=[]; loadings=[]
    for name,model,s,t in fit_models(x,f,params,jobs):
        a=f if name=='OCSVM' else x;check(len(s)==len(a) and np.isfinite(s).all(),f'Escores de treino finitos: {name}')
        save_model(model,name,a,lambda m,a:score(name,m,a));k=(idx if name=='OCSVM' else normal)[['experiment','row_id','datetime','family']].copy();k['y_score']=s;k.to_csv(out/'scores_treino'/f'{name}_scores_normais.csv',index=False)
        summary.append(dict(modelo=name,config=params[name]['config'],n_ajuste=len(a),n_atributos=a.shape[1],score_min=float(s.min()),score_medio=float(s.mean()),score_mediano=float(np.median(s)),score_max=float(s.max()),tempo_s=t))
        if name in ('T2','SPE'):
            for j,c in enumerate(model.components_):
                for sensor,val in zip(SENSORS,c):loadings.append(dict(modelo=name,componente=j+1,sensor=sensor,coeficiente=val,autovalor=model.explained_variance_[j],variancia_explicada=model.explained_variance_ratio_[j]))
        print('Modelo ajustado:',name,flush=True)
    for p,h in inputs.items():check(sha(p)==h,'Entrada preservada: '+p.name)
    pd.DataFrame(summary).to_csv(out/'resumo_modelos_2_11.csv',index=False);pd.DataFrame(loadings).to_csv(out/'componentes_PCA_2_11.csv',index=False)
    pd.DataFrame(checks).to_csv(out/'auditoria_2_11.csv',index=False)
    dump(out/'politica_2_11.json',dict(etapa='2.11',detectores=params,sensores=SENSORS,atributos_OCSVM=FEATURES,janela=60,stride_treino=10,dtype_janelas='float32',gap_maximo_s=2,ajuste='somente observacoes e janelas normais',score_IF_OCSVM='-score_samples',score_T2='soma t^2/lambda',score_SPE='soma residual^2',limiares_numericos='adiados para 2.13',teste_lido=False,teste_usado_para_ajuste=False,LSTM_ajustado=False,aprovacao_professor='pendente',origem_2_10=str(zp),origem_2_10_sha256=HASH_CV,train_csv=str(trp),train_sha256=HASH_TRAIN,split_sha256=HASH_SPLIT,cv_sha256=HASH_CVM,ambiente=dict(sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,joblib=joblib.__version__)))
    dump(out/'status_2_11.json',dict(status='CLASSICOS_FINAIS_OK',verificacoes_ok=len(checks),verificacoes_falha=0,modelos_classicos=4,n_normais=19163,n_janelas=1625,teste_lido=False,limiares_calibrados=False,LSTM_ajustado=False))
    inv=[dict(arquivo=str(p.relative_to(out)),sha256=sha(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file()];pd.DataFrame(inv).to_csv(out/'inventario_2_11.csv',index=False)
    with zipfile.ZipFile(out/ZIP,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file() and p.name!=ZIP:z.write(p,p.name)
    print('Verificacoes aprovadas:',len(checks));print('Pacote:',out/ZIP);print('RESULTADO: CLASSICOS_FINAIS_OK')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--jobs',type=int,default=2);a=p.parse_args();main(a.root,a.jobs)

"""SKAB V2 C2, etapa 2.14. Inferencia congelada, sem fit ou calibracao.
Executar apenas apos consolidar as decisoes da etapa 2.13.
"""
import argparse, datetime, hashlib, json, os, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn.metrics import average_precision_score, precision_recall_curve, auc

ZIP13='Resultados_SKAB_2_13_Calibracao_Congelamento.zip'
HASH13='38edd603c3903eacd53fec78bd01f830be2f44fb177e916193f24de2b34d1e30'
TEST='02_preparacao_temporal/2_03_20261210T024827_046418Z/dados_preparados/dados_temporais_test_2_03.csv'
HASH_TEST='14afb6d4918a6fc983ae04dddc9846b1c82aa6a5aca4a2aff7602df995f30529'
ZIP='Resultados_SKAB_2_14_Avaliacao_Final_Teste.zip'
MODELS=('IF','T2','SPE','OCSVM','LSTM')
QS=(.90,.95,.97,.99,.995)
KEY=['experiment','row_id']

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
        lam=m.explained_variance_
        if np.any(lam<=np.finfo(float).eps*max(lam)*8):raise ValueError('Autovalor numericamente nulo')
        return np.sum(t*t/lam,axis=1)
    return np.sum((x-m.inverse_transform(t))**2,axis=1)
def windows(d,sensors):
    xs=[];ids=[];rows=[]
    for (e,seg),g in d.groupby(['experiment','segmento'],sort=False):
        v=g[sensors].to_numpy(np.float32);ri=g.row_id.to_numpy(np.int64);dt=g.datetime.to_numpy(dtype='datetime64[ns]')
        for b in range(len(g)):
            a=max(0,b-59);k=60-(b-a+1);ix=np.r_[np.zeros(k,dtype=int),np.arange(a,b+1)]
            xs.append(v[ix]);ids.append(ri[ix]);rows.append(dict(experiment=e,row_id=int(ri[b]),segmento=int(seg),row_id_inicio=int(ri[a]),datetime_inicio=dt[a],historico_completo_60=k==0,linhas_reais=60-k,linhas_preenchidas=k,duracao_historico_s=float((dt[b]-dt[a])/np.timedelta64(1,'s'))))
    return np.asarray(xs,dtype=np.float32),np.asarray(ids,dtype=np.int64),pd.DataFrame(rows)
def metrics(y,p,s):
    y=np.asarray(y);p=np.asarray(p);s=np.asarray(s)
    tn=int(((y==0)&(p==0)).sum());fp=int(((y==0)&(p==1)).sum());fn=int(((y==1)&(p==0)).sum());tp=int(((y==1)&(p==1)).sum())
    div=lambda a,b:a/b if b else float('nan')
    ap=pr=float('nan')
    if len(np.unique(y))==2:
        ap=float(average_precision_score(y,s));prc,rec,_=precision_recall_curve(y,s);pr=float(auc(rec,prc))
    return dict(n=len(y),n_normal=tn+fp,n_anomaly=fn+tp,TN=tn,FP=fp,FN=fn,TP=tp,FPR=div(fp,tn+fp),recall=div(tp,tp+fn),precision=div(tp,tp+fp),F1=div(2*tp,2*tp+fp+fn),accuracy=div(tp+tn,len(y)),AP=ap,AUC_PR_trapezoidal=pr)

def summarize(pred,pol):
    overall=[];strata=[];sensitivity=[];curves=[]
    for name,g in pred.groupby('modelo',sort=False):
        cfg=pol['detectores'][name];y=g.y_true.to_numpy();s=g.y_score.to_numpy()
        pr,re,th=precision_recall_curve(y,s)
        for i,(p,r) in enumerate(zip(pr,re)):
            curves.append(dict(modelo=name,precision=p,recall=r,threshold=th[i] if i<len(th) else np.nan))
        for q in QS:
            l=cfg['limiares'][str(q)];m=metrics(y,s>l,s)
            sensitivity.append(dict(modelo=name,quantil=q,limiar=l,**m))
        for label,q in [('P95',.95),('complementar',cfg['quantil_complementar'])]:
            l=cfg['limiares'][str(q)];p=s>l;m=metrics(y,p,s);pm=metrics(y,p,g.score_percentil_treino)
            overall.append(dict(modelo=name,config=cfg['config'],politica=label,quantil=q,limiar=l,**m,AP_percentil=pm['AP'],AUC_PR_percentil=pm['AUC_PR_trapezoidal']))
            for col in ['experiment','family','historico_completo_60']:
                for key,h in g.groupby(col,sort=False):
                    strata.append(dict(modelo=name,politica=label,quantil=q,estrato=col,grupo=str(key),**metrics(h.y_true,h.y_score>l,h.y_score)))
    return [pd.DataFrame(x) for x in (overall,strata,sensitivity,curves)]

def main(root):
    v=(root/'SKAB_V2_C2').resolve();base=v/'08_avaliacao_teste'
    if not v.is_dir() or not base.is_dir():raise ValueError('Estrutura V2 ausente; monte o Drive')
    checks=[];inputs={}
    def check(ok,msg):
        checks.append(dict(verificacao=msg,resultado='OK' if bool(ok) else 'FALHA'))
        if not ok:raise ValueError(msg)
    def pin(rel,h):
        p=(v/rel).resolve();check(p.is_relative_to(v) and p.is_file(),'Entrada: '+str(rel));check(sha(p)==h,'SHA256: '+str(rel));inputs[p]=h;return p
    matches=[p for p in (v/'07_calibracao_limiares').rglob(ZIP13) if sha(p)==HASH13]
    check(bool(matches),'ZIP 2.13 auditado localizado');zp=pin(matches[0].relative_to(v),HASH13)
    with zipfile.ZipFile(zp) as z:
        check(z.testzip() is None,'CRC 2.13');inv=pd.read_csv(z.open('inventario_2_13.csv'))
        check(inv.arquivo.is_unique and set(inv.arquivo)==set(z.namelist())-{'inventario_2_13.csv'},'Inventario integral 2.13')
        for r in inv.itertuples(index=False):
            check(hashlib.sha256(z.read(r.arquivo)).hexdigest()==r.sha256 and len(z.read(r.arquivo))==r.bytes,'Hash interno 2.13: '+r.arquivo)
        st=json.loads(z.read('status_2_13.json'));au=pd.read_csv(z.open('auditoria_2_13.csv'));pol=json.loads(z.read('protocolo_congelado_2_13.json'));lim=pd.read_csv(z.open('limiares_2_13.csv'));iv=pd.read_csv(z.open('inventario_entradas_2_13.csv'))
    check(st['status']=='CALIBRACAO_CONGELAMENTO_OK' and st['verificacoes_ok']==285 and st['verificacoes_falha']==0 and len(au)==285 and au.resultado.eq('OK').all() and not st['teste_lido'] and not st['ajuste_realizado'],'Congelamento aprovado')
    check(set(pol['detectores'])==set(MODELS) and len(lim)==25 and pol['janela']==60 and pol['stride_avaliacao']==1 and pol['gap_maximo_s']==2 and pol['dtype_janelas']=='float32','Protocolo congelado')
    check(iv.arquivo.is_unique,'Inventario de entradas unico')
    for r in iv.itertuples(index=False):
        p=pin(r.arquivo,r.sha256);check(p.stat().st_size==r.bytes,'Tamanho: '+r.arquivo)
    for name in MODELS:
        cfg=pol['detectores'][name];g=lim[lim.modelo==name].sort_values('quantil');vals=[cfg['limiares'][str(q)] for q in QS]
        check(len(g)==5 and np.allclose(g.quantil,QS) and np.allclose(g.limiar,vals,rtol=1e-14,atol=1e-14) and np.all(np.diff(vals)>=0) and cfg['limiar_referencia']==cfg['limiares']['0.95'] and cfg['limiar_complementar']==cfg['limiares'][str(cfg['quantil_complementar'])],'Limiares congelados: '+name)
    mp=pin('00_protocolo_compartilhado_C1_C2/SKAB_V2_B_split_manifest.csv',pol['split_sha256']);pin('00_protocolo_compartilhado_C1_C2/SKAB_V2_internal_cv_manifest.csv',pol['cv_sha256'])
    m=pd.read_csv(mp);te=m[m.split=='test'];tr=m[m.split=='train'];check(len(te)==7 and len(tr)==27 and m.experiment.is_unique and not set(te.experiment)&set(tr.experiment),'Particoes congeladas')
    # Carrega somente modelos ja verificados e preserva o ambiente usado no ajuste.
    env=dict(sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,joblib=joblib.__version__)
    check(env==pol['ambiente_classicos'],'Versoes classicas divergentes; preserve ambiente original')
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    import tensorflow as tf
    tf.config.set_visible_devices([],'GPU');tf.config.experimental.enable_op_determinism();tf.keras.utils.set_random_seed(pol['seed'])
    env_tf=dict(tf=tf.__version__,keras=str(tf.keras.__version__),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,device='CPU',gpu_names=[],determinismo=True)
    check(env_tf==pol['ambiente_lstm'],'Versoes LSTM divergentes; preserve ambiente original')
    scalers={n:joblib.load(pin(c['arquivo'],c['sha256'])) for n,c in pol['normalizadores'].items()};models={};training={}
    for name in MODELS:
        cfg=pol['detectores'][name];p=pin(cfg['modelo'],cfg['modelo_sha256']);models[name]=tf.keras.models.load_model(p,compile=False) if name=='LSTM' else joblib.load(p)
        training[name]=pd.read_csv(pin(cfg['scores_normais'],cfg['scores_sha256'])).y_score.to_numpy(float)
        check(len(training[name])==cfg['n_calibracao'] and np.isfinite(training[name]).all(),'Escores normais: '+name)
    check(models['LSTM'].count_params()==17032 and tuple(models['LSTM'].input_shape[1:])==(60,8) and tuple(models['LSTM'].output_shape[1:])==(60,8),'Arquitetura LSTM preservada')
    # O teste so entra apos as verificacoes do protocolo e dos modelos.
    print('Protocolo congelado conferido. Iniciando leitura do teste.',flush=True)
    d=pd.read_csv(pin(TEST,HASH_TEST)).sort_values(KEY).reset_index(drop=True);d.datetime=pd.to_datetime(d.datetime,errors='raise');sensors=pol['sensores']
    check(len(d)==7935 and set(d.experiment)==set(te.experiment) and set(d.split)=={'test'} and not d.duplicated(KEY).any() and d.segmento_normal_treino.isna().all(),'Identidade do teste')
    check(d.anomaly.isin([0,1]).all() and d.changepoint.isin([0,1]).all() and d.anomaly.eq(0).sum()==5171 and d.anomaly.eq(1).sum()==2764,'Rotulos do teste auditados')
    check(len(sensors)==8 and np.isfinite(d[sensors].to_numpy(float)).all(),'Sensores finitos')
    for r in te.itertuples(index=False):
        g=d[d.experiment==r.experiment];dt=g.datetime.diff().dt.total_seconds();seg=dt.gt(2).cumsum()
        check(len(g)==r.n_samples and g.anomaly.eq(0).sum()==r.n_normal and g.anomaly.sum()==r.n_anomaly and g.changepoint.sum()==r.changepoints and set(g.family)=={r.family} and np.array_equal(g.row_id,np.arange(r.start_row,r.end_row_exclusive)) and g.datetime.is_monotonic_increasing and g.datetime.is_unique and np.array_equal(seg,g.segmento),'Identidade temporal: '+r.experiment)
    check(d.groupby(['experiment','segmento']).ngroups==43 and int(d.gap_inicio.sum())==36,'43 segmentos e 36 gaps')
    meta=d[KEY+['datetime','family','segmento','delta_t_s','gap_inicio']].copy();labels=d[['anomaly','changepoint']].rename(columns={'anomaly':'y_true'}).copy()
    # Rotulos nao participam da normalizacao, janelas ou escores.
    x=scalers['standard_scaler_final'].transform(d[sensors].to_numpy(float));norm=meta.copy();norm[sensors]=x
    X,I,idx=windows(norm,sensors)
    check(X.shape==(7935,60,8) and I.shape==(7935,60) and np.isfinite(X).all() and idx[KEY].equals(meta[KEY]),'Cobertura integral das janelas')
    check(idx.historico_completo_60.sum()==7133 and (~idx.historico_completo_60).sum()==802 and idx.linhas_reais.add(idx.linhas_preenchidas).eq(60).all(),'7133 completas, 802 incompletas')
    for e,g in idx.groupby('experiment',sort=False):
        pos=g.index.to_numpy();i=I[pos];look=norm[norm.experiment==e].set_index('row_id');rr=look.loc[i.ravel()];pad=g.linhas_preenchidas.to_numpy();expected=g.row_id_inicio.to_numpy()[:,None]+np.maximum(np.arange(60)[None,:]-pad[:,None],0)
        check(np.array_equal(i,expected) and np.array_equal(i[:,-1],g.row_id) and (rr.segmento.to_numpy().reshape(-1,60)==g.segmento.to_numpy()[:,None]).all() and np.array_equal(rr[sensors].to_numpy(np.float32).reshape(-1,60,8),X[pos]),'Janela causal sem cruzar gaps: '+e)
    f=scalers['scaler_atributos_OCSVM'].transform(features(X));check(f.shape==(7935,48) and np.isfinite(f).all(),'48 atributos temporais')
    meta=meta.join(idx.drop(columns=KEY+['segmento'])).join(labels);preds=[];timings=[];sensorerr=None
    for name in MODELS:
        start=time.monotonic();cfg=pol['detectores'][name]
        if name=='LSTM':
            rec=models[name].predict(X,batch_size=128,verbose=0);check(rec.shape==X.shape and np.isfinite(rec).all(),'Reconstrucao LSTM finita');err=(X.astype(np.float64)-rec.astype(np.float64))**2;s=err.mean((1,2));es=err.mean(1)
            check(np.allclose(s,es.mean(1)),'MSE global coincide com media dos sensores');sensorerr=meta.copy()
            for j,sensor in enumerate(sensors):sensorerr['mse_'+sensor]=es[:,j]
            sensorerr['y_score']=s
        else:s=score(name,models[name],f if name=='OCSVM' else x)
        check(s.shape==(7935,) and np.isfinite(s).all(),'Escores finitos: '+name)
        g=meta.copy();g['modelo']=name;g['config']=cfg['config'];g['y_score']=s;g['score_percentil_treino']=np.searchsorted(np.sort(training[name]),s,side='right')/len(training[name]);g['limiar_P95']=cfg['limiar_referencia'];g['limiar_complementar']=cfg['limiar_complementar'];g['quantil_complementar']=cfg['quantil_complementar']
        for q,col in zip(QS,['P90','P95','P97','P99','P995']):g['y_pred_'+col]=(s>cfg['limiares'][str(q)]).astype(np.int8)
        g['y_pred']=g.y_pred_P95;g['y_pred_complementar']=(s>cfg['limiar_complementar']).astype(np.int8);preds.append(g);timings.append(dict(modelo=name,tempo_inferencia_s=time.monotonic()-start));print('Avaliado:',name,flush=True)
    pred=pd.concat(preds,ignore_index=True);check(len(pred)==39675 and not pred.duplicated(['modelo']+KEY).any(),'Cinco detectores com cobertura integral')
    overall,strata,sens,curves=summarize(pred,pol)
    check(len(overall)==10 and len(sens)==25 and overall.n.eq(7935).all() and (overall.TN+overall.FP).eq(5171).all() and (overall.TP+overall.FN).eq(2764).all(),'Metricas reconciliadas')
    for name,g in sens.groupby('modelo'):check(np.all(np.diff(g.sort_values('quantil').FP)<=0) and np.all(np.diff(g.sort_values('quantil').TP)<=0),'Monotonicidade das decisoes: '+name)
    for p,h in inputs.items():check(sha(p)==h,'Entrada preservada: '+str(p.relative_to(v)))
    out=base/('2_14_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'));out.mkdir()
    for n,df in [('previsoes_teste',pred),('metricas_teste',overall),('metricas_estratificadas',strata),('sensibilidade_teste',sens),('curvas_PR',curves),('erros_sensores_LSTM',sensorerr),('tempos_inferencia',pd.DataFrame(timings)),('auditoria',pd.DataFrame(checks)),('inventario_entradas',pd.DataFrame([dict(arquivo=str(p.relative_to(v)),sha256=h) for p,h in inputs.items()]))]:df.to_csv(out/f'{n}_2_14.csv',index=False)
    dump(out/'politica_2_14.json',dict(etapa='2.14',origem_2_13=str(zp.relative_to(v)),origem_2_13_sha256=HASH13,teste_csv=TEST,teste_sha256=HASH_TEST,protocolo=pol,metricas='AP e AUC-PR trapezoidal dos escores brutos; percentis empiricos adicionais para comparacao OOF',percentil='searchsorted right / n; empates e saturacao possiveis',politica='P95 principal e quantil complementar congelado; demais quantis apenas sensibilidade, sem reselecao',falsos_alarmes_dia='adiado para analise temporal; FPR por observacao nao substitui alarmes/dia',ajuste_realizado=False,teste_usado_para_ajuste=False,ambiente_classicos=env,ambiente_lstm=env_tf))
    dump(out/'status_2_14.json',dict(status='AVALIACAO_TESTE_OK',verificacoes_ok=len(checks),verificacoes_falha=0,modelos=5,experimentos=7,n_teste=7935,previsoes=39675,cobertura=1.0,teste_lido=True,teste_usado_para_ajuste=False,ajuste_realizado=False,limiares_alterados=False,aprovacao_professor=pol['aprovacao_professor'],script_sha256=sha(Path(__file__))))
    pd.DataFrame([dict(arquivo=p.name,sha256=sha(p),bytes=p.stat().st_size) for p in sorted(out.iterdir()) if p.is_file()]).to_csv(out/'inventario_2_14.csv',index=False)
    with zipfile.ZipFile(out/ZIP,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file() and p.name!=ZIP:z.write(p,p.name)
    print('Verificacoes aprovadas:',len(checks));print('Pacote:',out/ZIP);print('RESULTADO: AVALIACAO_TESTE_OK')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();main(a.root)

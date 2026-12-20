"""SKAB C2 V2 2.06: busca controlada do Isolation Forest em 3 folds congelados.
Ajuste e limiar apenas em normais de treino. Selecao por normais de validacao.
Teste final nao lido; V1 nao modificado. Python/Colab, sklearn, pandas, numpy.
"""
import argparse, datetime, hashlib, json, zipfile, time
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_recall_curve, auc, confusion_matrix
import joblib

SENSORS=['Accelerometer1RMS','Accelerometer2RMS','Current','Pressure','Temperature','Thermocouple','Voltage','Volume Flow RateRMS']
KEY=['experiment','row_id']
SEED=42
QUANTILES=[.90,.95,.97,.99,.995]
GRID=[dict(n_estimators=n,max_samples=m,max_features=f) for n,m,f in product([100,200],[128,256,512],[.75,1.0])]
ZIP='Resultados_SKAB_2_06_Isolation_Forest.zip'
# Identificadores dos runs efetivamente conferidos na etapa 2.05.B.
RUN_A='2_05_A_20261210T125305_896398Z'
RUN_B='2_05_B_20261210T131949_613461Z'
RUN_CV='2_04_20261210T123450_947965Z'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def dump(p,obj): p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
def score(model,x): return -model.score_samples(x)
def percentile(ref,s): return np.searchsorted(np.sort(ref),s,side='right')/len(ref)
def metrics(y,s,alarm):
    tn,fp,fn,tp=confusion_matrix(y,alarm,labels=[0,1]).ravel()
    p,r,_=precision_recall_curve(y,s)
    return dict(AP=float(average_precision_score(y,s)),AUC_PR_trapezoidal=float(auc(r,p)),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp),FPR=float(fp/(fp+tn)),recall=float(tp/(tp+fn)),precision=float(tp/(tp+fp)) if tp+fp else 0.,F1=float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0.)
def train(params,x,n_jobs):
    return IsolationForest(**params,contamination='auto',bootstrap=False,random_state=SEED,n_jobs=n_jobs).fit(x)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=Path('/content/drive/MyDrive/Processamento_IA_Trabalho_C2')); ap.add_argument('--jobs',type=int,default=2); a=ap.parse_args()
    v2=a.root.resolve()/'SKAB_V2_C2'; base=v2/'05_otimizacao_hiperparametros'; norm=v2/'04_normalizacao_e_janelas'; ar=norm/RUN_A; br=norm/RUN_B; cr=v2/'03_validacao_cruzada'/RUN_CV; proto=v2/'00_protocolo_compartilhado_C1_C2'
    if not all(p.is_dir() and p.resolve()==p for p in (v2,base,ar,br,cr,proto)): raise ValueError('Runs auditados ou estrutura V2 ausentes; nao substitua por outros sem conferir.')
    out=base/('2_06_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')); out.mkdir(); models=out/'modelos_cv'; models.mkdir(); details=out/'escores'; details.mkdir()
    checks=[]; inputs={}; rows=[]; ranking=[]; evals=[]; sensitivity=[]; inv=[]; err=None; selected=None; sources={}; data={}
    def check(ok,msg):
        checks.append(dict(verificacao=msg,resultado='OK' if ok else 'FALHA'))
        if not ok: raise ValueError(msg)
    def pin(p,expected=None):
        check(p.is_file() and p.resolve()==p and p.is_relative_to(v2),'Arquivo: '+str(p.relative_to(v2))); h=sha(p); check(expected is None or h==expected,'SHA256: '+str(p.relative_to(v2))); inputs[p]=h; return p
    def record(p): inv.append(dict(arquivo=str(p.relative_to(out)),sha256=sha(p)))
    def listed(run,inventory,rel):
        r=inventory[inventory.arquivo==rel]; check(len(r)==1,'Inventario: '+rel); return pin(run/rel,r.iloc[0].sha256)
    def samekeys(x,y): return x[KEY].reset_index(drop=True).equals(y[KEY].reset_index(drop=True))
    try:
        for run,file,expected in [(ar,'status_2_05_A.json','NORMALIZACAO_FOLDS_OK'),(br,'status_2_05_B.json','JANELAS_FOLDS_OK'),(cr,'status_2_04.json','FOLDS_COMPARTILHADOS_OK')]:
            st=json.loads(pin(run/file).read_text()); check(st['status']==expected and st['verificacoes_falha']==0 and not st['teste_usado_para_ajuste'],expected)
        bsrc=json.loads(pin(br/'fontes_2_05_B.json').read_text()); asrc=json.loads(pin(ar/'fontes_2_05_A.json').read_text()); lock=json.loads(pin(proto/'SKAB_V2_protocol_lock.json').read_text())
        check(Path(bsrc['etapa_2_05_A'])==ar and Path(bsrc['etapa_2_04'])==cr and Path(asrc['etapa_2_04'])==cr,'Cadeia de runs auditados')
        check(bsrc['split_sha256']==asrc['split_sha256']==lock['split_manifest_sha256'] and bsrc['cv_sha256']==asrc['cv_sha256']==lock['cv_manifest_sha256'],'Hashes compartilhados')
        m=pd.read_csv(pin(proto/'SKAB_V2_B_split_manifest.csv',lock['split_manifest_sha256'])); cv=pd.read_csv(pin(proto/'SKAB_V2_internal_cv_manifest.csv',lock['cv_manifest_sha256']))
        dev=set(m[m.split=='train'].experiment); test=set(m[m.split=='test'].experiment)
        check(len(m)==34 and m.experiment.is_unique and len(dev)==27 and len(test)==7 and not dev&test,'Particao principal')
        check(len(cv)==81 and not cv.duplicated(['fold','experiment']).any() and set(cv.fold)=={1,2,3} and set(cv.experiment)==dev,'CV intacta')
        ni=pd.read_csv(pin(ar/'inventario_normalizados_2_05_A.csv')); ci=pd.read_csv(pin(cr/'inventario_indices_2_04.csv'))
        check(ni.arquivo.is_unique and ci.arquivo.is_unique,'Inventarios unicos')
        sources=dict(run_normalizacao=str(ar),run_janelas=str(br),run_folds=str(cr),split_sha256=lock['split_manifest_sha256'],cv_sha256=lock['cv_manifest_sha256'],sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__)
        all_keys=[]
        for f,nt,nv,nn in [(1,12836,9908,6327),(2,12799,9702,6364),(3,12691,9856,6472)]:
            tr=set(cv[(cv.fold==f)&(cv.cv_split=='train')].experiment); va=set(cv[(cv.fold==f)&(cv.cv_split=='validation')].experiment)
            check(len(tr)==18 and len(va)==9 and not tr&va and tr|va==dev,f'Fold {f}: grupos')
            t=pd.read_csv(listed(ar,ni,f'dados_normalizados/fold_{f}/ajuste_normal_normalizado.csv')); v=pd.read_csv(listed(ar,ni,f'dados_normalizados/fold_{f}/validacao_integral_normalizado.csv'))
            ti=pd.read_csv(listed(cr,ci,f'indices/fold_{f}_ajuste_normal.csv')); vi=pd.read_csv(listed(cr,ci,f'indices/fold_{f}_validacao_integral.csv')); r=pd.read_csv(listed(cr,ci,f'indices/fold_{f}_rotulos_validacao.csv'))
            for d in (t,v,ti,vi,r): check(not d.duplicated(KEY).any(),f'Fold {f}: chaves unicas')
            check(len(t)==nt and len(v)==nv and set(t.experiment)==tr and set(v.experiment)==va and samekeys(t,ti) and samekeys(v,vi),f'Fold {f}: dados e indices')
            check(not {'anomaly','changepoint','split'}.intersection(t.columns) and not {'anomaly','changepoint','split'}.intersection(v.columns),f'Fold {f}: atributos sem rotulos')
            check(set(r.fold)=={f} and samekeys(v,r) and r.anomaly.isin([0,1]).all() and r.changepoint.isin([0,1]).all() and r.anomaly.eq(0).sum()==nn,f'Fold {f}: rotulos alinhados')
            x=t[SENSORS].to_numpy(float); z=v[SENSORS].to_numpy(float); y=r.anomaly.to_numpy(int)
            check(np.isfinite(x).all() and np.isfinite(z).all() and np.allclose(x.mean(0),0,atol=1e-7) and np.allclose(x.std(0),1,atol=1e-7),f'Fold {f}: normalizacao')
            # Somente estes 8 atributos entram no estimador.
            meta=v[KEY+['datetime','family','segmento','historico_completo_60']].copy(); meta['fold']=f
            data[f]=(x,z,y,r.changepoint.to_numpy(int),meta,t[KEY].copy()); all_keys.append(meta[KEY])
        oo=pd.concat(all_keys,ignore_index=True).sort_values(KEY).reset_index(drop=True); oi=pd.read_csv(listed(cr,ci,'indices/oof_rotulos_2_04.csv')).sort_values(KEY).reset_index(drop=True)
        check(len(oo)==29466 and not oo.duplicated(KEY).any() and samekeys(oo,oi),'OOF 100%')
        # Selecao congelada antes de calcular AP ou outras metricas de anomalia.
        # O criterio usa rotulos para identificar os normais de validacao: nao e selecao totalmente sem rotulos.
        for i,p in enumerate(GRID,1):
            cid=f'IF_{i:02d}'; print(f'Configuracao {i}/{len(GRID)}: {p}',flush=True)
            for f,(x,z,y,cp,meta,tk) in data.items():
                start=time.perf_counter(); model=train(p,x,a.jobs); st=score(model,x); sv=score(model,z); q=float(np.quantile(st,.95)); normal=sv[y==0]
                check(np.isfinite(st).all() and np.isfinite(sv).all() and np.ptp(st)>0,f'{cid} fold {f}: escores finitos e nao constantes')
                rate=float((normal>q).mean()); rows.append(dict(config=cid,fold=f,**p,limiar_P95=q,FPR_normal_validacao=rate,desvio_alvo_P95=abs(rate-.05),taxa_treino=float((st>q).mean()),tempo_s=time.perf_counter()-start))
        for i,p in enumerate(GRID,1):
            cid=f'IF_{i:02d}'; rr=[r for r in rows if r['config']==cid]; errors=[r['desvio_alvo_P95'] for r in rr]
            ranking.append(dict(config=cid,**p,MAE_FPR_alvo=float(np.mean(errors)),pior_desvio=float(max(errors)),FPR_media=float(np.mean([r['FPR_normal_validacao'] for r in rr]))))
        ranking.sort(key=lambda r:(r['MAE_FPR_alvo'],r['pior_desvio'],r['n_estimators'],r['max_samples'],-r['max_features'],r['config']))
        for i,r in enumerate(ranking,1): r['rank']=i
        selected=ranking[0]; params={k:selected[k] for k in ('n_estimators','max_samples','max_features')}
        dump(out/'selecao_congelada_2_06.json',dict(config=selected['config'],parametros=params,seed=SEED,quantil=.95,criterio='minimizar media por fold de |FPR em normais de validacao - 0.05|; desempate: pior desvio, menos arvores, menos amostras, mais atributos, ID',rotulos='normais identificados por rotulos; anomalias nao usadas na selecao nem no fit',teste_usado=False,escopo='configuracao candidata a consolidacao 2.10, nao modelo final'))
        print('Selecionado:',selected['config'],params,flush=True)
        frames=[]
        for f,(x,z,y,cp,meta,tk) in data.items():
            model=train(params,x,a.jobs); st=score(model,x); sv=score(model,z); q=float(np.quantile(st,.95)); expected=next(r for r in rows if r['config']==selected['config'] and r['fold']==f)
            check(np.isclose(q,expected['limiar_P95'],rtol=1e-12,atol=1e-12) and np.isclose((sv[y==0]>q).mean(),expected['FPR_normal_validacao']),f'Fold {f}: reproduz selecao')
            mp=models/f'IF_fold_{f}.joblib'; joblib.dump(model,mp); record(mp); check(np.allclose(score(joblib.load(mp),z),sv,rtol=1e-12,atol=1e-12),f'Fold {f}: modelo reproduz escores')
            train_scores=tk.assign(y_score=st,fold=f); tp=details/f'escores_treino_fold_{f}.csv'; train_scores.to_csv(tp,index=False); record(tp)
            frame=meta.assign(y_true=y,changepoint=cp,y_score=sv,score_percentil_treino=percentile(st,sv),limiar=q,y_pred=(sv>q).astype(int)); frames.append(frame)
            evals.append(dict(escopo=f'fold_{f}',tipo_score='bruto',n=len(y),**metrics(y,sv,sv>q)))
            for quant in QUANTILES:
                lim=float(np.quantile(st,quant)); mm=metrics(y,sv,sv>lim); sensitivity.append(dict(fold=f,quantil=quant,limiar=lim,**mm))
        oof=pd.concat(frames,ignore_index=True).sort_values(KEY).reset_index(drop=True)
        check(samekeys(oof,oi) and np.array_equal(oof.y_true.to_numpy(),oi.anomaly.to_numpy()) and np.array_equal(oof.changepoint.to_numpy(),oi.changepoint.to_numpy()) and np.array_equal(oof.fold.to_numpy(),oi.fold.to_numpy()),'Predicoes OOF alinhadas ao protocolo')
        evals.append(dict(escopo='OOF',tipo_score='percentil_empirico_treino',n=len(oof),**metrics(oof.y_true,oof.score_percentil_treino,oof.y_pred)))
        op=out/'previsoes_OOF_IF_2_06.csv'; oof.to_csv(op,index=False); record(op)
        check(all(sha(p)==h for p,h in inputs.items()),'Arquivos de entrada preservados')
    except Exception as e:
        err=f'{type(e).__name__}: {e}'; print('FALHA:',err,flush=True)
        if not checks or checks[-1]['resultado']!='FALHA': checks.append(dict(verificacao=err,resultado='FALHA'))
    for name,val in [('auditoria',checks),('busca_folds',rows),('ranking_configuracoes',ranking),('metricas_validacao',evals),('sensibilidade_limiar',sensitivity),('inventario',inv)]: pd.DataFrame(val).to_csv(out/f'{name}_2_06.csv',index=False)
    dump(out/'fontes_2_06.json',sources); pd.DataFrame([dict(arquivo=str(p.relative_to(v2)),sha256=h) for p,h in inputs.items()]).to_csv(out/'inventario_entradas_2_06.csv',index=False)
    dump(out/'politica_2_06.json',dict(atributos=SENSORS,grid=GRID,seed=SEED,contamination='auto',score='-score_samples',alarme='score > quantil do treino normal',quantis=QUANTILES,criterio='FPR normal P95; sem usar desempenho de deteccao para escolher',limitacao='rotulos identificam normais de treino e validacao; limiar in-sample pode ser otimista; AP OOF apos selecao nao e estimativa independente; percentil empirico pode saturar e gerar empates',ap='average_precision_score; AUC_PR trapezoidal reportada separadamente',teste='nao lido',modelo_final=False,aprovacao_professor='PENDENTE_CONFORME_2_01'))
    status='IF_CV_OK' if err is None else 'IF_CV_COM_FALHAS'
    dump(out/'status_2_06.json',dict(etapa='2.06',status=status,erro=err,verificacoes_ok=sum(c['resultado']=='OK' for c in checks),verificacoes_falha=sum(c['resultado']=='FALHA' for c in checks),configuracoes=len(ranking),ajustes_busca=len(rows),selecionado=None if selected is None else selected['config'],teste_usado_para_ajuste=False,modelo_final=False))
    with zipfile.ZipFile(out/ZIP,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file() and p.suffix in {'.csv','.json'}: z.write(p,p.name)
    print('RESULTADO:',status,flush=True); print('Pacote:',out/ZIP,flush=True)
    if err: raise SystemExit(1)
if __name__=='__main__': main()

"""SKAB C2 V2 2.07: busca controlada do PCA T2 e SPE em 3 folds congelados.
Ajuste e limiar apenas em normais de treino. Selecao por normais de validacao.
Teste final nao lido; V1 nao modificado. Python/Colab, sklearn, pandas, numpy.
"""
import argparse, datetime, hashlib, json, zipfile, time
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, precision_recall_curve, auc, confusion_matrix
import joblib

SENSORS=['Accelerometer1RMS','Accelerometer2RMS','Current','Pressure','Temperature','Thermocouple','Voltage','Volume Flow RateRMS']
KEY=['experiment','row_id']
SEED=42
QUANTILES=[.90,.95,.97,.99,.995]
GRID=list(range(1,8))
STATS=("T2","SPE")
APPROVED_HASHES={'status_2_05_A.json': '5b3857906cffc3c54cd10b23d3ab2f2fff0bd9b30715b793ecffb54a7792eb83', 'fontes_2_05_A.json': '92994400f8de62df4926e608b5bebaf7e8315da785bac33a0d32d736eb4c365e', 'inventario_normalizados_2_05_A.csv': 'b4840dfcdb4a5d772d593840ea6ca6b28f55830e8d29b49a3fdb95c3dd0a902c', 'status_2_05_B.json': '1fef163c44a51fde89c41d8bba72b85e3ccac6ffe55c5a0b8b7b118975dd8d82', 'fontes_2_05_B.json': '24fd9cde603928a400e77189a951afb795ae4ebd62dc9ac56dc33647b6af8052', 'status_2_04.json': '79a5a463975b142cce9916a5ab3c321de0d7263a3b71f6042c2bf54932f60c22', 'inventario_indices_2_04.csv': 'a510608a64bb6e6d6a482e8a58581a2de282c630168caac932b8c84a2b00c94d'}
ZIP='Resultados_SKAB_2_07_PCA.zip'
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
def scores(model,x):
    t=model.transform(x)
    lam=model.explained_variance_
    if np.any(lam <= np.finfo(float).eps*max(lam)*8):
        raise ValueError('Autovalor retido numericamente nulo; T2 indefinido.')
    t2=np.sum(t*t/lam,axis=1)
    residual=x-model.inverse_transform(t)
    return dict(T2=t2,SPE=np.sum(residual*residual,axis=1))
def percentile(ref,s): return np.searchsorted(np.sort(ref),s,side='right')/len(ref)
def metrics(y,s,alarm):
    tn,fp,fn,tp=confusion_matrix(y,alarm,labels=[0,1]).ravel()
    p,r,_=precision_recall_curve(y,s)
    return dict(AP=float(average_precision_score(y,s)),AUC_PR_trapezoidal=float(auc(r,p)),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp),FPR=float(fp/(fp+tn)),recall=float(tp/(tp+fn)),precision=float(tp/(tp+fp)) if tp+fp else 0.,F1=float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0.)
def train(k,x):
    return PCA(n_components=k,svd_solver="full",whiten=False).fit(x)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=Path('/content/drive/MyDrive/Processamento_IA_Trabalho_C2')); a=ap.parse_args()
    v2=a.root.resolve()/'SKAB_V2_C2'; base=v2/'05_otimizacao_hiperparametros'; norm=v2/'04_normalizacao_e_janelas'; ar=norm/RUN_A; br=norm/RUN_B; cr=v2/'03_validacao_cruzada'/RUN_CV; proto=v2/'00_protocolo_compartilhado_C1_C2'
    if not all(p.is_dir() and p.resolve()==p for p in (v2,base,ar,br,cr,proto)): raise ValueError('Runs auditados ou estrutura V2 ausentes; nao substitua por outros sem conferir.')
    out=base/('2_07_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')); out.mkdir(); models=out/'modelos_cv'; models.mkdir(); details=out/'escores'; details.mkdir()
    checks=[]; inputs={}; rows=[]; ranking=[]; evals=[]; sensitivity=[]; inv=[]; err=None; selected={}; sources={}; data={}; variance=[]; loadings=[]
    def check(ok,msg):
        checks.append(dict(verificacao=msg,resultado='OK' if ok else 'FALHA'))
        if not ok: raise ValueError(msg)
    def pin(p,expected=None):
        check(p.is_file() and p.resolve()==p and p.is_relative_to(v2),'Arquivo: '+str(p.relative_to(v2))); h=sha(p); expected=APPROVED_HASHES.get(p.name,expected); check(expected is None or h==expected,'SHA256: '+str(p.relative_to(v2))); inputs[p]=h; return p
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
        # Uma grade comum, selecao independente por estatistica e sem consultar teste.
        # Rótulos da validação identificam normais para calcular FPR; não entram no PCA.
        for k in GRID:
            print(f'Componentes {k}/{len(GRID)}',flush=True)
            for f,(x,z,y,cp,meta,tk) in data.items():
                start=time.perf_counter(); model=train(k,x); st=scores(model,x); sv=scores(model,z)
                elapsed=time.perf_counter()-start
                for stat in STATS:
                    a0,b0=st[stat],sv[stat]; q=float(np.quantile(a0,.95))
                    check(np.isfinite(a0).all() and np.isfinite(b0).all() and np.ptp(a0)>0,f'{stat} k={k} fold {f}: escores validos')
                    rate=float((b0[y==0]>q).mean())
                    rows.append(dict(stat=stat,k=k,fold=f,variancia_explicada=float(model.explained_variance_ratio_.sum()),limiar_P95=q,FPR_normal_validacao=rate,desvio_alvo_P95=abs(rate-.05),taxa_treino=float((a0>q).mean()),tempo_ajuste_e_escores_s=elapsed))
        for stat in STATS:
            rr=[]
            for k in GRID:
                r=[r for r in rows if r['stat']==stat and r['k']==k]
                rr.append(dict(stat=stat,k=k,MAE_FPR_alvo=float(np.mean([v['desvio_alvo_P95'] for v in r])),pior_desvio=float(max(v['desvio_alvo_P95'] for v in r)),FPR_media=float(np.mean([v['FPR_normal_validacao'] for v in r])),variancia_explicada_media=float(np.mean([v['variancia_explicada'] for v in r]))))
            rr.sort(key=lambda r:(r['MAE_FPR_alvo'],r['pior_desvio'],r['k']))
            for i,r in enumerate(rr,1): r['rank']=i
            ranking.extend(rr); selected[stat]=rr[0]['k']
        dump(out/'selecao_congelada_2_07.json',dict(componentes=selected,quantil=.95,criterio='minimizar media por fold de |FPR normal de validacao - 0.05|; desempate: pior desvio, menor k',rotulos='identificam normais; anomalias nao usadas na selecao nem no ajuste',teste_usado=False,escopo='candidatos a consolidacao 2.10; nao modelos finais'))
        print('Selecionados:',selected,flush=True)
        for stat,k in selected.items():
            frames=[]
            for f,(x,z,y,cp,meta,tk) in data.items():
                model=train(k,x); st=scores(model,x)[stat]; sv=scores(model,z)[stat]; q=float(np.quantile(st,.95))
                expected=next(r for r in rows if r['stat']==stat and r['k']==k and r['fold']==f)
                check(np.isclose(q,expected['limiar_P95'],rtol=1e-10,atol=1e-12) and np.isclose((sv[y==0]>q).mean(),expected['FPR_normal_validacao']),f'{stat} fold {f}: reproduz selecao')
                mp=models/f'PCA_{stat}_fold_{f}.joblib'; joblib.dump(model,mp); record(mp)
                check(np.allclose(scores(joblib.load(mp),z)[stat],sv,rtol=1e-10,atol=1e-12),f'{stat} fold {f}: modelo reproduz escores')
                tp=details/f'escores_treino_{stat}_fold_{f}.csv'; tk.assign(y_score=st,fold=f).to_csv(tp,index=False); record(tp)
                for j,(lam,ratio) in enumerate(zip(model.explained_variance_,model.explained_variance_ratio_),1):
                    variance.append(dict(stat=stat,fold=f,k=k,componente=j,autovalor=float(lam),variancia_explicada=float(ratio)))
                    for sensor,coef in zip(SENSORS,model.components_[j-1]): loadings.append(dict(stat=stat,fold=f,k=k,componente=j,sensor=sensor,coeficiente=float(coef)))
                frames.append(meta.assign(y_true=y,changepoint=cp,y_score=sv,score_percentil_treino=percentile(st,sv),limiar=q,y_pred=(sv>q).astype(int)))
                evals.append(dict(stat=stat,k=k,escopo=f'fold_{f}',tipo_score='bruto',n=len(y),**metrics(y,sv,sv>q)))
                for quant in QUANTILES:
                    lim=float(np.quantile(st,quant)); sensitivity.append(dict(stat=stat,k=k,fold=f,quantil=quant,limiar=lim,**metrics(y,sv,sv>lim)))
            oof=pd.concat(frames,ignore_index=True).sort_values(KEY).reset_index(drop=True)
            check(samekeys(oof,oi) and np.array_equal(oof.y_true.to_numpy(),oi.anomaly.to_numpy()) and np.array_equal(oof.changepoint.to_numpy(),oi.changepoint.to_numpy()) and np.array_equal(oof.fold.to_numpy(),oi.fold.to_numpy()),f'{stat}: predicoes OOF alinhadas ao protocolo')
            evals.append(dict(stat=stat,k=k,escopo='OOF',tipo_score='percentil_empirico_treino',n=len(oof),**metrics(oof.y_true,oof.score_percentil_treino,oof.y_pred)))
            op=out/f'previsoes_OOF_{stat}_2_07.csv'; oof.to_csv(op,index=False); record(op)
        check(all(sha(p)==h for p,h in inputs.items()),'Arquivos de entrada preservados')
    except Exception as e:
        err=f'{type(e).__name__}: {e}'; print('FALHA:',err,flush=True)
        if not checks or checks[-1]['resultado']!='FALHA': checks.append(dict(verificacao=err,resultado='FALHA'))
    for name,val in [('auditoria',checks),('busca_folds',rows),('ranking_configuracoes',ranking),('metricas_validacao',evals),('sensibilidade_limiar',sensitivity),('variancia_componentes',variance),('coeficientes_componentes',loadings),('inventario',inv)]: pd.DataFrame(val).to_csv(out/f'{name}_2_07.csv',index=False)
    dump(out/'fontes_2_07.json',sources); pd.DataFrame([dict(arquivo=str(p.relative_to(v2)),sha256=h) for p,h in inputs.items()]).to_csv(out/'inventario_entradas_2_07.csv',index=False)
    dump(out/'politica_2_07.json',dict(atributos=SENSORS,grid=GRID,estatisticas=list(STATS),svd_solver='full',whiten=False,T2='sum(t_j^2/lambda_j)',SPE='sum((x-x_hat)^2)',alarme='score > quantil do treino normal',quantis=QUANTILES,criterio='FPR normal P95; selecao independente T2 e SPE; sem usar desempenho de deteccao para escolher',limitacao='rotulos identificam normais de treino e validacao; limiar in-sample pode ser otimista; AP OOF apos selecao nao e estimativa independente; percentil empirico pode saturar e gerar empates; T2 e SPE podem selecionar k diferentes; nao combinados nesta etapa',ap='average_precision_score; AUC_PR trapezoidal reportada separadamente',teste='nao lido',modelo_final=False,aprovacao_professor='PENDENTE_CONFORME_2_01'))
    status='PCA_CV_OK' if err is None else 'PCA_CV_COM_FALHAS'
    dump(out/'status_2_07.json',dict(etapa='2.07',status=status,erro=err,verificacoes_ok=sum(c['resultado']=='OK' for c in checks),verificacoes_falha=sum(c['resultado']=='FALHA' for c in checks),configuracoes_por_estatistica=len(GRID),avaliacoes_busca=len(rows),ajustes_PCA_busca=len(rows)//2,selecionado=selected,teste_usado_para_ajuste=False,modelo_final=False))
    with zipfile.ZipFile(out/ZIP,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file() and p.suffix in {'.csv','.json'}: z.write(p,p.name)
    print('RESULTADO:',status,flush=True); print('Pacote:',out/ZIP,flush=True)
    if err: raise SystemExit(1)
if __name__=='__main__': main()

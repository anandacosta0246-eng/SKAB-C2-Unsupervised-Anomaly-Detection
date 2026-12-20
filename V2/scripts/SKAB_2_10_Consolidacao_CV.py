"""SKAB C2 V2 — 2.10. Consolidacao retrospectiva OOF, sem ajuste ou leitura do teste."""
import argparse, hashlib, io, json, zipfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, auc

PACKS={'2_06':'Resultados_SKAB_2_06_Isolation_Forest.zip','2_07':'Resultados_SKAB_2_07_PCA.zip','2_08':'Resultados_SKAB_2_08_OCSVM.zip','2_09':'Resultados_SKAB_2_09_LSTM.zip'}
MODELS={'IF':'2_06','T2':'2_07','SPE':'2_07','OCSVM':'2_08','LSTM':'2_09'}
EXPECTED_HASHES={'2_06': 'dbef6c85e72b5b38d26c147f369f8c36316b0e6cfd993455f5ccc81a9361fcb4', '2_07': '0088a61515f07f4af6dfecfa387be1daf3c276c1f62750d87895c85f5fc01b81', '2_08': '3187d8e3336390916d00931d6a1c002db079c33240d976077851e7c1359b049e', '2_09': '7ff3e7549533018e5328c6122b2fff5b004fca6866286e18c3bdfc069b3c7ec9'}
META=['experiment','row_id','datetime','family','segmento','historico_completo_60','fold','y_true','changepoint']
QUANTIS=[.9,.95,.97,.99,.995]

def sha(b): return hashlib.sha256(b).hexdigest()
def metrics(y,p,s):
    y=np.asarray(y);p=np.asarray(p);s=np.asarray(s)
    tn=int(((y==0)&(p==0)).sum());fp=int(((y==0)&(p==1)).sum());fn=int(((y==1)&(p==0)).sum());tp=int(((y==1)&(p==1)).sum())
    div=lambda a,b: a/b if b else float('nan')
    ap=pr=float('nan')
    if len(np.unique(y))==2:
        ap=average_precision_score(y,s);prc,rec,_=precision_recall_curve(y,s);pr=auc(rec,prc)
    return dict(n=len(y),TN=tn,FP=fp,FN=fn,TP=tp,FPR=div(fp,tn+fp),recall=div(tp,tp+fn),precision=div(tp,tp+fp),F1=div(2*tp,2*tp+fp+fn),AP=ap,AUC_PR_trapezoidal=pr)

def run(inputs,out):
    checks=[];sources=[];frames={};sens=[];strata=[];base_rows=[];fold_rows=[];choices={};ranks=[];preds=[];ref=None;origin=None
    def check(name,ok):
        checks.append(dict(verificacao=name,resultado='OK' if ok else 'FALHA'))
        if not ok: raise ValueError(name)
    def csv(z,n): return pd.read_csv(io.BytesIO(z.read(n)))
    def js(z,n): return json.loads(z.read(n))
    for stage,name in PACKS.items():
        candidates=sorted(inputs.rglob(name));matches=[p for p in candidates if sha(p.read_bytes())==EXPECTED_HASHES[stage]]
        check(stage+' ZIP auditado encontrado',bool(matches));path=matches[0];b=path.read_bytes();sources.append(dict(etapa=stage,arquivo=str(path),sha256=sha(b)))
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            check(stage+' CRC ZIP',z.testzip() is None)
            status=js(z,'status_'+stage+'.json');check(stage+' status',status['status'] in {'IF_CV_OK','PCA_CV_OK','OCSVM_CV_OK','LSTM_CV_OK'} and status['verificacoes_falha']==0 and not status['teste_usado_para_ajuste'])
            audit=csv(z,'auditoria_'+stage+'.csv');check(stage+' auditoria',len(audit)==status['verificacoes_ok'] and audit.resultado.eq('OK').all())
            inv=csv(z,'inventario_'+stage+'.csv'); present=inv[inv.arquivo.isin(z.namelist())];check(stage+' hashes internos presentes',len(present)>0 and all(sha(z.read(r.arquivo))==r.sha256 for r in present.itertuples()))
            src=js(z,'fontes_'+stage+'.json'); o={k:src[k] for k in ['run_normalizacao','run_janelas','run_folds','split_sha256','cv_sha256']}
            if origin is None: origin=o
            check(stage+' origem comum',origin==o)
            sel=js(z,'selecao_congelada_'+stage+'.json');check(stage+' selecao sem teste',sel['teste_usado'] is False)
            r=csv(z,'ranking_configuracoes_'+stage+'.csv');r.insert(0,'etapa',stage);ranks.append(r)
            m=csv(z,'metricas_validacao_'+stage+'.csv');ss=csv(z,'sensibilidade_limiar_'+stage+'.csv')
            for model,st in MODELS.items():
                if st!=stage:continue
                d=csv(z,f'previsoes_OOF_{model}_{stage}.csv').sort_values(['experiment','row_id']).reset_index(drop=True)
                check(model+' chaves e cobertura',len(d)==29466 and not d.duplicated(['experiment','row_id']).any() and d.experiment.nunique()==27 and d.groupby('experiment').fold.nunique().eq(1).all())
                check(model+' contagens',d.y_true.value_counts().to_dict()=={0:19163,1:10303} and d.groupby('fold').size().to_dict()=={1:9908,2:9702,3:9856})
                check(model+' escores finitos',np.isfinite(d[['y_score','score_percentil_treino','limiar']]).all().all() and d.score_percentil_treino.between(0,1).all())
                d["datetime"]=pd.to_datetime(d["datetime"],errors="raise").astype("datetime64[ns]")
                if ref is None:ref=d[META].copy()
                check(model+' alinhamento OOF',d[META].equals(ref))
                a=ss[ss.stat.eq(model)].copy() if stage=='2_07' else ss.copy(); mm=m[m.stat.eq(model)].copy() if stage=='2_07' else m.copy()
                check(model+' grade de quantis',len(a)==15 and set(a.quantil)==set(QUANTIS) and not a.duplicated(['fold','quantil']).any())
                params={'k':int(sel['componentes'][model])} if stage=='2_07' else sel['parametros']; config=f'PCA_{model}_k{params["k"]}' if stage=='2_07' else sel['config']
                qrows=[];qpred={}
                for q in QUANTIS:
                    tab=a[a.quantil.eq(q)].set_index('fold');threshold=d.fold.map(tab.limiar);p=(d.y_score>threshold).astype(int);qpred[q]=p
                    per=[]
                    for fold,g in d.groupby('fold'):
                        met=metrics(g.y_true,p.loc[g.index],g.y_score);per.append(met['FPR']);row=tab.loc[fold]
                        check(f'{model} q={q} fold={fold} matriz',all(met[k]==row[k] for k in ['TN','FP','FN','TP']))
                        fold_rows.append(dict(modelo=model,quantil=q,fold=fold,limiar=row.limiar,**met))
                    met=metrics(d.y_true,p,d.score_percentil_treino);rec=dict(modelo=model,config=config,quantil=q,MAE_FPR_alvo=float(np.mean(np.abs(np.array(per)-.05))),pior_desvio=float(np.max(np.abs(np.array(per)-.05))),FPR_macro=float(np.mean(per)),**met);qrows.append(rec);sens.append(rec)
                check(model+' P95 reproduz previsoes',np.array_equal(qpred[.95],d.y_pred))
                base=next(x for x in qrows if x['quantil']==.95);reported=mm[mm.escopo.eq('OOF')].iloc[0]
                check(model+' metricas OOF reproduzidas',all(np.isclose(base[k],reported[k],atol=1e-9) for k in ['AP','AUC_PR_trapezoidal','TN','FP','FN','TP','FPR','recall','precision','F1']))
                alt=min(qrows,key=lambda x:(x['MAE_FPR_alvo'],x['pior_desvio'],abs(x['quantil']-.95),x['quantil']))
                choices[model]=dict(config=config,parametros=params,quantil_referencia=.95,quantil_operacional_candidato=alt['quantil'],FPR_macro_candidato=alt['FPR_macro'],MAE_FPR_candidato=alt['MAE_FPR_alvo'])
                base_rows.append(dict(**base,AP_macro_fold=float(mm[mm.escopo.str.startswith('fold_')].AP.mean()),fracao_percentil_1=float(d.score_percentil_treino.eq(1).mean()),n_scores_percentil_unicos=int(d.score_percentil_treino.nunique())))
                for label,q in [('referencia_P95',.95),('operacional_candidato',alt['quantil'])]:
                    p=qpred[q]
                    for col in ['family','historico_completo_60','experiment']:
                        for group,g in d.groupby(col):
                            strata.append(dict(modelo=model,politica=label,quantil=q,estrato=col,grupo=str(group),**metrics(g.y_true,p.loc[g.index],g.score_percentil_treino)))
                pred=d[META+['y_score','score_percentil_treino']].copy();pred['modelo']=model;pred['y_pred_P95']=qpred[.95];pred['quantil_operacional_candidato']=alt['quantil'];pred['y_pred_operacional_candidato']=qpred[alt['quantil']];preds.append(pred)
                print('Conferido:',model,'| quantil candidato:',alt['quantil'],flush=True)
    check('cinco modelos consolidados',len(choices)==5)
    out.mkdir(parents=True,exist_ok=False)
    for name,rows in [('auditoria_2_10',checks),('fontes_2_10',sources),('comparacao_P95_2_10',base_rows),('sensibilidade_OOF_2_10',sens),('metricas_folds_2_10',fold_rows),('metricas_estratificadas_2_10',strata)]:pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    pd.concat(ranks,ignore_index=True).to_csv(out/'ranking_original_2_10.csv',index=False)
    pd.concat(preds,ignore_index=True).to_csv(out/'previsoes_OOF_consolidadas_2_10.csv',index=False)
    policy=dict(etapa='2.10',origem=origin,detectores=choices,criterio='Mantem hiperparametros selecionados nas etapas 2.06-2.09. P95 referencia primaria. Candidato operacional minimiza media de |FPR normal por fold - 0.05| na grade ja avaliada; desempate pior desvio, proximidade de P95, menor quantil.',limitacoes=['Rotulos normais usados na selecao; nao completamente cega a rotulos.','OOF usado para selecao: avaliacao interna nao independente.','Quantis ajustados nos escores de treino, nao limiares numericos transferiveis ao modelo final.','Percentis empiricos saturam; AP e AUC trapezoidal distintos.','Padding preservado; analise estratificada por historico.','Nao ha previsoes de todas as configuracoes; nao houve nova busca por AP.','Meta 5% proposta metodologica, nao exigencia do professor.','Aprovacao da validacao final pendente.','Metricas temporais e XAI ainda pendentes.'],teste_lido=False,ajuste_realizado=False,modelo_final=False)
    (out/'protocolo_consolidado_2_10.json').write_text(json.dumps(policy,ensure_ascii=False,indent=2))
    (out/'status_2_10.json').write_text(json.dumps(dict(status='CONSOLIDACAO_CV_OK',verificacoes_ok=len(checks),verificacoes_falha=0,modelos=5,teste_lido=False,ajuste_realizado=False),indent=2))
    inv=[dict(arquivo=p.name,sha256=sha(p.read_bytes())) for p in sorted(out.iterdir())];pd.DataFrame(inv).to_csv(out/'inventario_2_10.csv',index=False)
    zip_path=out/'Resultados_SKAB_2_10_Consolidacao_CV.zip'
    with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p!=zip_path:z.write(p,p.name)
    print('Verificacoes aprovadas:',len(checks));print('Pacote:',zip_path);print('RESULTADO: CONSOLIDACAO_CV_OK')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--inputs',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    v=a.root/'SKAB_V2_C2'/'05_otimizacao_hiperparametros';inputs=a.inputs or v
    out=a.output or v/('2_10_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    if not inputs.is_dir():raise SystemExit(f'Pasta de entrada nao encontrada: {inputs}')
    run(inputs,out)

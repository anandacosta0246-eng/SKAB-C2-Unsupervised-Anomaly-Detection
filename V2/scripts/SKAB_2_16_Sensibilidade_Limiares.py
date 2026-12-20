#!/usr/bin/env python3
"""SKAB V2 2.16: sensitivity of frozen thresholds; no fitting or selection."""
import argparse, hashlib, json, zipfile
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODELS=['IF','T2','SPE','OCSVM','LSTM']
LABELS=['Isolation Forest','PCA T²','PCA SPE','One-Class SVM','LSTM Autoencoder']
COLORS=['#35618D','#238C83','#8A65A8','#D28A2F','#B95263']
QS=[.9,.95,.97,.99,.995]; QN=['P90','P95','P97','P99','P99.5']; COL=['y_pred_P90','y_pred_P95','y_pred_P97','y_pred_P99','y_pred_P995']
COMP=dict(zip(MODELS,[.97,.95,.97,.995,.995]))
SOURCES={
 '10':('05_otimizacao_hiperparametros','Resultados_SKAB_2_10_Consolidacao_CV','91960e24455ac8101117bc9ed33a365754dafddb58b51149889bd327fcb3b89f','CONSOLIDACAO_CV_OK'),
 '13':('07_calibracao_limiares','Resultados_SKAB_2_13_Calibracao_Congelamento','38edd603c3903eacd53fec78bd01f830be2f44fb177e916193f24de2b34d1e30','CALIBRACAO_CONGELAMENTO_OK'),
 '14':('08_avaliacao_teste','Resultados_SKAB_2_14_Avaliacao_Final_Teste','b3260336174d1041b821e9cb280c006381e7f81115cf057e4f82cd0529aed5da','AVALIACAO_TESTE_OK'),
 '15':('08_avaliacao_teste','Resultados_SKAB_2_15_Analise_Temporal','c1a959af9a459e0a2dcd8e3153b3037170c717be72dd783603212952443e1115','ANALISE_TEMPORAL_OK')}
OUTNAME='Resultados_SKAB_2_16_Sensibilidade_Limiares.zip'
def sha(b): return hashlib.sha256(b).hexdigest()
def filehash(p): return sha(p.read_bytes())
def metrics(y,p):
    tn=int(((y==0)&(p==0)).sum()); fp=int(((y==0)&(p==1)).sum()); fn=int(((y==1)&(p==0)).sum()); tp=int(((y==1)&(p==1)).sum())
    def div(a,b): return a/b if b else np.nan
    return dict(n=len(y),TN=tn,FP=fp,FN=fn,TP=tp,FPR=div(fp,tn+fp),recall=div(tp,tp+fn),precision=div(tp,tp+fp),F1=div(2*tp,2*tp+fp+fn))
def main():
    a=argparse.ArgumentParser(); a.add_argument('--root',type=Path); a.add_argument('--packages',type=Path); a.add_argument('--out',type=Path); a.add_argument('--dpi',type=int,default=600); args=a.parse_args()
    if not args.root and not args.packages: a.error('Use --root or --packages')
    v2=args.root/'SKAB_V2_C2' if args.root else None
    if not args.out and not v2: a.error('--out required for local mode')
    out=args.out or v2/'08_avaliacao_teste'/datetime.now(timezone.utc).strftime('2_16_%Y%m%dT%H%M%S_%fZ')
    out.mkdir(parents=True,exist_ok=False); checks=[]; sources=[]; tables={}
    def ck(ok,msg):
        checks.append(dict(verificacao=msg,resultado='OK' if ok else 'FALHA'))
        if not ok:
            pd.DataFrame(checks).to_csv(out/'auditoria_2_16.csv',index=False); raise AssertionError(msg)
    def load(k,names):
        folder,stem,h,status=SOURCES[k]; base=args.packages or v2/folder
        paths=[p for p in base.rglob(stem+'*.zip') if filehash(p)==h]
        ck(bool(paths),'Fonte auditada 2.'+k); p=sorted(paths)[0]; sources.append(dict(etapa='2.'+k,arquivo=str(p),sha256=h))
        with zipfile.ZipFile(p) as z:
            ck(z.testzip() is None,'CRC 2.'+k); inv=pd.read_csv(z.open('inventario_2_'+k+'.csv'))
            ck(set(inv.arquivo)==set(z.namelist())-{'inventario_2_'+k+'.csv'},'Inventario 2.'+k)
            for r in inv.itertuples():
                b=z.read(r.arquivo); ck(sha(b)==r.sha256 and len(b)==getattr(r,'bytes',len(b)),'Integridade '+r.arquivo)
            st=json.loads(z.read('status_2_'+k+'.json')); ck(st['status']==status and st['verificacoes_falha']==0,'Status 2.'+k)
            ck(not st.get('ajuste_realizado',False) and not st.get('limiares_alterados',False),'Sem reajuste 2.'+k)
            return [pd.read_csv(z.open(n),float_precision='round_trip') for n in names]
    oof,=load('10',['sensibilidade_OOF_2_10.csv']); lim,=load('13',['limiares_2_13.csv']); df,prev=load('14',['previsoes_teste_2_14.csv','sensibilidade_teste_2_14.csv']); oldev,oldfa=load('15',['resumo_eventos_2_15.csv','resumo_falsos_alarmes_2_15.csv'])
    for name,t in [('OOF',oof),('limiares',lim),('teste',prev)]: ck(len(t)==25 and set(zip(t.modelo,t.quantil))==set((m,q) for m in MODELS for q in QS),name+' 25 pares')
    ck(len(df)==39675 and not df.duplicated(['modelo','experiment','row_id']).any(),'39675 previsoes unicas'); df.datetime=pd.to_datetime(df.datetime,errors='raise'); df=df.sort_values(['modelo','experiment','row_id'])
    meta=['experiment','row_id','datetime','family','segmento','delta_t_s','y_true','changepoint','historico_completo_60']; ref=df[df.modelo=='IF'][meta].reset_index(drop=True)
    ck(len(ref)==7935 and ref.experiment.nunique()==7 and ref.y_true.sum()==2764 and ref.changepoint.sum()==27,'Cobertura teste'); ck(ref.y_true.isin([0,1]).all(),'Rotulos binarios')
    points=[]; events=[]; alarms=[]; strata=[]
    for m in MODELS:
        g=df[df.modelo==m].reset_index(drop=True); ck(g[meta].equals(ref),'Alinhamento '+m); ck(np.isfinite(g.y_score).all(),'Escores finitos '+m)
        y=g.y_true.to_numpy(); last=None
        for q,col in zip(QS,COL):
            l=lim[(lim.modelo==m)&(lim.quantil==q)].iloc[0]; p=g[col].to_numpy(); ck(np.array_equal(p,(g.y_score.to_numpy()>l.limiar).astype(int)),f'Limiar congelado {m} {q}')
            if last is not None: ck((p<=last).all(),f'Previsoes aninhadas {m} {q}')
            last=p; pm=metrics(y,p); old=prev[(prev.modelo==m)&(prev.quantil==q)].iloc[0]; ck(all(np.isclose(pm[c],old[c],equal_nan=True) for c in pm),f'Metricas 2.14 {m} {q}')
            points.append(dict(modelo=m,quantil=q,limiar=l.limiar,**pm,AP=old.AP,AUC_PR_trapezoidal=old.AUC_PR_trapezoidal))
            for field in ['family','historico_completo_60']:
                for label,s in g.groupby(field): strata.append(dict(modelo=m,quantil=q,estrato=field,grupo=str(label),**metrics(s.y_true.to_numpy(),s[col].to_numpy())))
            for e,s in g.groupby('experiment',sort=False):
                s=s.reset_index(drop=True); yy=s.y_true.to_numpy(); pp=s[col].to_numpy(); seg=s.segmento.to_numpy(); t=s.datetime; dt=t.diff().dt.total_seconds().to_numpy(); same=np.r_[False,seg[1:]==seg[:-1]]; py=np.r_[-1,yy[:-1]]; pprev=np.r_[0,pp[:-1]]
                ck((dt[1:]>0).all() and np.array_equal(same[1:],dt[1:]<=2),f'Tempo {m} {q} {e}')
                exposure=float(np.nansum(np.where(same&(yy==0)&(py==0),dt,0)))
                f=(yy==0)&(pp==1); starts=np.flatnonzero(f&(~np.r_[False,f[:-1]]|~same)); ends=np.flatnonzero(f&(~np.r_[f[1:],False]|~np.r_[same[1:],False])); ck(len(starts)==len(ends) and sum(ends-starts+1)==f.sum(),f'Episodios FP {m} {q} {e}')
                onset=sum(bool(same[i] and pprev[i]==0) for i in starts); carry=sum(bool(same[i] and py[i]==1 and pprev[i]==1) for i in starts)
                alarms.append(dict(modelo=m,quantil=q,experiment=e,normais=int((yy==0).sum()),exposicao_normal_s=exposure,FP=int(f.sum()),episodios_FP=len(starts),inicios_observados=onset,persistentes_apos_anomalia=carry,inicios_segmento_indeterminados=len(starts)-onset-carry))
                aa=np.flatnonzero((yy==1)&(py!=1)); bb=np.flatnonzero((yy==1)&(np.r_[yy[1:],-1]!=1)); ck(len(aa)==len(bb)==1 and s.changepoint.iloc[aa[0]]==1,f'Evento CP {m} {q} {e}')
                i,j=int(aa[0]),int(bb[0]); hits=np.flatnonzero(pp[i:j+1])+i; pre=np.flatnonzero((np.arange(len(s))<i)&(yy==0)&(pp==1)&(seg==seg[i])&((t.iloc[i]-t).dt.total_seconds().to_numpy()<=60)); hit=int(hits[0]) if len(hits) else None
                events.append(dict(modelo=m,quantil=q,experiment=e,family=s.family.iloc[0],detectado=int(hit is not None),atraso_s=(t.iloc[hit]-t.iloc[i]).total_seconds() if hit is not None else np.nan,detecao_apos_lacuna=int(seg[hit]!=seg[i]) if hit is not None else np.nan,n_alarmes_pre_60s=len(pre),antecedencia_primeiro_s=(t.iloc[i]-t.iloc[pre[0]]).total_seconds() if len(pre) else np.nan))
    pt=pd.DataFrame(points); ev=pd.DataFrame(events); fa=pd.DataFrame(alarms); es=ev.groupby(['modelo','quantil']).agg(eventos=('detectado','size'),detectados=('detectado','sum'),recall_eventos=('detectado','mean'),atraso_mediano_s=('atraso_s','median'),atraso_medio_s=('atraso_s','mean'),eventos_com_pre_alerta=('n_alarmes_pre_60s',lambda x:(x>0).sum()),antecedencia_mediana_s=('antecedencia_primeiro_s','median'),detecoes_apos_lacuna=('detecao_apos_lacuna','sum')).reset_index()
    fs=fa.groupby(['modelo','quantil'])[['normais','exposicao_normal_s','FP','episodios_FP','inicios_observados','persistentes_apos_anomalia','inicios_segmento_indeterminados']].sum().reset_index(); fs['episodios_FP_por_dia']=fs.episodios_FP*86400/fs.exposicao_normal_s; fs['inicios_observados_por_dia']=fs.inicios_observados*86400/fs.exposicao_normal_s
    ck(len(ev)==175 and len(fa)==175 and (fs.exposicao_normal_s==5436).all(),'Cobertura temporal e exposicao'); ck((fs.FP==pt.set_index(['modelo','quantil']).loc[pd.MultiIndex.from_frame(fs[['modelo','quantil']]),'FP'].to_numpy()).all(),'FP temporal coincide com pontual')
    for m in MODELS:
        for policy,q in [('P95',.95),('complementar',COMP[m])]:
            for new,old in [(es,oldev),(fs,oldfa)]:
                r=new[(new.modelo==m)&(new.quantil==q)].iloc[0]; s=old[(old.modelo==m)&(old.politica==policy)].iloc[0]; fields=[c for c in new.columns if c in old.columns and c!='modelo']; ck(all(np.isclose(r[c],s[c],equal_nan=True) for c in fields),f'Reproducao 2.15 {m} {policy} {fields[0]}')
    summary=pt.merge(es,on=['modelo','quantil'],validate='one_to_one').merge(fs.drop(columns='FP'),on=['modelo','quantil'],validate='one_to_one'); summary['politica_principal']=summary.quantil.eq(.95); summary['politica_complementar']=[q==COMP[m] for m,q in zip(summary.modelo,summary.quantil)]
    for name,t in [('sensibilidade_integral',summary),('eventos',ev),('falsos_alarmes_experimento',fa),('estratos',pd.DataFrame(strata)),('sensibilidade_OOF',oof),('fontes',pd.DataFrame(sources))]: t.to_csv(out/f'{name}_2_16.csv',index=False)
    png=out/'en'/'graficos_png'; pdf=out/'en'/'graficos_pdf'; png.mkdir(parents=True); pdf.mkdir(parents=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':11,'axes.titlesize':12,'figure.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42})
    figures=[]
    def save(fig,name):
        fig.savefig(png/(name+'.png'),dpi=args.dpi,bbox_inches='tight'); fig.savefig(pdf/(name+'.pdf'),bbox_inches='tight'); plt.close(fig); figures.append(name); print('English figure:',name,flush=True)
    def plot(table,col,label,name,scale=1,notes=None,ylim=None):
        fig,ax=plt.subplots(figsize=(7.8,4.9)); x=np.arange(5)
        for m,l,c in zip(MODELS,LABELS,COLORS):
            r=table[table.modelo==m].set_index('quantil').loc[QS]; ax.plot(x,r[col]*scale,marker='o',lw=1.8,ms=5,label=l,color=c)
        ax.axvline(1,color='0.65',ls=':',lw=1); ax.set_xticks(x,QN); ax.set(xlabel='Threshold quantile',ylabel=label); ax.grid(axis='y',alpha=.2); ax.legend(loc='upper center',bbox_to_anchor=(.5,-.19),ncol=3,frameon=False,fontsize=8)
        if ylim: ax.set_ylim(*ylim)
        if notes: ax.set_title(notes,fontsize=10)
        fig.subplots_adjust(bottom=.25); save(fig,name)
    for c,label,name,sc,ylim in [('recall','Pointwise recall (%)','01_test_recall',100,(0,100)),('FPR','False positive rate (%)','02_test_fpr',100,None),('precision','Precision (%)','03_test_precision',100,(0,100)),('F1','F1-score','04_test_f1',1,(0,1)),('detectados','Detected events (out of 7)','05_event_detection',1,(0,7.3)),('atraso_mediano_s','Median detection delay (s)','06_detection_delay',1,None),('episodios_FP_por_dia','False alarm episodes per day','07_false_alarms_per_day',1,None),('eventos_com_pre_alerta','Events with candidate pre-alerts','08_candidate_prealerts',1,(0,7.3)),('inicios_observados_por_dia','Observed false alarm onsets per day','09_false_alarm_onsets',1,None)]:
        note='Detected events only; missing values indicate no detections' if c=='atraso_mediano_s' else 'Extrapolated from 90.6 min of observed normal operation' if 'por_dia' in c else '60 s lookback; candidate signals remain false positives' if c=='eventos_com_pre_alerta' else None
        plot(summary,c,label,name,sc,note,ylim)
    plot(oof,'FPR','OOF false positive rate (%)','10_oof_fpr',100); plot(oof,'recall','OOF pointwise recall (%)','11_oof_recall',100,ylim=(0,100))
    fig,ax=plt.subplots(figsize=(7.8,5.2))
    for m,l,c in zip(MODELS,LABELS,COLORS):
        r=summary[summary.modelo==m].sort_values('quantil'); ax.plot(r.FPR*100,r.recall*100,'o-',color=c,label=l); r95=r[r.quantil==.95]; ax.scatter(r95.FPR*100,r95.recall*100,s=100,facecolors='none',edgecolors=c,linewidths=1.6)
    ax.set(xlabel='False positive rate (%)',ylabel='Pointwise recall (%)',title='Frozen threshold trade-offs (ring = P95)'); ax.grid(alpha=.2); ax.legend(frameon=False,fontsize=9); save(fig,'12_recall_fpr_tradeoff')
    ck(len(figures)==12 and len(list(png.glob('*.png')))==12 and len(list(pdf.glob('*.pdf')))==12,'12 figuras PNG e PDF')
    pd.DataFrame(checks).to_csv(out/'auditoria_2_16.csv',index=False)
    policy={'stage':'2.16','scope':'Descriptive sensitivity on frozen quantiles; no test-based selection','primary':'P95','complementary':COMP,'event_definition':'same as 2.15: contiguous anomaly labels; first positive inside event','prealert':'normal positive within 60 s before onset, same segment; counted as FP','exposure':'sum of normal-normal intervals within segment; 5436 s; daily rates extrapolated','delay':'detected events only; clock seconds including internal gaps; gap flag retained','auc_pr':'unchanged across thresholds because score ranking unchanged; OOF percentile scores and raw test scores not identical scales','training':False,'thresholds_changed':False,'test_previously_evaluated_V1':True,'professor_approval':'pending'}
    (out/'politica_2_16.json').write_text(json.dumps(policy,indent=2),encoding='utf8')
    status={'status':'SENSIBILIDADE_OK','verificacoes_ok':len(checks),'verificacoes_falha':0,'modelos':5,'quantis':5,'pares_modelo_quantil':25,'eventos_avaliados':len(ev),'figuras':len(figures),'arquivos_graficos':len(figures)*2,'dpi_png':args.dpi,'idioma':'en','treinamento_realizado':False,'limiares_alterados':False}
    (out/'status_2_16.json').write_text(json.dumps(status,indent=2),encoding='utf8')
    pd.DataFrame([dict(arquivo=str(p.relative_to(out)),bytes=p.stat().st_size,sha256=filehash(p)) for p in sorted(out.rglob('*')) if p.is_file()]).to_csv(out/'inventario_2_16.csv',index=False)
    with zipfile.ZipFile(out/OUTNAME,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p.name!=OUTNAME: z.write(p,p.relative_to(out))
    print(summary[['modelo','quantil','recall','FPR','detectados','atraso_mediano_s','episodios_FP_por_dia']].to_string(index=False)); print(json.dumps(status,indent=2)); print('PASTA:',out); print('RESULTADO: SENSIBILIDADE_OK')
if __name__=='__main__': main()

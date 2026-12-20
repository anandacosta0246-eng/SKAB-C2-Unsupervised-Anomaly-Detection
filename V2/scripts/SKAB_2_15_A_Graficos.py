#!/usr/bin/env python3
"""SKAB V2 - 2.15.A. Read-only recovery of figures; no fitting or recalibration."""
import argparse, hashlib, json, zipfile, datetime, io
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PINS = {'2_02': '24ca17d35da5b625f26027a3f64a79e5f3fc1a65a3f2f47be178905169f5b76e', '2_03': '5490325e8a1149639c644c90e29685318cdcec32a1c305b5cab293fb3a5784a9', '2_04': '430e169887e2783ad5f07a51b12c3f29237c9770598a138702e0027faf85b58d', '2_05_A': 'f08f9e19f339f055f06815cf51ceacfbcfa704c85ef61799dd37d4ea24c0014f', '2_05_B': '7a1c21a7c8940ec418ba82aa44c04ea94fea553a6dda819a5782e4adfe864dc3', '2_06': 'dbef6c85e72b5b38d26c147f369f8c36316b0e6cfd993455f5ccc81a9361fcb4', '2_07': '0088a61515f07f4af6dfecfa387be1daf3c276c1f62750d87895c85f5fc01b81', '2_08': '3187d8e3336390916d00931d6a1c002db079c33240d976077851e7c1359b049e', '2_09': '7ff3e7549533018e5328c6122b2fff5b004fca6866286e18c3bdfc069b3c7ec9', '2_10': '91960e24455ac8101117bc9ed33a365754dafddb58b51149889bd327fcb3b89f', '2_11': '30e23951f89a48df2eeb6177108c28822d3d74f9aa48bc30708e637188bc1414', '2_12': 'e1d47b02776247e8f2d57046777a8827633218fc88cd3c068c29e99cafbc1340', '2_13': '38edd603c3903eacd53fec78bd01f830be2f44fb177e916193f24de2b34d1e30', '2_14': 'b3260336174d1041b821e9cb280c006381e7f81115cf057e4f82cd0529aed5da', '2_15': 'c1a959af9a459e0a2dcd8e3153b3037170c717be72dd783603212952443e1115'}
MODELS=['IF','T2','SPE','OCSVM','LSTM']
LABELS=['IF','PCA T²','PCA SPE','OCSVM','LSTM']
COLORS=['#35618D','#238C83','#8A65A8','#D28A2F','#B95263']
SENSORS=['Accelerometer1RMS','Accelerometer2RMS','Current','Pressure','Temperature','Thermocouple','Voltage','Volume Flow RateRMS']

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def need(ok,msg):
    if not ok: raise RuntimeError(msg)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path); ap.add_argument('--zip-dir',type=Path,help='Local diagnostic-only mode; no Drive arrays'); ap.add_argument('--out',type=Path); ap.add_argument('--lang',choices=['pt','en','both'],default='both'); ap.add_argument('--dpi',type=int,default=300); a=ap.parse_args()
    need(bool(a.root)^bool(a.zip_dir),'Use --root ou --zip-dir, exclusivamente')
    v=a.root/'SKAB_V2_C2' if a.root else None
    base=v if v else a.zip_dir
    need(base.is_dir(),'Pasta de origem ausente: '+str(base))
    need(v is not None or a.out is not None,"Use --out no modo local")
    out=a.out or v/'12_resultados_consolidados'/('2_15_A_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    need(not out.exists(),'Pasta de saída já existe'); out.mkdir(parents=True)
    records=[]; missing=[]; sources=[]; archives={}; paths={}
    for k,h in PINS.items():
        candidates=[p for p in base.rglob('Resultados_SKAB_'+k+'*.zip') if sha(p)==h]
        need(candidates,'ZIP original não encontrado ou hash divergente: '+k)
        p=sorted(candidates)[0]; z=zipfile.ZipFile(p); need(z.testzip() is None,'ZIP inválido: '+k); archives[k]=z; paths[k]=p
        sources.append({'etapa':k,'arquivo':str(p),'sha256':h})
    def csv(k,n): return pd.read_csv(archives[k].open(n))
    def js(k,n): return json.loads(archives[k].read(n))
    need(js('2_15','status_2_15.json')['status']=='ANALISE_TEMPORAL_OK','Etapa temporal não aprovada')
    need(js('2_15','politica_2_15.json')['origem_2_14_sha256']==PINS['2_14'],'Origem temporal divergente')
    proto=js('2_13','protocolo_congelado_2_13.json')
    cv=csv('2_10','comparacao_P95_2_10.csv').set_index('modelo').loc[MODELS]
    test=csv('2_14','metricas_teste_2_14.csv'); tp=test[test.politica.eq('P95')].set_index('modelo').loc[MODELS]
    pred=csv('2_14','previsoes_teste_2_14.csv'); need(len(pred)==39675 and not pred.duplicated(['modelo','experiment','row_id']).any(),'Previsões inválidas')
    need(pred.groupby('modelo').size().eq(7935).all(),'Cobertura divergente')
    pred['datetime']=pd.to_datetime(pred.datetime,format='mixed') if int(pd.__version__.split('.')[0])>=2 else pd.to_datetime(pred.datetime)
    oof=csv('2_10','previsoes_OOF_consolidadas_2_10.csv'); need(len(oof)==147330,'OOF inválido')
    limits=csv('2_13','limiares_2_13.csv'); need(len(limits)==25,'Limiares inválidos')
    ev=csv('2_15','resumo_eventos_2_15.csv'); fa=csv('2_15','resumo_falsos_alarmes_2_15.csv'); ed=csv('2_15','eventos_2_15.csv')
    train=None; scores={}
    if v:
        inv=csv('2_03','inventario_dados_preparados_2_03.csv')
        for row in inv.itertuples():
            if 'train' not in row.arquivo: continue
            p=paths['2_03'].parent/row.arquivo; need(p.is_file() and sha(p)==row.sha256,'Dados preparados de treino divergentes: '+str(p)); train=pd.read_csv(p); need(len(train)==29466,'Treino divergente'); sources.append({'etapa':'2_03','arquivo':str(p),'sha256':row.sha256})
        need(train is not None,'Treino ausente')
        for m,d in proto['detectores'].items():
            p=v/d['scores_normais']; need(p.is_file() and sha(p)==d['scores_sha256'],'Escores congelados divergentes: '+m); s=pd.read_csv(p); need(len(s)==d['n_calibracao'] and np.isfinite(s.y_score).all(),'Escores inválidos: '+m); scores[m]=s.y_score.to_numpy(); sources.append({'etapa':'2_13','arquivo':str(p),'sha256':d['scores_sha256']})
    else:
        scores['LSTM']=csv('2_12','scores_treino/LSTM_scores_normais.csv').y_score.to_numpy()
        missing=['Distribuições, correlações e séries dos sensores de desenvolvimento (dados 2.03 no Drive)','Distribuições de escores normais IF, T2, SPE e OCSVM (Drive)']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,'figure.facecolor':'white','axes.facecolor':'white','pdf.fonttype':42,'savefig.facecolor':'white'})
    for lang in (['pt','en'] if a.lang=='both' else [a.lang]):
        def tr(pt,en): return pt if lang=='pt' else en
        sn= ['Acelerômetro 1','Acelerômetro 2','Corrente','Pressão','Temperatura','Termopar','Tensão','Vazão'] if lang=='pt' else ['Accelerometer 1','Accelerometer 2','Current','Pressure','Temperature','Thermocouple','Voltage','Flow rate']
        def save(fig,name,source,title):
            fig.suptitle(title,fontweight='bold',fontsize=13); fig.tight_layout(rect=[0,0,1,.95]);
            for fmt in ['png','pdf']:
                d=out/lang/f'graficos_{fmt}';d.mkdir(parents=True,exist_ok=True); p=d/(name+'.'+fmt);fig.savefig(p,dpi=a.dpi,bbox_inches='tight'); records.append({'idioma':lang,'figura':name,'formato':fmt,'arquivo':str(p.relative_to(out)),'fonte':source,'sha256':sha(p),'bytes':p.stat().st_size})
            plt.close(fig);print(lang,name,flush=True)
        def bars(ax,df,cols,names,scale=1):
            x=np.arange(len(df)); w=.8/len(cols)
            for i,(col,name) in enumerate(zip(cols,names)): ax.bar(x+(i-(len(cols)-1)/2)*w,df[col]*scale,w,label=name,color=COLORS[i])
            ax.set_xticks(x, LABELS if list(df.index)==MODELS else list(df.index)); ax.legend(frameon=False,fontsize=8)
        def heat(ax,mat,xt,yt,lo,hi,fmt='.2f',cmap='Blues'):
            im=ax.imshow(mat,vmin=lo,vmax=hi,cmap=cmap,aspect='auto');ax.set_xticks(range(len(xt)),xt,rotation=35,ha='right');ax.set_yticks(range(len(yt)),yt);ax.grid(False)
            for i in range(len(yt)):
                for j in range(len(xt)):
                    x=mat[i,j];ax.text(j,i,format(x,fmt) if np.isfinite(x) else '—',ha='center',va='center',fontsize=8,color='white' if np.isfinite(x) and (x-lo)/(hi-lo)>.65 else 'black')
            return im
        # Audit and temporal coverage
        d=csv('2_02','diagnostico_experimentos_2_02.csv').sort_values(['split','experiment']);fig,ax=plt.subplots(figsize=(11,4));ax.bar(d.experiment,d.n_normal,color=COLORS[1],label=tr('Normal','Normal'));ax.bar(d.experiment,d.n_anomaly,bottom=d.n_normal,color=COLORS[4],label=tr('Anômala','Anomalous'));ax.tick_params(axis='x',rotation=75,labelsize=7);ax.set_ylabel(tr('Observações','Observations'));ax.legend();save(fig,'02_classes_experimentos','2.02',tr('Distribuição de classes por experimento','Class distribution by experiment'))
        d=csv('2_03','resumo_particoes_2_03.csv').set_index('split');fig,ax=plt.subplots(figsize=(6,4));bars(ax,d,['historico_completo_60','historico_incompleto_60'],[tr('Completo','Complete'),tr('Incompleto','Incomplete')]);ax.set_ylabel(tr('Observações','Observations'));save(fig,'03_cobertura_temporal','2.03',tr('Cobertura do histórico temporal','Temporal history coverage'))
        d=csv('2_04','resumo_folds_2_04.csv').set_index('fold');fig,ax=plt.subplots(figsize=(6,4));bars(ax,d,['normais_ajuste','normais_validacao','anomalias_validacao'],[tr('Ajuste normal','Normal fit'),tr('Validação normal','Normal validation'),tr('Validação anômala','Anomalous validation')]);ax.set_ylabel(tr('Observações','Observations'));save(fig,'04_folds','2.04',tr('Composição dos folds','Fold composition'))
        d=csv('2_05_A','estatisticas_sensores_2_05_A.csv');fig,ax=plt.subplots(figsize=(8,4));mat=d.pivot(index='fold',columns='sensor',values='desvio_normalizado_ajuste').reindex(columns=SENSORS).to_numpy();heat(ax,mat,sn,['Fold 1','Fold 2','Fold 3'],0,1.1);save(fig,'05a_normalizacao','2.05.A',tr('Desvio padrão no ajuste normal após normalização','Normal-fit standard deviation after scaling'))
        d=csv('2_05_B','resumo_folds_2_05_B.csv').set_index('fold');fig,ax=plt.subplots(figsize=(6,4));bars(ax,d,['janelas_treino','validacao_historico_completo','validacao_historico_incompleto'],[tr('Ajuste','Fit'),tr('Validação completa','Complete validation'),tr('Validação incompleta','Incomplete validation')]);ax.set_ylabel(tr('Janelas','Windows'));save(fig,'05b_janelas','2.05.B',tr('Janelas por fold','Windows by fold'))
        # Hyperparameter ranking: selection criterion, not performance rank by test
        for k in ['2_06','2_07','2_08','2_09']:
            d=csv(k,'ranking_configuracoes_'+k+'.csv'); groups=list(d.groupby('stat',sort=False)) if 'stat' in d else [(None,d)]
            for stat,g in groups:
                g=g.sort_values('rank'); fig,ax=plt.subplots(figsize=(8,4)); x=g['config'].astype(str) if stat is None else g.k.astype(str); ax.bar(x,g.MAE_FPR_alvo*100,color=[COLORS[1] if r==1 else '#A8B5C3' for r in g['rank']]);ax.tick_params(axis='x',rotation=45);ax.set_ylabel(tr('Desvio médio absoluto (p.p.)','Mean absolute deviation (pp)'));save(fig,k.replace('_','')+'_ranking'+('' if stat is None else '_'+stat),k,tr('Seleção por distância à FPR de 5%','Selection by distance to 5% FPR'))
        d=csv('2_09','curvas_treinamento_2_09.csv');fig,axs=plt.subplots(2,2,figsize=(9,6),sharex=True,sharey=True)
        for ax,(c,g) in zip(axs.flat,d.groupby('config')):
            for f,h in g.groupby('fold'):ax.plot(h.epoch,h.loss,label=f'Fold {f}',color=COLORS[int(f)-1]);
            ax.set_title(c);ax.set_xlabel(tr('Época','Epoch'));ax.set_ylabel('MSE');ax.legend(fontsize=8)
        save(fig,'09_curvas_cv','2.09',tr('Curvas de treinamento da busca LSTM','LSTM search training curves'))
        # OOF comparison and distributions, empirical percentiles only across folds
        fig,ax=plt.subplots(figsize=(8,4));bars(ax,cv,['AUC_PR_trapezoidal','AP','F1'],['AUC-PR','AP','F1']);ax.set_ylim(0,1);save(fig,'10_metricas_oof','2.10',tr('Validação interna OOF (P95)','Internal OOF validation (P95)'))
        fig,axs=plt.subplots(2,3,figsize=(11,6),sharex=True)
        for ax,m,label in zip(axs.flat,MODELS,LABELS):
            g=oof[oof.modelo.eq(m)];
            for y in [0,1]:ax.hist(g.loc[g.y_true.eq(y),'score_percentil_treino'],bins=np.linspace(0,1,31),density=True,histtype='step',linewidth=1.5,color=COLORS[1 if y==0 else 4],label=tr('Normal','Normal') if y==0 else tr('Anômala','Anomalous'))
            ax.set_title(label);ax.set_xlabel(tr('Percentil empírico','Empirical percentile'));ax.set_ylabel(tr('Densidade','Density'));ax.legend(fontsize=7)
        axs.flat[-1].axis('off');save(fig,'10_distribuicoes_oof','2.10',tr('Escores OOF em percentis por classe','OOF score percentiles by class'))
        d=csv('2_11','componentes_PCA_2_11.csv');g=d[d.modelo.eq('T2')];fig,axs=plt.subplots(1,2,figsize=(11,4),gridspec_kw={'width_ratios':[1,2]});q=g.drop_duplicates('componente');axs[0].bar(q.componente.astype(str),q.variancia_explicada*100,color=COLORS[:2]);axs[0].set_ylabel(tr('Variância explicada (%)','Explained variance (%)'));mat=g.pivot(index='componente',columns='sensor',values='coeficiente').reindex(columns=SENSORS).to_numpy();heat(axs[1],mat,sn,['PC1','PC2'],-1,1,cmap='coolwarm');save(fig,'11_PCA_final','2.11',tr('PCA definitivo: variância e coeficientes','Final PCA: variance and coefficients'))
        d=csv('2_12','curva_treinamento_2_12.csv');fig,ax=plt.subplots(figsize=(7,4));ax.plot(d.epoca,d.loss,color=COLORS[4],lw=2);ax.set_xlabel(tr('Época','Epoch'));ax.set_ylabel('MSE');save(fig,'12_curva_final','2.12',tr('Treinamento final LSTM','Final LSTM training'))
        d=csv('2_12','erros_sensores_2_12.csv').set_index('sensor').loc[SENSORS];fig,ax=plt.subplots(figsize=(8,4));ax.bar(sn,d.mse_medio,color=COLORS[4]);ax.tick_params(axis='x',rotation=35);ax.set_ylabel('MSE');save(fig,'12_mse_normal','2.12',tr('Erro por sensor no ajuste normal','Normal-fit reconstruction error by sensor'))
        for m in MODELS:
            if m not in scores: continue
            fig,ax=plt.subplots(figsize=(7,4)); ax.hist(scores[m],bins=45,color=COLORS[MODELS.index(m)],alpha=.75);g=limits[limits.modelo.eq(m)].sort_values('quantil');
            for j,r in enumerate(g.itertuples()):ax.axvline(r.limiar,color=COLORS[j],linestyle='--',label=f'P{r.quantil*100:g}')
            ax.legend(fontsize=8);ax.set_xlabel(tr('Escore de anomalia','Anomaly score'));ax.set_ylabel(tr('Frequência','Count'));save(fig,'13_calibracao_'+m,'2.13',tr('Escores normais e limiares congelados: ','Normal scores and frozen thresholds: ')+m)
        # Test curves, metrics and confusions
        d=csv('2_14','curvas_PR_2_14.csv');fig,ax=plt.subplots(figsize=(7,5));
        for m,l,c in zip(MODELS,LABELS,COLORS):
            g=d[d.modelo.eq(m)];ax.plot(g.recall,g.precision,label=f'{l} (AUC={tp.loc[m,"AUC_PR_trapezoidal"]:.3f})',color=c,lw=1.5)
        ax.axhline(2764/7935,color='gray',ls=':',label=tr('Prevalência','Prevalence'));ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='Recall',ylabel=tr('Precisão','Precision'));ax.legend(fontsize=8);save(fig,'14_curvas_PR','2.14',tr('Curvas precisão–recall no teste','Test precision–recall curves'))
        fig,ax=plt.subplots(figsize=(8,4));bars(ax,tp,['recall','precision','FPR','F1'],['Recall',tr('Precisão','Precision'),'FPR','F1'],100);ax.set_ylabel('%');save(fig,'14_metricas_P95','2.14',tr('Métricas pontuais no teste (P95)','Pointwise test metrics (P95)'))
        fig,axs=plt.subplots(2,3,figsize=(10,6));cl=[tr('Normal','Normal'),tr('Anômala','Anomalous')]
        for ax,m,l in zip(axs.flat,MODELS,LABELS):
            r=tp.loc[m];mat=np.array([[r.TN,r.FP],[r.FN,r.TP]]);heat(ax,mat,cl,cl,0,5171,fmt='.0f');ax.set_title(l);ax.set_xlabel(tr('Prevista','Predicted'));ax.set_ylabel(tr('Real','True'))
        axs.flat[-1].axis('off');save(fig,'14_matrizes_confusao','2.14',tr('Matrizes de confusão (P95)','Confusion matrices (P95)'))
        d=csv('2_14','metricas_estratificadas_2_14.csv');d=d[d.politica.eq('P95')];fig,axs=plt.subplots(1,2,figsize=(10,4));
        for ax,st,col in [(axs[0],'family','recall'),(axs[1],'historico_completo_60','FPR')]:
            g=d[d.estrato.eq(st)].pivot(index='modelo',columns='grupo',values=col).loc[MODELS];heat(ax,g.to_numpy()*100,list(g.columns) if st=='family' else [tr('Incompleto','Incomplete') if str(x)=='False' else tr('Completo','Complete') for x in g.columns],LABELS,0,100,fmt='.1f');ax.set_title(col+' (%)')
        save(fig,'14_familias_historico','2.14',tr('Desempenho por família e histórico','Performance by family and history'))
        fig,ax=plt.subplots(figsize=(8,4));dd=pd.DataFrame({'OOF':cv.AUC_PR_trapezoidal,'Test':tp.AUC_PR_percentil},index=MODELS);bars(ax,dd,['OOF','Test'],['OOF',tr('Teste','Test')]);ax.set_ylim(0,1);ax.set_ylabel('AUC-PR');save(fig,'14_cv_teste_percentis','2.10 + 2.14',tr('AUC-PR em percentis empíricos','AUC-PR on empirical percentiles'))
        d=csv('2_14','erros_sensores_LSTM_2_14.csv'); cols=['mse_'+x for x in SENSORS]; need(len(d)==7935,'Erros LSTM teste divergentes'); g=d.groupby('y_true')[cols].mean().T;fig,ax=plt.subplots(figsize=(9,4));g.index=sn;bars(ax,g,[0,1],[tr('Normal','Normal'),tr('Anômala','Anomalous')]);ax.tick_params(axis='x',rotation=35);ax.set_ylabel('MSE');save(fig,'14_mse_sensores_teste','2.14',tr('Erro médio por sensor e classe no teste','Mean reconstruction error by sensor and test class'))
        # Temporal summaries and seven experiment traces (no interpolation across gaps)
        def pair(d,col):return d.pivot(index='modelo',columns='politica',values=col).loc[MODELS]
        fig,axs=plt.subplots(1,2,figsize=(10,4));bars(axs[0],pair(ev,'detectados'),['P95','complementar'],['P95',tr('Complementar','Complementary')]);axs[0].set_ylim(0,7.5);axs[0].set_ylabel(tr('Eventos detectados','Detected events'));bars(axs[1],pair(ev,'atraso_mediano_s'),['P95','complementar'],['P95',tr('Complementar','Complementary')]);axs[1].set_ylabel(tr('Atraso mediano (s), somente detectados','Median delay (s), detected only'));save(fig,'15_eventos_atraso','2.15',tr('Detecção de eventos e atraso','Event detection and delay'))
        fig,axs=plt.subplots(1,2,figsize=(10,4));bars(axs[0],pair(fa,'episodios_FP'),['P95','complementar'],['P95',tr('Complementar','Complementary')]);axs[0].set_ylabel(tr('Episódios observados','Observed episodes'));bars(axs[1],pair(fa,'episodios_FP_por_dia'),['P95','complementar'],['P95',tr('Complementar','Complementary')]);axs[1].set_ylabel(tr('Episódios/dia (extrapolado)','Episodes/day (extrapolated)'));save(fig,'15_falsos_alarmes','2.15',tr('Falsos alarmes: exposição normal de 90,6 min','False alarms: 90.6 min of normal exposure'))
        fig,ax=plt.subplots(figsize=(8,4));bars(ax,pair(ev,'eventos_com_pre_alerta'),['P95','complementar'],['P95',tr('Complementar','Complementary')]);ax.set_ylim(0,7.5);ax.set_ylabel(tr('Eventos precedidos por sinalização','Events preceded by signal'));save(fig,'15_pre_alertas','2.15',tr('Possíveis pré-alertas em 60 s (não validados)','Candidate pre-alerts within 60 s (unvalidated)'))
        g=ed[ed.politica.eq('P95')].pivot(index='modelo',columns='experiment',values='atraso_s').loc[MODELS];fig,ax=plt.subplots(figsize=(10,4));mat=g.to_numpy();im=heat(ax,mat,list(g.columns),LABELS,0,max(1,np.nanmax(mat)),fmt='.0f');fig.colorbar(im,ax=ax,label=tr('Atraso (s)','Delay (s)'));save(fig,'15_atrasos_experimento','2.15',tr('Atraso por evento (— = não detectado)','Delay by event (— = not detected)'))
        for exp,g in pred.groupby('experiment',sort=True):
            fig,axs=plt.subplots(5,1,figsize=(11,9),sharex=True); origin=g.datetime.min();
            for ax,m,l,c in zip(axs,MODELS,LABELS,COLORS):
                h=g[g.modelo.eq(m)].sort_values('row_id').copy();h['sec']=(h.datetime-origin).dt.total_seconds();
                for _,seg in h.groupby('segmento',sort=False):
                    ax.plot(seg.sec,seg.y_score,color=c,lw=.8); an=seg[seg.y_true.eq(1)];
                    if len(an):ax.axvspan(an.sec.min(),an.sec.max(),color='#D97757',alpha=.12)
                ax.axhline(h.limiar_P95.iloc[0],ls='--',color='black',lw=1,label='P95'); cp=h[h.changepoint.eq(1)];
                for sec in cp.sec:ax.axvline(sec,color='#999999',ls=':',lw=.8)
                ax.set_ylabel(l);ax.legend(loc='upper right',fontsize=7)
            axs[-1].set_xlabel(tr('Tempo desde início do experimento (s)','Elapsed experiment time (s)')); save(fig,'15_serie_'+exp.replace('/','_').replace('.csv',''),'2.14 + 2.15',exp+' — '+tr('escores, P95, anomalias (sombra) e changepoints (pontilhado)','scores, P95, anomalies (shaded) and changepoints (dotted)'))
        # Descriptive plots from real development data; never train on test here.
        if train is not None:
            n=train[train.anomaly.eq(0)]; need(len(n)==19163,'Normais divergentes');fig,axs=plt.subplots(2,4,figsize=(12,6));
            for ax,s,l in zip(axs.flat,SENSORS,sn):ax.hist(n[s],bins=40,color=COLORS[0]);ax.set_title(l,fontsize=9);ax.set_xlabel(tr('Valor original','Original value'));ax.set_ylabel(tr('Contagem','Count'))
            save(fig,'02_distribuicoes_sensores','2.03, desenvolvimento normal',tr('Distribuição dos sensores em operação normal','Normal-operation sensor distributions'))
            fig,ax=plt.subplots(figsize=(8,6));heat(ax,n[SENSORS].corr().to_numpy(),sn,sn,-1,1,cmap='coolwarm');save(fig,'02_correlacoes','2.03, desenvolvimento normal',tr('Correlação de Pearson (desenvolvimento normal)','Pearson correlation (normal development)'))
            exp=sorted(train.experiment.unique())[0];h=train[train.experiment.eq(exp)].copy();h['datetime']=pd.to_datetime(h.datetime);h['sec']=(h.datetime-h.datetime.min()).dt.total_seconds();fig,axs=plt.subplots(4,2,figsize=(11,8),sharex=True)
            for ax,s,l in zip(axs.flat,SENSORS,sn):
                for _,seg in h.groupby('segmento'):ax.plot(seg.sec,seg[s],color=COLORS[0],lw=.8);an=seg[seg.anomaly.eq(1)];
                for _,seg in h[h.anomaly.eq(1)].groupby('segmento'):ax.axvspan(seg.sec.min(),seg.sec.max(),color='#D97757',alpha=.12)
                ax.set_title(l,fontsize=9);ax.set_xlabel(tr('Tempo (s)','Time (s)'));ax.set_ylabel(tr('Valor original','Original value'))
            save(fig,'02_serie_sensores_exemplo','2.03, desenvolvimento',exp+' — '+tr('sensores e anomalias','sensors and anomalies'))
    pd.DataFrame(sources).to_csv(out/'fontes_2_15_A.csv',index=False);pd.DataFrame(records).to_csv(out/'inventario_figuras_2_15_A.csv',index=False)
    status={'status':'GRAFICOS_OK' if not missing else 'GRAFICOS_PARCIAL_LOCAL','figuras':len(records)//2,'arquivos_graficos':len(records),'idiomas':a.lang,'dpi_png':a.dpi,'faltantes':missing,'treinamento_realizado':False,'limiares_alterados':False,'fontes_verificadas':len(sources)}
    (out/'status_2_15_A.json').write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
    with zipfile.ZipFile(out/'Resultados_SKAB_2_15_A_Graficos.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p.suffix!='.zip':z.write(p,p.relative_to(out))
    print(json.dumps(status,ensure_ascii=False,indent=2));print('PASTA:',out);print('RESULTADO:',status['status'])
if __name__=='__main__':main()

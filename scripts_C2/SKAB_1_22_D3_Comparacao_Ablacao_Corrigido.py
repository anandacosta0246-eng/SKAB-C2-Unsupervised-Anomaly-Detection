"""SKAB V1, C2, cenário B: consolidação sem novo ajuste ou inferência.
Colab: executar com runpy.run_path. Local: SKAB_D3_ZIPS e SKAB_D3_SAIDA.
"""
from pathlib import Path
import os, json, zipfile, io, hashlib, datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score, average_precision_score, roc_auc_score, matthews_corrcoef

T='SKAB_1_22_D3'
MODELOS=['Isolation_Forest','PCA_T2','PCA_SPE','One_Class_SVM','LSTM_Autoencoder']
REGIMES=['Original','Normal']
SENSORES=['Accelerometer1RMS','Accelerometer2RMS','Current','Pressure','Temperature','Thermocouple','Voltage','Volume Flow RateRMS']
COND=['Indisponivel_mediana','Congelado_primeira','Ablacao_efetiva']
K=['Modelo','Regime','Sensor']
C=K+['Condicao']
ID=['experiment','row_id']
MET=['F1','average_precision','MCC','FAR_pct','MAR_pct','ROC_AUC','Eventos_detectados','Atraso_medio_s','Episodios_falsos','FA_dia','ADD_s','CP_detectados','FP_temporais','NAB_Standard','NAB_LowFP','NAB_LowFN']
CORE=['n_samples','TP','TN','FP','FN','Limiar','Sinalizadas','Saturacao_positiva','Saturacao_negativa']+MET
local=os.environ.get('SKAB_D3_ZIPS')
archives={}
if local:
    root=Path(local)
    for t,n in [('D1','Ablacao_Classicos'),('D2','Ablacao_LSTM'),('C','Comparacao_Robustez')]:
        archives[t]=zipfile.ZipFile(root/f'Resultados_SKAB_1_22_{t}_{n}.zip')
        assert archives[t].testzip() is None
    out=Path(os.environ['SKAB_D3_SAIDA'])
else:
    from google.colab import drive, files
    if not Path('/content/drive/MyDrive').is_dir(): drive.mount('/content/drive', timeout_ms=180000)
    raiz=Path('/content/drive/MyDrive/Processamento_IA_Trabalho_C2/SKAB_V1_C2')
    base=raiz/'02_resultados_C2/07_avaliacao_validacao/robustez_sensores_1_22'
    paths={}
    for t,folder,prefix in [('D1','04_ablacao_classicos','politica_ablacao'),('D2','05_ablacao_lstm','politica_ablacao'),('C','03_avaliacao_comparativa','politica_robustez')]:
        filename=f'{prefix}_SKAB_1_22_{t}.json'
        path=base/folder/'consolidado' if t=='D2' else base/folder
        if not (path/filename).is_file():
            cand=[p for p in base.glob(folder+'_*') if (p/filename).is_file()]
            assert len(cand)==1, (folder,cand)
            path=cand[0]
        paths[t]=path
    out=base/'06_comparacao_ablacao'
if out.exists(): out=out.with_name(out.name+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))

def raw(t,name):
    return archives[t].read(name) if local else (paths[t]/name).read_bytes()

def csv(t,name): return pd.read_csv(io.BytesIO(raw(t,f'{name}_SKAB_1_22_{t}.csv')))
def policy(t): return json.loads(raw(t,f'politica_{"robustez" if t=="C" else "ablacao"}_SKAB_1_22_{t}.json'))

def close(a,b): np.testing.assert_allclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),atol=1e-8,rtol=0,equal_nan=True)
pol={t:policy(t) for t in ['D1','D2','C']}
for t,p in pol.items():
    assert p['cenario']=='B' and p['particao']=='validation' and p['percentil']==95 and p['janela_observacoes']==60
    assert not p['teste_utilizado'] and not p['persistencia_temporal']
    assert p['hashes_avaliador']==pol['C']['hashes_avaliador']
    assert p['avaliacoes_temporais_OK']=={'D1':72,'D2':18,'C':170}[t]
if not local:
    for name,h in pol['C']['hashes_avaliador'].items():
        assert hashlib.sha256((raiz/'01_pacote_extraido/SKAB_V1_SHARED/03_Evaluation'/name).read_bytes()).hexdigest()==h
print('Politicas e hashes de referencia conferidos')
rob=csv('C','metricas_robustez_consolidadas').rename(columns={'Intervencao':'Condicao'})
assert len(rob)==170 and rob.Status.eq('OK').all() and not rob.duplicated(C).any()
ref=rob[rob.Condicao.eq('Referencia')].set_index(['Modelo','Regime'])
assert len(ref)==10
metas=None; abl=[]; eventos=[]; audits=[]
for t,n in [('D1',72),('D2',18)]:
    m=csv(t,'metricas_ablacao').rename(columns={'Sensor_retirado':'Sensor'})
    p=csv(t,'previsoes_ablacao').rename(columns={'Sensor_retirado':'Sensor'})
    ev=csv(t,'eventos_temporais').rename(columns={'Sensor_retirado':'Sensor'})
    assert len(m)==n and len(p)==n*7661 and len(ev)==n*7 and m.Status_ADD_NAB.eq('OK').all()
    assert not p.duplicated(K+ID).any() and not m.duplicated(K).any()
    assert np.isfinite(p[['y_score','Limiar']]).all().all() and np.array_equal(p.y_pred,(p.y_score>p.Limiar).astype(int))
    mi=m.set_index(K); ei=ev.set_index(K+['experiment'])
    a=np.load(io.BytesIO(raw(t,f'scores_treino_SKAB_1_22_{t}.npz')),allow_pickle=False)
    for key,g in p.groupby(K):
        g=g.sort_values(ID); assert len(g)==7661 and g.y_true.sum()==2674 and g.changepoint.sum()==28
        meta=g[ID+['datetime','y_true','changepoint','Familia','linhas_preenchidas']].reset_index(drop=True)
        if metas is None: metas=meta
        else: pd.testing.assert_frame_equal(metas,meta)
        y=g.y_true; pred=g.y_pred; score=g.y_score; r=mi.loc[key]
        tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
        close([tp,tn,fp,fn,f1_score(y,pred),average_precision_score(y,score),roc_auc_score(y,score),matthews_corrcoef(y,pred),100*fp/(tn+fp),100*fn/(tp+fn)],r[['TP','TN','FP','FN','F1','average_precision','ROC_AUC','MCC','FAR_pct','MAR_pct']])
        assert g.Limiar.nunique()==1
        close([g.Limiar.iloc[0],pred.sum()],[r.Limiar,r.Sinalizadas])
        if key[-1]=='Nenhum': close(r[CORE],ref.loc[key[:2],CORE])
        else:
            prefix=f'{key[1]}__{key[2]}' + (f'__{key[0]}' if t=='D1' else '')
            st=a[prefix+'__scores']; assert np.isfinite(st).all()
            close([np.percentile(st,95),float(a[prefix+'__limiar'])],[r.Limiar,r.Limiar])
        for exp,h in g.groupby('experiment'):
            yy=h.y_true.to_numpy(); pp=h.y_pred.to_numpy(); cp=np.flatnonzero(h.changepoint.to_numpy()); dt=pd.DatetimeIndex(pd.to_datetime(h.datetime)); hit=np.flatnonzero((yy==1)&(pp==1)); f=(yy==0)&(pp==1); er=ei.loc[key+(exp,)]
            close([len(hit), (dt[hit[0]]-dt[cp[0]]).total_seconds() if len(hit) else np.nan,(f & ~np.r_[False,f[:-1]]).sum(),(yy==0).sum()],er[['TP_evento','Atraso_s','Episodios_falsos','Exposicao_normal_s']])
        eg=ev.loc[(ev.Modelo==key[0])&(ev.Regime==key[1])&(ev.Sensor==key[2])]
        close([eg.Evento_detectado.sum(),eg.Atraso_s.mean(),eg.Episodios_falsos.sum(),eg.Episodios_falsos.sum()*86400/4987],r[['Eventos_detectados','Atraso_medio_s','Episodios_falsos','FA_dia']])
        audits.append(dict(zip(K,key),Fonte=t,Metricas_pontuais_OK=True,Eventos_OK=True,Referencia_OK=key[-1]=='Nenhum',P95_recalculado=key[-1]!='Nenhum'))
    abl.append(m[m.Sensor.ne('Nenhum')][K+CORE].assign(Condicao='Ablacao_efetiva'))
    eventos.append(ev[ev.Sensor.ne('Nenhum')].assign(Condicao='Ablacao_efetiva'))
    print(t,':',n,'configuracoes auditadas')
allm=pd.concat([rob[C+CORE],*abl],ignore_index=True)
expected={(m,r,s,c) for m in MODELOS for r in REGIMES for s in SENSORES for c in COND}|{(m,r,'Nenhum','Referencia') for m in MODELOS for r in REGIMES}
assert len(allm)==250 and not allm.duplicated(C).any() and set(allm[C].itertuples(index=False,name=None))==expected
allm['Sinalizadas_pct']=100*allm.Sinalizadas/allm.n_samples
allm['Sensores_entrada']=np.where(allm.Condicao.eq('Ablacao_efetiva'),7,8)
allm['Novo_treinamento']=allm.Condicao.eq('Ablacao_efetiva')
for metric in MET:
    allm['Referencia__'+metric]=[ref.loc[(m,r),metric] for m,r in zip(allm.Modelo,allm.Regime)]
    allm['Delta__'+metric]=allm[metric]-allm['Referencia__'+metric]
for n,metric in [('Perda_F1','F1'),('Perda_AP','average_precision'),('Perda_MCC','MCC'),('Perda_NAB','NAB_Standard')]: allm[n]=-allm['Delta__'+metric]
allm['Aumento_FAR_pp']=allm.Delta__FAR_pct
impact=allm[allm.Condicao.ne('Referencia')].copy()
D=['Perda_F1','Perda_AP','Perda_MCC','Aumento_FAR_pp','Perda_NAB']
summary=impact.groupby(['Modelo','Regime','Condicao'],as_index=False).agg(**{c+'_media':(c,'mean') for c in D},F1_medio=('F1','mean'),AP_media=('average_precision','mean'),MCC_medio=('MCC','mean'),FAR_medio_pct=('FAR_pct','mean'),NAB_medio=('NAB_Standard','mean'),Eventos_detectados_media=('Eventos_detectados','mean'),Saturacoes_positivas=('Saturacao_positiva','sum'),Saturacoes_negativas=('Saturacao_negativa','sum'),Sensores=('Sensor','nunique'))
assert len(summary)==30 and summary.Sensores.eq(8).all()
pairs=impact.pivot(index=K,columns='Condicao',values=MET+['Saturacao_positiva','Saturacao_negativa']); pairs.columns=[f'{c}__{v}' for v,c in pairs.columns]; pairs=pairs.reset_index(); assert len(pairs)==80
for c in COND[:2]:
    for metric in ['F1','average_precision','MCC','FAR_pct','NAB_Standard']:
        pairs[f'Delta_ablacao_vs_{c}__{metric}']=pairs[f'Ablacao_efetiva__{metric}'].astype(float)-pairs[f'{c}__{metric}'].astype(float)
# Casos de saturacao operacional e recuperacao apos novo ajuste.
sat=impact[impact.Saturacao_positiva|impact.Saturacao_negativa].copy()
sat=sat.merge(impact[impact.Condicao.eq('Ablacao_efetiva')][K+['Saturacao_positiva','Saturacao_negativa','FAR_pct','F1','MCC','NAB_Standard']],on=K,how='left',validate='many_to_one',suffixes=('','__ablacao'))
# Sensores agregados com pesos iguais, sem estimativa de prevalencia industrial.
sens=impact.groupby(['Sensor','Condicao'],as_index=False)[D].mean()
# Comparacao dos eventos somente nos campos comuns.
re=csv('C','eventos_temporais').rename(columns={'Sensor':'Sensor','Intervencao':'Condicao'})
ecols=C+['experiment','Evento_detectado','TP_evento','Atraso_s','Alarme_ja_ativo_CP1','Episodios_falsos','Exposicao_normal_s']
all_ev=pd.concat([re[ecols],*[e[ecols] for e in eventos]],ignore_index=True)
assert len(all_ev)==1750 and not all_ev.duplicated(C+['experiment']).any()
out.mkdir(parents=True,exist_ok=False)
for name,df in [('metricas_consolidadas',allm),('impacto_intervencoes',impact),('resumo_modelos',summary),('comparacao_pareada',pairs),('resumo_sensores',sens),('saturacoes',sat),('eventos_temporais',all_ev),('auditoria_ablacao',pd.DataFrame(audits))]:
    df.to_csv(out/f'{name}_{T}.csv',index=False)
# Mesma escala para os tres tipos de intervencao dentro de cada figura.
for metric in D:
    vmax=max(float(impact[metric].abs().max()),1e-8)
    fig,axs=plt.subplots(3,1,figsize=(15,16),constrained_layout=True)
    for ax,c in zip(axs,COND):
        mat=impact[impact.Condicao.eq(c)].pivot(index=['Modelo','Regime'],columns='Sensor',values=metric).reindex(index=pd.MultiIndex.from_product([MODELOS,REGIMES]),columns=SENSORES)
        im=ax.imshow(mat.to_numpy(),cmap='RdBu_r',vmin=-vmax,vmax=vmax,aspect='auto')
        ax.set_title(c); ax.set_yticks(range(10),[f'{m} | {r}' for m,r in mat.index]); ax.set_xticks(range(8),SENSORES,rotation=25,ha='right')
        for i in range(10):
            for j in range(8):
                v=mat.iloc[i,j]; ax.text(j,i,f'{v:.3f}',ha='center',va='center',fontsize=8,color='white' if abs(v)>.65*vmax else 'black')
    fig.colorbar(im,ax=axs,shrink=.65,label=metric); fig.suptitle(f'SKAB — {metric} (positivo = deterioracao)'); fig.savefig(out/f'{metric}_{T}.png',dpi=300); plt.close(fig)
polout={'dataset':'SKAB V1','cenario':'B','particao':'validation','etapa':'1.22.D.3','configuracoes_totais':250,'referencias':10,'intervencoes_operacionais':160,'ablacoes':80,'previsoes_ablacao_auditadas':689490,'avaliacoes_pontuais_ablacao_recalculadas':90,'limiares_novos_recalculados':80,'avaliacoes_ADD_NAB_reutilizadas':250,'novo_treinamento':False,'nova_inferencia':False,'teste_utilizado':False,'modelo_final_selecionado':False,'sensores_finais_selecionados':False,'janela_observacoes':60,'percentil':95,'hashes_avaliador':pol['C']['hashes_avaliador'],'hashes_entradas':{t:hashlib.sha256(raw(t,f'metricas_{"robustez_consolidadas" if t=="C" else "ablacao"}_SKAB_1_22_{t}.csv')).hexdigest() for t in pol},'limitacoes':['ADD/NAB reutilizados, nao recalculados','Predicoes operacionais auditadas anteriormente na etapa C; nao recarregadas','Ablacao altera dimensionalidade, ajuste e limiar simultaneamente','Comparacao exploratoria na validacao, pesos iguais entre sensores','FA/dia equivalente com exposicao nominal em segundos; nao dias reais de operacao','Sem inferencia causal nem escolha definitiva de sensor']}
(out/f'politica_comparacao_{T}.json').write_text(json.dumps(polout,indent=2,ensure_ascii=False),encoding='utf-8')
zip_path=out.parent/'Resultados_SKAB_1_22_D3_Comparacao_Ablacao.zip'
if zip_path.exists(): zip_path=zip_path.with_name(zip_path.stem+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.zip')
with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(out.iterdir()): z.write(p,p.name)
with zipfile.ZipFile(zip_path) as z: assert z.testzip() is None and len(z.namelist())==14
print('ETAPA 1.22.D.3 CONCLUIDA | 250 configuracoes | 80 comparacoes pareadas | 1750 eventos')
print('ZIP:',zip_path)
print(summary.round(4).to_string(index=False))
if not local: files.download(str(zip_path))

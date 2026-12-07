"""Freeze dos 10 detectores de referencia do cenario B, antes do teste.
Nao abre CSV bruto de teste, nao ajusta modelos, nao recalibra limiares.
"""
from pathlib import Path
import hashlib, json, zipfile, io, os
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, average_precision_score, matthews_corrcoef, precision_recall_curve, auc

ROOT=Path('/content/drive/MyDrive/Processamento_IA_Trabalho_C2/SKAB_V1_C2')
MODELOS=['Isolation_Forest','PCA_T2','PCA_SPE','One_Class_SVM','LSTM_Autoencoder']
REGIMES=['Original','Normal']
SENSORES=['Accelerometer1RMS','Accelerometer2RMS','Current','Pressure','Temperature','Thermocouple','Voltage','Volume Flow RateRMS']
ID=['experiment','row_id']; K=['Modelo','Regime']

def check(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def readj(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def locate(p, names):
    cand=[q for q in [p,*sorted(p.parent.glob(p.name+'_*'))] if all((q/n).is_file() for n in names)]
    if p in cand: return p
    check(len(cand)==1,f'Pasta ausente ou ambigua: {p}; candidatas: {cand}; esperados: {names}')
    return cand[0]
def near(a,b,msg):
    check(np.allclose(a,b,atol=1e-8,rtol=1e-8,equal_nan=True),msg)

def audit_validation(pred,met,ref):
    """Recalcula metricas de referencia, nao realiza inferencias."""
    check(len(pred)==76610 and not pred.duplicated(K+ID).any(),'Previsoes duplicadas ou cobertura incorreta')
    check(len(met)==len(ref)==10 and not met.duplicated(K).any() and not ref.duplicated(K).any(),'Referencias incorretas')
    mi=met.set_index(K); ri=ref.set_index(K); expected={(m,r) for m in MODELOS for r in REGIMES}
    check(set(mi.index)==set(ri.index)==set(pred.groupby(K).groups)==expected,'Configuracoes inesperadas')
    rows=[]; ids=None
    for key,g in pred.groupby(K):
        g=g.sort_values(ID); y=g.y_true.to_numpy(); p=g.y_pred.to_numpy(); s=g.y_score.to_numpy(); lim=float(ri.loc[key,'Limiar'])
        check(len(g)==7661 and set(y)=={0,1} and set(p)<= {0,1} and y.sum()==2674 and g.changepoint.sum()==28 and np.isfinite(s).all(),'Dados invalidos: '+str(key))
        md=g[ID+['datetime','y_true','changepoint']].reset_index(drop=True)
        if ids is None: ids=md
        else: pd.testing.assert_frame_equal(ids,md)
        check(np.array_equal(p,(s>lim).astype(int)),f'Limiar nao reproduz previsoes: {key}')
        tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel(); pr,rc,_=precision_recall_curve(y,s)
        vals=dict(TP=tp,TN=tn,FP=fp,FN=fn,F1=f1_score(y,p),average_precision=average_precision_score(y,s),MCC=matthews_corrcoef(y,p),FAR_pct=100*fp/(fp+tn),MAR_pct=100*fn/(fn+tp),AUC_PR_trapezoidal=auc(rc,pr))
        for c,v in vals.items():
            near(v,float(mi.loc[key,c]),f'Metrica divergente {key}: {c}')
            if c in ri: near(v,float(ri.loc[key,c]),f'Referencia divergente {key}: {c}')
        rows.append(dict(zip(K,key),Limiar_referencia=lim,**vals))
    return pd.DataFrame(rows),ids

def main(root=ROOT,download=True):
    root=Path(root); R=root/'02_resultados_C2'; M=R/'06_modelos_nao_supervisionados'; N=R/'08_experimento_normal'; V=R/'07_avaliacao_validacao'; P=root/'01_pacote_extraido/SKAB_V1_SHARED'; E=P/'03_Evaluation'; PR=P/'02_Protocol'
    inventory={}
    def add(p,role):
        p=Path(p);check(p.is_file(),f'Arquivo nao encontrado: {p}'); rel=p.relative_to(root).as_posix(); inventory[rel]={'arquivo':rel,'funcao':role,'sha256':sha(p),'bytes':p.stat().st_size};return rel
    # Apenas documentos de protocolo, modelos e artefatos de treino/validacao.
    for name in ['SKAB_V1_split_manifest.csv','SKAB_V1_B_split_manifest.csv','SKAB_V1_A_split_manifest.csv','SKAB_V1_partition_lock.json','SKAB_V1_protocol_config.json']:
        add(PR/name,'protocolo')
    lock=readj(E/'SKAB_V1_metric_lock.json');check(lock['metric_status']=='frozen','Avaliador nao congelado')
    add(E/'SKAB_V1_metric_lock.json','protocolo')
    for name in ['SKAB_V1_evaluation.py','SKAB_V1_official_metrics.py','SKAB_V1_metric_config.json']:
        rel=add(E/name,'avaliador'); check(inventory[rel]['sha256']==lock['products'][name],f'Hash oficial divergente: {name}')
    man=pd.read_csv(PR/'SKAB_V1_split_manifest.csv'); man=man[man.scenario.eq('B')].copy()
    groups={s:set(man.loc[man.split.eq(s),'experiment']) for s in ['train','validation','test']}
    check(tuple(map(len,groups.values()))==(20,7,7) and sum(map(len,groups.values()))==len(set.union(*groups.values())),'Particoes B incorretas')
    man['n']=man.end_row_exclusive-man.start_row
    check(man.groupby('split').n.sum().to_dict()=={'train':21805,'validation':7661,'test':7935},'Contagens do manifesto divergentes')
    # Preparacao original e normal. NPZs de normalizacao e janelas ja existentes.
    for path in ['03_normalizacao/parametros_normalizacao_SKAB_1_5.npz','03_normalizacao/politica_normalizacao_SKAB_1_5.json','02_preparacao_temporal/politica_temporal_SKAB_1_4.json','04_janelas_normalizadas/politica_janelas_SKAB_1_6.json','05_cobertura_integral/politica_cobertura_SKAB_1_7.json','04_janelas_normalizadas/janelas_treino_SKAB_1_6.npz','05_cobertura_integral/janelas_validacao_integral_SKAB_1_7.npz','05_cobertura_integral/metadados_validacao_integral_SKAB_1_7.csv']:
        add(R/path,'preparacao_original')
    prep=locate(N/'01_preparacao_1_20_B',['dados_pontuais_normal_SKAB_1_20_B.npz','politica_preparacao_normal_SKAB_1_20_B.json'])
    for name in ['dados_pontuais_normal_SKAB_1_20_B.npz','janelas_treino_normal_SKAB_1_20_B.npz','janelas_validacao_normal_SKAB_1_20_B.npz','politica_preparacao_normal_SKAB_1_20_B.json','parametros_normalizacao_SKAB_1_20_B.csv']:
        add(prep/name,'preparacao_normal')
    pp=readj(prep/'politica_preparacao_normal_SKAB_1_20_B.json');check(pp['janelas_com_anomalias']==0 and pp['alinhamento_causal'] and not pp['teste_aberto'],'Politica normal invalida')
    val=locate(N/'04_avaliacao_comparativa_1_20_E',['previsoes_avaliadas_SKAB_1_20_E.csv','metricas_gerais_SKAB_1_20_E.csv','politica_avaliacao_SKAB_1_20_E.json'])
    rob=locate(V/'robustez_sensores_1_22/03_avaliacao_comparativa',['metricas_robustez_consolidadas_SKAB_1_22_C.csv','politica_robustez_SKAB_1_22_C.json'])
    for n in ['previsoes_avaliadas_SKAB_1_20_E.csv','metricas_gerais_SKAB_1_20_E.csv','politica_avaliacao_SKAB_1_20_E.json','eventos_temporais_SKAB_1_20_E.csv','metricas_ADD_NAB_SKAB_1_20_E.csv']:
        add(val/n,'validacao_referencia')
    for n in ['metricas_robustez_consolidadas_SKAB_1_22_C.csv','politica_robustez_SKAB_1_22_C.json']: add(rob/n,'validacao_referencia')
    for pol in [readj(val/'politica_avaliacao_SKAB_1_20_E.json'),readj(rob/'politica_robustez_SKAB_1_22_C.json')]:
        check(pol['cenario']=='B' and pol['particao']=='validation' and pol['percentil']==95 and not pol['teste_utilizado'] and not pol['persistencia_temporal'],'Politica de referencia divergente')
    pred=pd.read_csv(val/'previsoes_avaliadas_SKAB_1_20_E.csv');met=pd.read_csv(val/'metricas_gerais_SKAB_1_20_E.csv');ref=pd.read_csv(rob/'metricas_robustez_consolidadas_SKAB_1_22_C.csv');ref=ref[ref.Intervencao.eq('Referencia')]
    aud,ids=audit_validation(pred,met,ref);check(set(ids.experiment)==groups['validation'],'Validacao nao coincide com manifesto')
    for row in man[man.split.eq('validation')].itertuples():
        check(np.array_equal(ids.loc[ids.experiment.eq(row.experiment),'row_id'].to_numpy(),np.arange(row.start_row,row.end_row_exclusive)),f'Cobertura de {row.experiment} incorreta')
    print('10 referencias e 76610 previsoes de validacao conferidas')
    # Arquivos originais e normais, sem carregar os estimadores.
    orig_specs=[('Isolation_Forest','isolation_forest_1_8','modelo_isolation_forest_SKAB_1_8.joblib','politica_IF_SKAB_1_8.json','scores_treinamento_IF_SKAB_1_8.npz','scores',2054),('PCA_T2','pca_t2_spe_1_10','modelos_PCA_SKAB_1_10.joblib','politica_PCA_SKAB_1_10.json','scores_treinamento_PCA_SKAB_1_10.npz','t2',21805),('PCA_SPE','pca_t2_spe_1_10','modelos_PCA_SKAB_1_10.joblib','politica_PCA_SKAB_1_10.json','scores_treinamento_PCA_SKAB_1_10.npz','spe',21805),('One_Class_SVM','one_class_svm_1_12','modelo_OCSVM_SKAB_1_12.joblib','politica_OCSVM_SKAB_1_12.json','scores_treinamento_OCSVM_SKAB_1_12.npz','scores',2054),('LSTM_Autoencoder','lstm_autoencoder_1_14','modelo_LSTM_SKAB_1_14.keras','politica_LSTM_SKAB_1_14.json','scores_treinamento_LSTM_SKAB_1_14.npz','scores',2054)]
    specs=[]
    for model,folder,m,p,s,key,n in orig_specs:
        d=locate(M/folder,[m,p,s]);specs.append((model,'Original',d,m,p,s,key,n))
    m='modelos_classicos_normais_SKAB_1_20_C.joblib';p='politica_classicos_normais_SKAB_1_20_C.json';s='scores_treino_normal_SKAB_1_20_C.npz';d=locate(N/'02_classicos_1_20_C',[m,p,s])
    for model,key,n in [('Isolation_Forest','scores_if',1204),('PCA_T2','scores_t2',14176),('PCA_SPE','scores_spe',14176),('One_Class_SVM','scores_ocsvm',1204)]: specs.append((model,'Normal',d,m,p,s,key,n))
    m='modelo_LSTM_Normal_SKAB_1_20_D.keras';p='politica_LSTM_Normal_SKAB_1_20_D.json';s='scores_treinamento_LSTM_Normal_SKAB_1_20_D.npz';d=locate(N/'03_lstm_1_20_D',[m,p,s]);specs.append(('LSTM_Autoencoder','Normal',d,m,p,s,'scores',1204))
    cfg=[]; ai=aud.set_index(K)
    for model,reg,d,m,p,s,key,n in specs:
        mr=add(d/m,'modelo');pr=add(d/p,'politica_modelo');sr=add(d/s,'scores_treino');pol=readj(d/p)
        check(not pol.get('teste_utilizado',False),f'Politica indica uso de teste: {p}')
        with np.load(d/s,allow_pickle=False) as z:
            st=np.asarray(z[key],dtype=float);check(st.shape==(n,) and np.isfinite(st).all(),f'Scores de treino invalidos: {s}:{key}'); q=float(np.percentile(st,95))
            # O limiar da politica e prioritario quando presente; senao, usa a referencia auditada.
            if reg=='Normal' and model!='LSTM_Autoencoder': lim=float(pol['limiares'][model])
            elif model in ['PCA_T2','PCA_SPE']: lim=float(ai.loc[(model,reg),'Limiar_referencia'])
            else: lim=float(pol['limiar'])
            near(q,lim,f'P95 divergente: {model} {reg}')
            near(lim,ai.loc[(model,reg),'Limiar_referencia'],f'Limiar de referencia divergente: {model} {reg}')
            gg=pred[(pred.Modelo==model)&(pred.Regime==reg)];check(np.array_equal(gg.y_pred,(gg.y_score>lim).astype(int)),f'Predicoes divergentes com limiar congelado: {model} {reg}')
        cfg.append(dict(Modelo=model,Regime=reg,Arquivo_modelo=mr,Arquivo_politica=pr,Arquivo_scores=sr,Chave_scores=key,N_scores_treino=n,Limiar=lim,P95_recalculado=q,Percentil=95,Janela_observacoes=1 if model.startswith('PCA_') else 60,Sensores=8,Escopo='principal_pergunta_C2' if reg=='Normal' else 'comparador_sem_selecao_rotulos'))
        print('Congelado:',model,reg,'P95:',format(lim,'.15g'))
    config=pd.DataFrame(cfg).sort_values(K).reset_index(drop=True)
    inv=pd.DataFrame(inventory.values()).sort_values('arquivo').reset_index(drop=True)
    add_script=Path(__file__)
    policy={'etapa':'1.28','dataset':'SKAB V1','cenario':'B','configuracoes':10,'modelos':MODELOS,'regimes':REGIMES,'sensores':SENSORES,'selecionados':'todas as referencias 1.20.E, 8 sensores, P95; sem escolher vencedores pelo teste','principal':'Normal: selecao normal assistida pelos rotulos de treino; ajuste nao supervisionado','comparador':'Original: sem selecao por rotulos; treino pode conter anomalias','alternativas':'ablação, janela alternativa, ensemble e sensibilidade permanecem exploratorios','janelas_temporais':60,'janela_PCA':1,'passo_inferencia':1,'reinicio_lacuna_maior_s':2,'preenchimento':'repetir primeira medicao do segmento','alinhamento':'ultima observacao, causal','regra_predicao':'score > limiar','persistencia_temporal':False,'normalizacao':'usar parametros salvos por regime; nenhum ajuste no teste','metricas':'F1, FAR, MAR, AP, AUC-PR trapezoidal, MCC, ROC-AUC, cobertura, eventos, atraso CP1, FA/dia equivalente, ADD/NAB oficiais','criterio_antecedencia':'janela anterior de 60s, alarme continuo ate CP1, lacuna maxima 2s; candidato, nao precursor comprovado; alarmes em rotulos normais contam como FP','teste_utilizado':False,'teste_pristine_blind':False,'novos_treinamentos':False,'particoes':{s:sorted(g) for s,g in groups.items()},'n_linhas':{'train':21805,'validation':7661,'test':7935},'hashes':{r.arquivo:r.sha256 for r in inv.itertuples()},'sha256_script':sha(add_script),'limitacoes':['Hashes registram o estado atual, nao demonstram identidade com todas as versoes historicas','Nenhuma inferencia executada nesta etapa; reproducao integral em validacao antes da inferencia no teste','Rotulos globais ja inspecionados durante EDA e particionamento, conforme protocolo','Cenario A somente apos congelamento e sem ajuste cruzado','C1 deve usar as mesmas particoes, cobertura e avaliador']}
    out=V/'congelamento_cenario_B_1_28'; out.mkdir(parents=True,exist_ok=True)
    payload={'configuracoes_SKAB_1_28.csv':config.to_csv(index=False).encode(),'inventario_hashes_SKAB_1_28.csv':inv.to_csv(index=False).encode(),'auditoria_validacao_SKAB_1_28.csv':aud.merge(config[K+['Limiar','P95_recalculado']],on=K,validate='one_to_one').to_csv(index=False).encode(),'politica_congelamento_SKAB_1_28.json':json.dumps(policy,indent=2,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()}
    # Nao sobrescrever congelamento anterior nem aceitar mudanca silenciosa.
    for name,content in payload.items():
        f=out/name
        if f.exists(): check(f.read_bytes()==content,f'Congelamento existente diverge: {f}. Nao sobrescrever.')
    for name,content in payload.items():
        f=out/name
        if not f.exists(): f.write_bytes(content)
    zip_path=out/'Resultados_SKAB_1_28_Congelamento_Cenario_B.zip'
    with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name in payload: z.write(out/name,name)
    print(f'ETAPA 1.28 CONCLUIDA | {len(config)} configuracoes | {len(inv)} arquivos de entrada com SHA256 | 76610 previsoes de validacao auditadas | teste nao aberto')
    print('ZIP:',zip_path)
    if download:
        from google.colab import files
        files.download(str(zip_path))
    return zip_path

if __name__=='__main__':
    from google.colab import drive
    if not Path('/content/drive/MyDrive').is_dir(): drive.mount('/content/drive',timeout_ms=180000)
    main()

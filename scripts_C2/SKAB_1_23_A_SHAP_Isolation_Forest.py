"""SKAB V1 / C2 / B — 1.23.A: SHAP no score do Isolation Forest.
Sem ajuste de modelos, sem teste. Executar via runpy no Colab.
"""
from pathlib import Path
import datetime, hashlib, json, zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

T = 'SKAB_1_23_A'
SEED = 42
N_BG = 16
N_GLOBAL = 20  # por experimento, mesma amostra nos dois regimes
N_PERM = 3
SENSORES = ['Accelerometer1RMS','Accelerometer2RMS','Current','Pressure',
            'Temperature','Thermocouple','Voltage','Volume Flow RateRMS']
EST = ['media','mediana','desvio_padrao','ultimo_valor','diferenca_fim_inicio','variacao_media_absoluta']
NOMES = [f'{e}__{s}' for e in EST for s in SENSORES]
ID = ['experiment','row_id']
REGIMES = ['Original','Normal']


def ler_json(p):
    return json.loads(p.read_text(encoding='utf-8'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def localizar_pasta(p, nome):
    if (p/nome).is_file():
        return p
    cand = sorted(q for q in p.parent.glob(p.name+'_*') if (q/nome).is_file())
    if len(cand) != 1:
        raise RuntimeError(f'Pasta nao identificada de forma unica: {p}; candidatas: {cand}')
    return cand[0]


def localizar_objeto(obj, classe):
    encontrados, vistos = [], set()
    def visitar(x):
        if id(x) in vistos: return
        vistos.add(id(x))
        if isinstance(x, classe): encontrados.append(x)
        if isinstance(x, dict):
            for v in x.values(): visitar(v)
        elif isinstance(x, (list,tuple)):
            for v in x: visitar(v)
        elif hasattr(x, 'named_steps'): visitar(dict(x.named_steps))
    visitar(obj)
    assert len(encontrados)==1, (classe.__name__,len(encontrados))
    return encontrados[0]


def atributos(X):
    X = np.asarray(X,dtype=np.float64)
    assert X.ndim==3 and X.shape[1:]==(60,8)
    F = np.concatenate([X.mean(axis=1),np.median(X,axis=1),X.std(axis=1,ddof=0),
                        X[:,-1,:],X[:,-1,:]-X[:,0,:],np.abs(np.diff(X,axis=1)).mean(axis=1)],axis=1)
    assert F.shape==(len(X),48) and np.isfinite(F).all()
    return F


def score(modelo, X):
    return -modelo.score_samples(np.asarray(X,dtype=np.float64))


def explicar(modelo, background, entrada, shap):
    # O wrapper explica exatamente o score utilizado no C2, nao o comprimento de caminho.
    f = lambda x: score(modelo,x)
    masker = shap.maskers.Independent(background,max_samples=len(background))
    explainer = shap.PermutationExplainer(f, masker, feature_names=NOMES, seed=SEED)
    result = explainer(entrada, max_evals=N_PERM*(2*len(NOMES)+1), batch_size=1024, silent=True)
    phi = np.asarray(result.values,dtype=float)
    base = np.asarray(result.base_values,dtype=float).reshape(-1)
    assert phi.shape==entrada.shape and len(base)==len(entrada)
    assert np.isfinite(phi).all() and np.isfinite(base).all()
    esperado = float(f(background).mean())
    np.testing.assert_allclose(base,esperado,rtol=0,atol=1e-7)
    erro = np.abs(base+phi.sum(axis=1)-f(entrada))
    assert erro.max() < 1e-7, f'Erro de aditividade: {erro.max()}'
    return phi,base,erro


def main():
    from google.colab import drive, files
    try:
        import shap
    except ImportError as exc:
        raise RuntimeError('Instale SHAP em uma celula com %pip install shap e execute novamente.') from exc
    if not Path('/content/drive/MyDrive').is_dir(): drive.mount('/content/drive',timeout_ms=180000)
    raiz=Path('/content/drive/MyDrive/Processamento_IA_Trabalho_C2/SKAB_V1_C2')
    R=raiz/'02_resultados_C2'; normal=R/'08_experimento_normal'
    base_rob=R/'07_avaliacao_validacao/robustez_sensores_1_22'
    D3=localizar_pasta(base_rob/'06_comparacao_ablacao','politica_comparacao_SKAB_1_22_D3.json')
    E=localizar_pasta(normal/'04_avaliacao_comparativa_1_20_E','previsoes_avaliadas_SKAB_1_20_E.csv')
    B=localizar_pasta(normal/'01_preparacao_1_20_B','janelas_treino_normal_SKAB_1_20_B.npz')
    C=localizar_pasta(normal/'02_classicos_1_20_C','modelos_classicos_normais_SKAB_1_20_C.joblib')
    pol=ler_json(D3/'politica_comparacao_SKAB_1_22_D3.json')
    assert pol['cenario']=='B' and pol['particao']=='validation' and pol['configuracoes_totais']==250
    assert not pol['teste_utilizado'] and not pol['modelo_final_selecionado']
    pacote=raiz/'01_pacote_extraido/SKAB_V1_SHARED'
    for nome,h in pol['hashes_avaliador'].items():
        assert sha(pacote/'03_Evaluation'/nome)==h, nome
    print('Politica D3 e hashes conferidos')
    man=pd.read_csv(pacote/'02_Protocol/SKAB_V1_split_manifest.csv')
    man=man[man.scenario.eq('B')]
    treino=set(man.loc[man.split.eq('train'),'experiment'])
    val=set(man.loc[man.split.eq('validation'),'experiment'])
    teste=set(man.loc[man.split.eq('test'),'experiment'])
    assert (len(treino),len(val),len(teste))==(20,7,7)
    assert not (treino&val or treino&teste or val&teste)
    # Leitura somente dos NPZ de treino e validacao, e dos resultados ja avaliados.
    ref=pd.read_csv(E/'previsoes_avaliadas_SKAB_1_20_E.csv')
    ref=ref[ref.Modelo.eq('Isolation_Forest')].copy()
    assert len(ref)==2*7661 and not ref.duplicated(['Regime']+ID).any()
    met=pd.read_csv(D3/'metricas_consolidadas_SKAB_1_22_D3.csv')
    met=met[met.Modelo.eq('Isolation_Forest')&met.Condicao.eq('Referencia')].set_index('Regime')
    assert len(met)==2
    p_if=R/'06_modelos_nao_supervisionados/isolation_forest_1_8'
    p_orig=p_if/'modelo_isolation_forest_SKAB_1_8.joblib'
    p_norm=C/'modelos_classicos_normais_SKAB_1_20_C.joblib'
    obj=joblib.load(p_orig); objn=joblib.load(p_norm)
    assert objn['config_atributos_if']['ordem']=='estatistica'
    modelos={'Original':(localizar_objeto(obj,IsolationForest),localizar_objeto(obj,StandardScaler)),
             'Normal':(objn['isolation_forest'],objn['scaler_if'])}
    fontes={'Original':(R/'04_janelas_normalizadas/janelas_treino_SKAB_1_6.npz',R/'05_cobertura_integral/janelas_validacao_integral_SKAB_1_7.npz',2054),
            'Normal':(B/'janelas_treino_normal_SKAB_1_20_B.npz',B/'janelas_validacao_normal_SKAB_1_20_B.npz',1204)}
    meta=pd.read_csv(R/'05_cobertura_integral/metadados_validacao_integral_SKAB_1_7.csv',usecols=ID+['linhas_preenchidas'])
    assert len(meta)==7661 and not meta.duplicated(ID).any()
    assert meta.linhas_preenchidas.gt(0).sum()==720
    # Amostra global: sorteio fixo por experimento, sem usar classe ou score.
    rng=np.random.default_rng(SEED)
    universo=ref[ref.Regime.eq('Original')][ID].sort_values(ID)
    amostra=pd.concat([g.iloc[np.sort(rng.choice(len(g),N_GLOBAL,replace=False))] for _,g in universo.groupby('experiment')],ignore_index=True)
    assert len(amostra)==140 and not amostra.duplicated(ID).any()
    amostra['Amostra_global']=True
    aud=[]; preparados={}; backgrounds=[]; casos=[]
    # Primeiro, reproduzir TODOS os scores de treino e validacao dos dois modelos.
    for regime in REGIMES:
        pt,pv,nt=fontes[regime]; model,scaler=modelos[regime]
        assert model.n_features_in_==48 and scaler.n_features_in_==48
        assert len(model.estimators_)==300 and model.max_samples_==256
        assert model.random_state==42
        assert np.all(np.asarray(scaler.n_samples_seen_)==nt)
        with np.load(pt,allow_pickle=False) as a:
            assert a['sensores'].astype(str).tolist()==SENSORES
            Xt=a['X']; et=a['experimentos'].astype(str); ini=a['inicio']; fim=a['fim']
        assert Xt.shape==(nt,60,8) and set(et)<=treino and np.all(fim-ini+1==60)
        assert not pd.DataFrame({'experiment':et,'inicio':ini,'fim':fim}).duplicated().any()
        with np.load(pv,allow_pickle=False) as a:
            assert a['sensores'].astype(str).tolist()==SENSORES
            Xv=a['X']; ids=pd.DataFrame({'experiment':a['experimentos'].astype(str),'row_id':a['row_id']})
        assert Xv.shape==(7661,60,8) and set(ids.experiment)==val and not ids.duplicated(ID).any()
        Ft=scaler.transform(atributos(Xt)); Fv=scaler.transform(atributos(Xv))
        st=score(model,Ft); sv=score(model,Fv)
        lim=float(met.loc[regime,'Limiar']); p95=float(np.percentile(st,95))
        np.testing.assert_allclose(p95,lim,rtol=0,atol=1e-8)
        arq_st=(p_if/'scores_treinamento_IF_SKAB_1_8.npz' if regime=='Original' else C/'scores_treino_normal_SKAB_1_20_C.npz')
        with np.load(arq_st,allow_pickle=False) as a:
            antigo=a['scores' if regime=='Original' else 'scores_if']
        np.testing.assert_allclose(st,antigo,atol=1e-8,rtol=0)
        tab=ids.merge(ref[ref.Regime.eq(regime)].drop(columns='Modelo'),on=ID,how='left',validate='one_to_one',indicator=True,sort=False)
        assert tab._merge.eq('both').all(); tab=tab.drop(columns='_merge')
        np.testing.assert_allclose(sv,tab.y_score,atol=1e-8,rtol=0)
        assert np.array_equal((sv>lim).astype(int),tab.y_pred)
        assert tab.y_true.sum()==2674 and tab.changepoint.sum()==28
        tab=tab.merge(meta,on=ID,validate='one_to_one',sort=False)
        assert tab[ID].equals(ids)
        tab['Limiar']=lim; tab['Score_reproduzido']=sv
        tab['Classe_resultado']=np.select([(tab.y_true==1)&(tab.y_pred==1),(tab.y_true==0)&(tab.y_pred==1),(tab.y_true==1)&(tab.y_pred==0)],['TP','FP','FN'],default='TN')
        tab=tab.merge(amostra,on=ID,how='left',validate='one_to_one',sort=False)
        assert tab[ID].equals(ids)
        tab['Amostra_global']=tab.Amostra_global.eq(True)
        # Casos locais adicionais: primeira deteccao, falso positivo de maior score,
        # falso negativo de menor score e verdadeiro negativo de menor score, se existirem.
        for exp,g in tab.groupby('experiment',sort=True):
            for classe in ['TP','FP','FN','TN']:
                h=g[g.Classe_resultado.eq(classe)]
                if h.empty: continue
                if classe=='TP': i=h.sort_values('row_id').index[0]; motivo='primeiro verdadeiro positivo'
                elif classe=='FP': i=h.sort_values(['y_score','row_id'],ascending=[False,True]).index[0]; motivo='maior score entre falsos positivos'
                else: i=h.sort_values(['y_score','row_id']).index[0]; motivo='menor score entre '+classe
                casos.append({'Regime':regime,'experiment':exp,'row_id':int(tab.loc[i,'row_id']),'Classe_resultado':classe,'Criterio':motivo})
        # Background fixo, aleatorio, exclusivamente do treino do proprio regime.
        bidx=np.sort(np.random.default_rng(SEED).choice(nt,N_BG,replace=False))
        bg=Ft[bidx]
        backgrounds.append(pd.concat([pd.DataFrame({'Regime':regime,'indice_janela':bidx,'experiment':et[bidx],'inicio':ini[bidx],'fim':fim[bidx],'score':st[bidx]}),pd.DataFrame(bg,columns=NOMES)],axis=1))
        aud.append({'Regime':regime,'Janelas_treino':nt,'Observacoes_validacao':len(tab),'Atributos':48,'P95_recalculado':p95,'Limiar_original':lim,'Erro_maximo_score_treino':float(np.max(np.abs(st-antigo))),'Erro_maximo_score_validacao':float(np.max(np.abs(sv-tab.y_score))),'Predicoes_identicas':True,'SHA256_modelo':sha(p_orig if regime=='Original' else p_norm)})
        preparados[regime]=(tab,Fv,bg)
        print(regime,'| scores treino e validacao reproduzidos | P95:',lim,flush=True)
    print('Iniciando SHAP (sem treinamento).',flush=True)
    casos=pd.DataFrame(casos)
    detalhe=[]; por_sensor=[]; atribuicoes=[]; familias=[]; import_at=[]; import_s=[]; figs=[]
    for regime in REGIMES:
        tab,Fv,bg=preparados[regime]; model,_=modelos[regime]
        c=casos[casos.Regime.eq(regime)][ID].assign(Caso_local=True)
        tab=tab.merge(c,on=ID,how='left',validate='one_to_one',sort=False)
        assert tab[ID].equals(preparados[regime][0][ID])
        tab['Caso_local']=tab.Caso_local.eq(True)
        idx=np.flatnonzero((tab.Amostra_global|tab.Caso_local).to_numpy())
        sel=tab.iloc[idx].reset_index(drop=True)
        print(regime,'| explicando',len(idx),'observacoes distintas',flush=True)
        phi,bv,err=explicar(model,bg,Fv[idx],shap)
        aud[REGIMES.index(regime)].update({'Amostra_global':int(sel.Amostra_global.sum()),'Casos_locais':int(sel.Caso_local.sum()),'Observacoes_explicadas':len(sel),'Erro_maximo_aditividade':float(err.max()),'Base_SHAP':float(bv[0])})
        sel['Base_SHAP']=bv; sel['Soma_SHAP']=phi.sum(axis=1); sel['Score_reconstruido_SHAP']=bv+phi.sum(axis=1); sel['Erro_aditividade']=err
        detalhe.append(sel)
        # Formato longo permite auditoria e graficos independentes.
        ids0=sel[['Regime']+ID+['Familia','Classe_resultado','Amostra_global','Caso_local']]
        for j,nome in enumerate(NOMES):
            e,s=nome.split('__',1)
            a=ids0.copy(); a['Atributo']=nome; a['Estatistica']=e; a['Sensor']=s; a['Valor_padronizado']=Fv[idx,j]; a['SHAP']=phi[:,j]; atribuicoes.append(a)
        for j,s in enumerate(SENSORES):
            vv=phi[:,j::8]; a=ids0.copy(); a['Sensor']=s; a['SHAP_liquido']=vv.sum(axis=1); a['Soma_abs_SHAP']=np.abs(vv).sum(axis=1); por_sensor.append(a)
        mask=sel.Amostra_global.to_numpy(); assert mask.sum()==140
        for j,nome in enumerate(NOMES):
            e,s=nome.split('__',1); v=phi[mask,j]
            import_at.append({'Regime':regime,'Atributo':nome,'Sensor':s,'Estatistica':e,'Media_abs_SHAP':float(np.abs(v).mean()),'Media_SHAP':float(v.mean()),'N':len(v)})
        for j,s in enumerate(SENSORES):
            v=phi[mask,j::8]; import_s.append({'Regime':regime,'Sensor':s,'Media_soma_abs_SHAP':float(np.abs(v).sum(axis=1).mean()),'Media_abs_SHAP_liquido':float(np.abs(v.sum(axis=1)).mean()),'Media_SHAP_liquido':float(v.sum(axis=1).mean()),'N':len(v)})
            for fam in sorted(sel.Familia.unique()):
                m=mask & sel.Familia.eq(fam).to_numpy()
                if m.any():
                    v=phi[m,j::8]; familias.append({'Regime':regime,'Familia':fam,'Sensor':s,'Media_soma_abs_SHAP':float(np.abs(v).sum(axis=1).mean()),'Media_SHAP_liquido':float(v.sum(axis=1).mean()),'N':len(v)})
        print(regime,'| erro maximo de aditividade:',err.max(),flush=True)
    det=pd.concat(detalhe,ignore_index=True); atr=pd.concat(atribuicoes,ignore_index=True); sens=pd.concat(por_sensor,ignore_index=True)
    ia=pd.DataFrame(import_at); isc=pd.DataFrame(import_s); fam=pd.DataFrame(familias)
    assert len(ia)==96 and len(isc)==16 and len(fam)==48
    assert len(atr)==48*len(det) and len(sens)==8*len(det)
    assert not det.duplicated(['Regime']+ID).any()
    g=sens.groupby(['Regime']+ID).SHAP_liquido.sum().rename('Soma_sensor').reset_index()
    ck=det.merge(g,on=['Regime']+ID,validate='one_to_one')
    np.testing.assert_allclose(ck.Soma_SHAP,ck.Soma_sensor,rtol=0,atol=1e-10)
    assert det.groupby('Regime').Amostra_global.sum().eq(140).all()
    # As contribuicoes liquidas dos sensores somam as atribuicoes dos atributos.
    # Nao sao Shapley de um jogo com oito sensores como jogadores.
    out=R/'07_avaliacao_validacao/shap_isolation_forest_1_23_A'
    if out.exists(): out=out.with_name(out.name+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True,exist_ok=False)
    tables={'auditoria_reproducao':pd.DataFrame(aud),'amostra_global':amostra,'background_treino':pd.concat(backgrounds,ignore_index=True),'observacoes_explicadas':det,'shap_atributos':atr,'shap_sensores':sens,'importancia_atributos':ia,'importancia_sensores':isc,'importancia_familias':fam,'casos_locais':casos}
    for nome,d in tables.items(): d.to_csv(out/f'{nome}_{T}.csv',index=False)
    def salvar(fig,nome):
        fig.tight_layout(); fig.savefig(out/f'{nome}_{T}.png',dpi=300,bbox_inches='tight'); plt.show(); plt.close(fig)
    # Mesma escala nos dois regimes para facilitar comparacao descritiva.
    fig,axes=plt.subplots(1,2,figsize=(15,7),sharex=True)
    for ax,reg in zip(axes,REGIMES):
        d=isc[isc.Regime.eq(reg)].sort_values('Media_soma_abs_SHAP')
        ax.barh(d.Sensor,d.Media_soma_abs_SHAP); ax.set_title(reg); ax.set_xlabel('Media da soma de |SHAP| dos 6 atributos')
    salvar(fig,'importancia_sensores')
    for reg in REGIMES:
        d=ia[ia.Regime.eq(reg)].nlargest(15,'Media_abs_SHAP').sort_values('Media_abs_SHAP')
        fig,ax=plt.subplots(figsize=(11,7)); ax.barh(d.Atributo,d.Media_abs_SHAP); ax.set_xlabel('Media de |SHAP| (score de anomalia)'); ax.set_title(f'{reg} — 15 atributos com maior importancia'); salvar(fig,f'importancia_atributos_{reg}')
        # Beeswarm com dados da amostra global, nao dos casos extremos adicionados.
        v=atr[atr.Regime.eq(reg)&atr.Amostra_global]
        a=det[det.Regime.eq(reg)&det.Amostra_global]
        idx=pd.MultiIndex.from_frame(a[ID]); values=v.pivot(index=ID,columns='Atributo',values='SHAP').reindex(index=idx,columns=NOMES).to_numpy()
        data=v.pivot(index=ID,columns='Atributo',values='Valor_padronizado').reindex(index=idx,columns=NOMES).to_numpy()
        exp=shap.Explanation(values=values,base_values=a.Base_SHAP.to_numpy(),data=data,feature_names=NOMES)
        shap.plots.beeswarm(exp,max_display=15,show=False); fig=plt.gcf(); salvar(fig,f'beeswarm_{reg}')
        # Exemplo local FP de maior score (se disponivel), sem escolher pela importancia SHAP.
        z=det[det.Regime.eq(reg)&det.Caso_local&det.Classe_resultado.eq('FP')].sort_values('y_score',ascending=False)
        if z.empty: z=det[det.Regime.eq(reg)&det.Caso_local].sort_values('y_score',ascending=False)
        r=z.iloc[0]; d=sens[sens.Regime.eq(reg)&sens.experiment.eq(r.experiment)&sens.row_id.eq(r.row_id)].sort_values('SHAP_liquido')
        fig,ax=plt.subplots(figsize=(11,5)); ax.barh(d.Sensor,d.SHAP_liquido,color=np.where(d.SHAP_liquido>=0,'#b34b43','#3976ad')); ax.axvline(0,color='black',lw=.7); ax.set_xlabel('Contribuicao liquida ao score'); ax.set_title(f'{reg} | {r.experiment}, linha {r.row_id} | {r.Classe_resultado}\nBase={r.Base_SHAP:.5f} + soma SHAP={r.Soma_SHAP:.5f} = score={r.Score_reproduzido:.5f}'); salvar(fig,f'exemplo_local_{reg}')
    politica={'dataset':'SKAB V1','cenario':'B','particao':'validation','etapa':'1.23.A','modelos':['Isolation_Forest'],'regimes':REGIMES,'janela_observacoes':60,'sensores':SENSORES,'atributos':NOMES,'score':'-IsolationForest.score_samples(StandardScaler.transform(atributos))','metodo':'shap.PermutationExplainer','masker':'Independent','seed':SEED,'background_por_regime':N_BG,'permutacoes_orcamento':N_PERM,'max_evals':N_PERM*(2*48+1),'amostra_global_por_experimento':N_GLOBAL,'amostra_global_por_regime':140,'observacoes_explicadas':len(det),'casos_locais':len(casos),'rotulos_usados_apenas_para_analise_e_selecao_dos_casos_locais':True,'background_exclusivamente_treino':True,'amostra_global_sem_selecao_por_classe_ou_score':True,'novo_treinamento':False,'recalibracao_limiar':False,'teste_utilizado':False,'modelo_final_selecionado':False,'versoes':{'shap':shap.__version__,'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__},'hashes_avaliador':pol['hashes_avaliador'],'hashes_modelos':{'Original':sha(p_orig),'Normal':sha(p_norm)},'limitacoes':['SHAP aproximado com orcamento finito; aditividade nao demonstra convergencia individual','Background pequeno e especifico de cada regime; valores base podem diferir','Mascara independente pode gerar combinacoes de atributos fora da distribuicao real; nao e explicacao causal','Amostra global balanceada por experimento, nao estimativa exata de toda validacao','Soma de SHAP de seis atributos por sensor nao equivale a Shapley de oito sensores agrupados','Casos locais selecionados apos avaliacao, nao evidencias independentes de desempenho','Nenhum modelo foi selecionado definitivamente']}
    (out/f'politica_SHAP_{T}.json').write_text(json.dumps(politica,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    zpath=out.parent/'Resultados_SKAB_1_23_A_SHAP_Isolation_Forest.zip'
    if zpath.exists(): zpath=zpath.with_name(zpath.stem+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.zip')
    with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()): z.write(p,p.name)
    with zipfile.ZipFile(zpath) as z: assert z.testzip() is None and len(z.namelist())==18
    print('\nETAPA SKAB 1.23.A CONCLUIDA')
    print(pd.DataFrame(aud).to_string(index=False))
    print(isc.sort_values(['Regime','Media_soma_abs_SHAP'],ascending=[True,False]).to_string(index=False))
    print('ZIP:',zpath); files.download(str(zpath))

if __name__=='__main__': main()

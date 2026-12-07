"""SKAB C2 — 1.23.B: sensibilidade das explicacoes SHAP do IF.
Sem treinamento. Reutiliza atributos padronizados exportados em 1.23.A.
"""
from pathlib import Path
import datetime, hashlib, json, zipfile, runpy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import shap
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

T='SKAB_1_23_B'
SEED_AMOSTRA=123
SEED_BG=271
SEED_SHAP=137
N_PERM=6
N_POR_EXP=4
REGIMES=['Original','Normal']
VARIANTES=['A_3_permutacoes','Mesmo_BG_6_permutacoes','Outro_BG_6_permutacoes']
ID=['experiment','row_id']

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def ler_json(p): return json.loads(p.read_text(encoding='utf-8'))
def localizar(p,nome):
    if (p/nome).is_file(): return p
    candidatos=sorted(q for q in p.parent.glob(p.name+'_*') if (q/nome).is_file())
    assert len(candidatos)==1, (str(p),candidatos)
    return candidatos[0]
def close(a,b,atol=1e-9): np.testing.assert_allclose(a,b,atol=atol,rtol=0)
def corr(a,b):
    x=pd.Series(a).rank().to_numpy(); y=pd.Series(b).rank().to_numpy()
    if np.std(x)==0 or np.std(y)==0: return np.nan
    return float(np.corrcoef(x,y)[0,1])
def top(a,k): return set(np.argsort(-np.asarray(a),kind='stable')[:k])
def explicar(model,bg,X,nomes):
    f=lambda x:-model.score_samples(np.asarray(x,dtype=np.float64))
    explainer=shap.PermutationExplainer(f,shap.maskers.Independent(bg,max_samples=len(bg)),feature_names=nomes,seed=SEED_SHAP)
    exp=explainer(X,max_evals=N_PERM*(2*len(nomes)+1),batch_size=1024,silent=True)
    phi=np.asarray(exp.values,dtype=float); base=np.asarray(exp.base_values,dtype=float).reshape(-1)
    assert phi.shape==X.shape and len(base)==len(X) and np.isfinite(phi).all() and np.isfinite(base).all()
    close(base,f(bg).mean()); close(base+phi.sum(axis=1),f(X),1e-7)
    return phi,base

def main():
    from google.colab import drive,files
    if not Path('/content/drive/MyDrive').is_dir(): drive.mount('/content/drive',timeout_ms=180000)
    raiz=Path('/content/drive/MyDrive/Processamento_IA_Trabalho_C2/SKAB_V1_C2')
    R=raiz/'02_resultados_C2'; V=R/'07_avaliacao_validacao'; N=R/'08_experimento_normal'
    A=localizar(V/'shap_isolation_forest_1_23_A','politica_SHAP_SKAB_1_23_A.json')
    pol=ler_json(A/'politica_SHAP_SKAB_1_23_A.json')
    assert pol['cenario']=='B' and pol['particao']=='validation' and pol['etapa']=='1.23.A'
    assert not pol['teste_utilizado'] and not pol['novo_treinamento'] and not pol['recalibracao_limiar']
    assert pol['permutacoes_orcamento']==3 and pol['background_por_regime']==16
    sensores=pol['sensores']; nomes=pol['atributos']; assert len(sensores)==8 and len(nomes)==48
    assert nomes==[f'{e}__{s}' for e in ['media','mediana','desvio_padrao','ultimo_valor','diferenca_fim_inicio','variacao_media_absoluta'] for s in sensores]
    for n,h in pol['hashes_avaliador'].items(): assert sha(raiz/'01_pacote_extraido/SKAB_V1_SHARED/03_Evaluation'/n)==h
    # Funcoes de extracao e recuperacao ja utilizadas na etapa A, sem executar main.
    script=raiz/'scripts_C2/SKAB_1_23_A_SHAP_Isolation_Forest.py'
    assert script.is_file()
    lib=runpy.run_path(str(script),run_name='skab_funcoes_A')
    assert lib['NOMES']==nomes and lib['SENSORES']==sensores
    atr=lib['atributos']; loc=lib['localizar_objeto']
    read=lambda n:pd.read_csv(A/f'{n}_SKAB_1_23_A.csv')
    obs=read('observacoes_explicadas'); at=read('shap_atributos'); bgref=read('background_treino'); global_a=read('amostra_global'); imp_a=read('importancia_sensores'); imp_at_a=read('importancia_atributos')
    assert len(obs)==319 and len(at)==319*48 and len(bgref)==32 and len(global_a)==140
    assert not obs.duplicated(['Regime']+ID).any() and not at.duplicated(['Regime']+ID+['Atributo']).any()
    assert global_a.groupby('experiment').size().eq(20).all() and not global_a.duplicated(ID).any()
    rng=np.random.default_rng(SEED_AMOSTRA)
    amostra=pd.concat([g.iloc[np.sort(rng.choice(len(g),N_POR_EXP,replace=False))] for _,g in global_a.sort_values(ID).groupby('experiment')],ignore_index=True)
    assert len(amostra)==28
    idx=pd.MultiIndex.from_frame(amostra[ID])
    B=localizar(N/'01_preparacao_1_20_B','janelas_treino_normal_SKAB_1_20_B.npz')
    C=localizar(N/'02_classicos_1_20_C','modelos_classicos_normais_SKAB_1_20_C.joblib')
    po=R/'06_modelos_nao_supervisionados/isolation_forest_1_8/modelo_isolation_forest_SKAB_1_8.joblib'; pn=C/'modelos_classicos_normais_SKAB_1_20_C.joblib'
    fontes={'Original':(po,R/'04_janelas_normalizadas/janelas_treino_SKAB_1_6.npz',2054),'Normal':(pn,B/'janelas_treino_normal_SKAB_1_20_B.npz',1204)}
    man=pd.read_csv(raiz/'01_pacote_extraido/SKAB_V1_SHARED/02_Protocol/SKAB_V1_split_manifest.csv'); man=man[man.scenario.eq('B')]; treino=set(man.loc[man.split.eq('train'),'experiment']); val=set(man.loc[man.split.eq('validation'),'experiment']); assert len(treino)==20 and len(val)==7 and not treino&val and set(amostra.experiment)==val
    resultados=[]; atributos=[]; agregados=[]; backgrounds=[]; ranking=[]; pares=[]; locais=[]
    for reg in REGIMES:
        mp,tp,nt=fontes[reg]; assert sha(mp)==pol['hashes_modelos'][reg], f'Modelo alterado: {reg}'
        obj=joblib.load(mp)
        if reg=='Original': model,scaler=loc(obj,IsolationForest),loc(obj,StandardScaler)
        else: model,scaler=obj['isolation_forest'],obj['scaler_if']; assert obj['config_atributos_if']['ordem']=='estatistica'
        assert model.n_features_in_==48 and scaler.n_features_in_==48
        f=lambda x:-model.score_samples(np.asarray(x,dtype=np.float64))
        with np.load(tp,allow_pickle=False) as a:
            assert a['sensores'].astype(str).tolist()==sensores
            Xt=a['X']; et=a['experimentos'].astype(str); ini=a['inicio']; fim=a['fim']
        assert Xt.shape==(nt,60,8) and set(et)<=treino and np.all(fim-ini+1==60)
        Ft=scaler.transform(atr(Xt)); st=f(Ft)
        q=obs[obs.Regime.eq(reg)].set_index(ID).reindex(idx); assert q.Amostra_global.eq(True).all()
        close(np.percentile(st,95),q.Limiar.to_numpy(),1e-8)
        g=at[at.Regime.eq(reg)&at.Amostra_global]
        X=g.pivot(index=ID,columns='Atributo',values='Valor_padronizado').reindex(index=idx,columns=nomes).to_numpy()
        phi_a=g.pivot(index=ID,columns='Atributo',values='SHAP').reindex(index=idx,columns=nomes).to_numpy()
        base_a=q.Base_SHAP.to_numpy(); scores=f(X)
        assert np.isfinite(X).all() and np.isfinite(phi_a).all()
        close(scores,q.y_score,1e-8); close(base_a+phi_a.sum(axis=1),scores,1e-8)
        assert np.array_equal((scores>q.Limiar.to_numpy()).astype(int),q.y_pred.to_numpy(dtype=int))
        b=bgref[bgref.Regime.eq(reg)].sort_values('indice_janela'); ix=b.indice_janela.to_numpy(dtype=int)
        assert len(ix)==16 and len(set(ix))==16 and np.array_equal(et[ix],b.experiment.to_numpy())
        assert np.array_equal(ini[ix],b.inicio.to_numpy()) and np.array_equal(fim[ix],b.fim.to_numpy())
        bg=Ft[ix]; close(bg,b[nomes].to_numpy(),1e-8); close(f(bg),b.score,1e-8); close(base_a,f(bg).mean())
        ix2=np.sort(np.random.default_rng(SEED_BG).choice(np.setdiff1d(np.arange(nt),ix),16,replace=False)); bg2=Ft[ix2]
        assert len(set(ix)&set(ix2))==0
        for nome,ii in [('BG_A',ix),('BG_alternativo',ix2)]:
            backgrounds.append(pd.concat([pd.DataFrame({'Regime':reg,'Background':nome,'indice_janela':ii,'experiment':et[ii],'inicio':ini[ii],'fim':fim[ii],'score':st[ii]}),pd.DataFrame(Ft[ii],columns=nomes)],axis=1))
        print(reg,'| 28 observacoes | calculando 6 permutacoes com BG A',flush=True)
        phi_1,base_1=explicar(model,bg,X,nomes)
        print(reg,'| calculando 6 permutacoes com BG alternativo',flush=True)
        phi_2,base_2=explicar(model,bg2,X,nomes)
        mats={VARIANTES[0]:(phi_a,base_a),VARIANTES[1]:(phi_1,base_1),VARIANTES[2]:(phi_2,base_2)}
        ids=amostra[ID].copy(); ids['Regime']=reg
        vals={}
        for var,(phi,base) in mats.items():
            err=np.abs(base+phi.sum(axis=1)-scores); assert err.max()<1e-7
            net=phi.reshape(len(X),6,8).sum(axis=1); mag=np.abs(phi.reshape(len(X),6,8)).sum(axis=1)
            vals[var]=(net,mag,phi)
            t=ids.assign(Variante=var,Base_SHAP=base,Score=scores,Soma_SHAP=phi.sum(axis=1),Erro_aditividade=err,Limiar=q.Limiar.to_numpy(),Classe_resultado=q.Classe_resultado.to_numpy()); resultados.append(t)
            for j,n in enumerate(nomes): atributos.append(ids.assign(Variante=var,Atributo=n,SHAP=phi[:,j]))
            for j,s in enumerate(sensores): agregados.append(ids.assign(Variante=var,Sensor=s,SHAP_liquido=net[:,j],Soma_abs_SHAP=mag[:,j]))
            for j,s in enumerate(sensores): ranking.append({'Regime':reg,'Variante':var,'Sensor':s,'Importancia':float(mag[:,j].mean()),'Media_abs_liquido':float(np.abs(net[:,j]).mean()),'N':len(X)})
        # Mesmas observacoes: separar sensibilidade ao orcamento/seed e ao background.
        for nome,a,b in [('Orcamento_e_seed',VARIANTES[0],VARIANTES[1]),('Background',VARIANTES[1],VARIANTES[2]),('Efeito_combinado',VARIANTES[0],VARIANTES[2])]:
            na,ma,pa=vals[a]; nb,mb,pb=vals[b]; ga=ma.mean(axis=0); gb=mb.mean(axis=0)
            pares.append({'Regime':reg,'Comparacao':nome,'A':a,'B':b,'N':len(X),'Spearman_sensores_global':corr(ga,gb),'Spearman_atributos_global':corr(np.abs(pa).mean(axis=0),np.abs(pb).mean(axis=0)),'Top3_sensores_comuns':len(top(ga,3)&top(gb,3)),'MAE_SHAP_atributos':float(np.abs(pa-pb).mean()),'MAE_SHAP_liquido':float(np.abs(na-nb).mean()),'Delta_base_SHAP':float(mats[b][1][0]-mats[a][1][0])})
            for i in range(len(X)):
                locais.append({**ids.iloc[i].to_dict(),'Comparacao':nome,'Spearman_magnitude_sensores':corr(ma[i],mb[i]),'Top3_comuns':len(top(ma[i],3)&top(mb[i],3)),'MAE_SHAP_liquido':float(np.abs(na[i]-nb[i]).mean()),'Soma_abs_diferencas_atributos':float(np.abs(pa[i]-pb[i]).sum())})
        # Comparar a subamostra de A com a amostra original completa (sem recalcular).
        _,ma,pa=vals[VARIANTES[0]]; full=imp_a[imp_a.Regime.eq(reg)].set_index('Sensor').reindex(sensores).Media_soma_abs_SHAP.to_numpy(); full_at=imp_at_a[imp_at_a.Regime.eq(reg)].set_index('Atributo').reindex(nomes).Media_abs_SHAP.to_numpy()
        pares.append({'Regime':reg,'Comparacao':'Subamostra_vs_amostra_A','A':'A_140','B':VARIANTES[0],'N':len(X),'Spearman_sensores_global':corr(full,ma.mean(axis=0)),'Spearman_atributos_global':corr(full_at,np.abs(pa).mean(axis=0)),'Top3_sensores_comuns':len(top(full,3)&top(ma.mean(axis=0),3)),'MAE_SHAP_atributos':np.nan,'MAE_SHAP_liquido':np.nan,'Delta_base_SHAP':0.0})
        print(reg,'| concluido | erros de aditividade conferidos',flush=True)
    tables={'amostra':amostra,'backgrounds':pd.concat(backgrounds,ignore_index=True),'observacoes':pd.concat(resultados,ignore_index=True),'shap_atributos':pd.concat(atributos,ignore_index=True),'shap_sensores':pd.concat(agregados,ignore_index=True),'ranking_sensores':pd.DataFrame(ranking),'comparacoes':pd.DataFrame(pares),'estabilidade_local':pd.DataFrame(locais)}
    assert [len(tables[k]) for k in tables]==[28,64,168,8064,1344,48,8,168]
    out=V/'estabilidade_shap_1_23_B'
    if out.exists(): out=out.with_name(out.name+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True,exist_ok=False)
    for n,d in tables.items(): d.to_csv(out/f'{n}_{T}.csv',index=False)
    rank=tables['ranking_sensores']; cmp=tables['comparacoes']
    fig,axs=plt.subplots(1,2,figsize=(17,7),sharex=True)
    for ax,reg in zip(axs,REGIMES):
        d=rank[rank.Regime.eq(reg)].pivot(index='Sensor',columns='Variante',values='Importancia').reindex(index=sensores,columns=VARIANTES); d.plot.barh(ax=ax); ax.set_title(reg);ax.set_xlabel('Media da soma |SHAP| por sensor');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/f'ranking_sensores_{T}.png',dpi=300,bbox_inches='tight');plt.show();plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,6));cmp.pivot(index='Comparacao',columns='Regime',values='Spearman_sensores_global').plot.bar(ax=ax);ax.set_ylim(-1,1.05);ax.set_ylabel('Spearman de importancia global');ax.axhline(0,color='black',lw=.7);fig.tight_layout();fig.savefig(out/f'correlacoes_{T}.png',dpi=300,bbox_inches='tight');plt.show();plt.close(fig)
    politica={'dataset':'SKAB V1','cenario':'B','particao':'validation','etapa':'1.23.B','modelo':'Isolation_Forest','regimes':REGIMES,'amostra_por_regime':28,'observacoes_por_experimento':4,'background_por_regime':16,'background_alternativo_disjunto':True,'permutacoes_A':3,'permutacoes_novas':N_PERM,'max_evals_novo':N_PERM*97,'seed_amostra':SEED_AMOSTRA,'seed_background':SEED_BG,'seed_shap':SEED_SHAP,'versao_shap':shap.__version__,'hashes_modelos':pol['hashes_modelos'],'hashes_avaliador':pol['hashes_avaliador'],'novo_treinamento':False,'recalibracao_limiar':False,'teste_utilizado':False,'modelo_final_selecionado':False,'limitacoes':['Subamostra de A, nao amostra independente','Comparacao de 3 e 6 permutacoes altera tambem a seed; efeitos nao isolados','Background alternativo tem mesmo tamanho mas muda a referencia e as atribuicoes; estimacao finita','Nao demonstra convergencia exata nem causalidade','Importancia agregada nao equivale a Shapley de grupos']}
    (out/f'politica_{T}.json').write_text(json.dumps(politica,indent=2,ensure_ascii=False),encoding='utf-8')
    zpath=out/'Resultados_SKAB_1_23_B_Estabilidade_SHAP.zip'
    with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p!=zpath: z.write(p,p.name)
    with zipfile.ZipFile(zpath) as z: assert z.testzip() is None and len(z.namelist())==11
    print('\nETAPA SKAB 1.23.B CONCLUIDA');print(cmp.to_string(index=False));print('ZIP:',zpath);files.download(str(zpath))
if __name__=='__main__': main()

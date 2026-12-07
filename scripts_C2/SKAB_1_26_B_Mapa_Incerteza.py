"""SKAB 1.26.B: ensemble exploratorio de IF normal + PR-AUC trapezoidal.
Treino por grupos (bootstrap), sem teste, sem substituir o IF de referencia.
"""
from pathlib import Path
from datetime import datetime
import hashlib, json, zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, precision_recall_curve, auc
import sklearn

SENSORES=['Accelerometer1RMS','Accelerometer2RMS','Current','Pressure','Temperature','Thermocouple','Voltage','Volume Flow RateRMS']
K=['experiment','row_id']
SEED=42
N=12

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def localizar(p,nome):
    p=Path(p)
    if (p/nome).is_file(): return p/nome
    c=sorted(q/nome for q in p.parent.glob(p.name+'_*') if (q/nome).is_file())
    if len(c)!=1: raise RuntimeError(f'Arquivo {nome}: candidatos {c}')
    return c[0]
def atributos(X):
    X=np.asarray(X,dtype=np.float64)
    assert X.ndim==3 and X.shape[1:]==(60,8)
    F=np.concatenate([X.mean(1),np.median(X,axis=1),X.std(1,ddof=0),X[:,-1,:],X[:,-1,:]-X[:,0,:],np.abs(np.diff(X,axis=1)).mean(1)],axis=1)
    assert np.isfinite(F).all()
    return F
def calcular(Xt,et,Xv,ids,ref,modelo,saida):
    saida=Path(saida); saida.mkdir(parents=True,exist_ok=False)
    assert Xt.shape==(1204,60,8) and Xv.shape==(7661,60,8)
    assert len(ref)==76610 and not ref.duplicated(['Modelo','Regime']+K).any()
    assert ref.groupby(['Modelo','Regime']).size().eq(7661).all()
    assert np.isfinite(ref.y_score).all() and ref.y_true.isin([0,1]).all()
    grupos=sorted(set(et)); assert len(grupos)==20 and len(set(ids.experiment))==7
    assert not set(grupos)&set(ids.experiment)
    assert not ids.duplicated(K).any()
    tab=ids.merge(ref[(ref.Modelo=='Isolation_Forest')&(ref.Regime=='Normal')],on=K,validate='one_to_one',sort=False)
    assert len(tab)==7661 and tab[K].equals(ids)
    assert tab.y_true.sum()==2674 and tab.changepoint.sum()==28
    Ft=atributos(Xt); Fv=atributos(Xv)
    rng=np.random.default_rng(SEED)
    margens=[]; votos=[]; pesos=[]; res=[]
    for i in range(N):
        g=rng.choice(grupos,size=len(grupos),replace=True)
        idx=np.concatenate([np.flatnonzero(et==e) for e in g])
        sc=StandardScaler().fit(Ft[idx])
        tr=sc.transform(Ft[idx]); va=sc.transform(Fv)
        mod=clone(modelo).set_params(random_state=SEED+1+i,n_jobs=-1)
        mod.fit(tr)
        st=-mod.score_samples(tr); sv=-mod.score_samples(va)
        lim=float(np.percentile(st,95)); assert lim>0 and np.isfinite(sv).all()
        margem=sv/lim-1
        margens.append(margem); votos.append(sv>lim)
        cont=pd.Series(g).value_counts()
        pesos.append(dict(Membro=i+1,**{e:int(cont.get(e,0)) for e in grupos}))
        res.append(dict(Membro=i+1,Seed=SEED+1+i,Janelas=len(idx),Grupos_distintos=len(set(g)),Limiar_P95=lim,Fracao_alarme_treino=float((st>lim).mean())))
        print('Membro',i+1,'/',N,'| grupos:',len(set(g)),'| P95:',round(lim,6),flush=True)
    M=np.asarray(margens); V=np.asarray(votos)
    p=V.mean(axis=0)
    tab['Votos_alarme']=V.sum(axis=0); tab['Fracao_alarme']=p
    tab['Discordancia']=4*p*(1-p)
    tab['Margem_P05'],tab['Margem_P50'],tab['Margem_P95']=np.quantile(M,[.05,.5,.95],axis=0)
    tab['Margem_DP']=M.std(axis=0)
    tab['Alarme_ref']=tab.y_pred
    assert np.isfinite(M).all() and tab.Discordancia.between(0,1).all()
    # Rotulos de validacao usados somente agora, para diagnosticos e PR-AUC.
    registros=[]
    for e,g in tab.groupby('experiment'):
        registros.append(dict(experiment=e,Observacoes=len(g),Fracao_unanime=float(g.Fracao_alarme.isin([0,1]).mean()),
            Discordancia_media=g.Discordancia.mean(),Fracao_mista=float((~g.Fracao_alarme.isin([0,1])).mean()),
            Fracao_mista_normal=float((~g.loc[g.y_true.eq(0),'Fracao_alarme'].isin([0,1])).mean()),
            Fracao_mista_anomala=float((~g.loc[g.y_true.eq(1),'Fracao_alarme'].isin([0,1])).mean())))
    pr=[]
    for (m,r),g in ref.groupby(['Modelo','Regime']):
        precision,recall,_=precision_recall_curve(g.y_true,g.y_score)
        pr.append(dict(Modelo=m,Regime=r,AP=average_precision_score(g.y_true,g.y_score),AUC_PR_trapezoidal=auc(recall,precision)))
    pr=pd.DataFrame(pr)
    tabelas={'mapa_incerteza':tab,'membros_ensemble':pd.DataFrame(res),'pesos_ensemble':pd.DataFrame(pesos),'resumo_experimentos':pd.DataFrame(registros),'auc_pr':pr}
    for n,d in tabelas.items(): d.to_csv(saida/f'{n}_SKAB_1_26_B.csv',index=False)
    np.savez_compressed(saida/'margens_ensemble_SKAB_1_26_B.npz',margens=M,votos=V,experimentos=ids.experiment.to_numpy(dtype=str),row_id=ids.row_id.to_numpy())
    # Mapa por observacao (ordem cronologica; nao confundir eixo com segundos).
    exps=sorted(tab.experiment.unique()); nmax=max(tab.groupby('experiment').size())
    heat=np.full((len(exps),nmax),np.nan); dis=heat.copy()
    for j,e in enumerate(exps):
        g=tab[tab.experiment.eq(e)].sort_values('row_id')
        heat[j,:len(g)]=g.Fracao_alarme; dis[j,:len(g)]=g.Discordancia
    for a,n,lab in [(heat,'votos','Fracao dos membros que sinalizam alarme'),(dis,'discordancia','Discordancia entre membros: 4p(1-p)')]:
        fig,ax=plt.subplots(figsize=(12,4))
        im=ax.imshow(a,aspect='auto',vmin=0,vmax=1,interpolation='nearest')
        ax.set_yticks(range(len(exps)),exps);ax.set_xlabel('Posicao da observacao no experimento (nao segundos)')
        ax.set_title(lab);fig.colorbar(im,ax=ax);fig.tight_layout()
        fig.savefig(saida/f'mapa_{n}_SKAB_1_26_B.png',dpi=300);plt.close(fig)
    print(pr.round(6).to_string(index=False))
    print(pd.DataFrame(registros).round(5).to_string(index=False))
    return tab,pr

def main():
    import joblib
    from google.colab import drive,files
    if not Path('/content/drive/MyDrive').is_dir(): drive.mount('/content/drive',timeout_ms=180000)
    raiz=Path('/content/drive/MyDrive/Processamento_IA_Trabalho_C2/SKAB_V1_C2')
    R=raiz/'02_resultados_C2'; B=R/'08_experimento_normal/01_preparacao_1_20_B'
    C=R/'08_experimento_normal/02_classicos_1_20_C'; E=R/'08_experimento_normal/04_avaliacao_comparativa_1_20_E'
    pt=localizar(B,'janelas_treino_normal_SKAB_1_20_B.npz')
    pv=localizar(B,'janelas_validacao_normal_SKAB_1_20_B.npz')
    pm=localizar(C,'modelos_classicos_normais_SKAB_1_20_C.joblib')
    pp=localizar(E,'previsoes_avaliadas_SKAB_1_20_E.csv')
    assert sha(pp)=='ab2a2a4901085e1d67b047e1326e211d6052dbf0ad58b71127b7f387fe891f68'
    h=sha(pm); obj=joblib.load(pm); modelo=obj['isolation_forest']
    assert isinstance(modelo,IsolationForest) and modelo.n_estimators==300 and modelo.max_samples_==256 and modelo.random_state==42
    assert obj['config_atributos_if']['ordem']=='estatistica'
    with np.load(pt,allow_pickle=False) as q:
        assert q['sensores'].astype(str).tolist()==SENSORES
        Xt=q['X'];et=q['experimentos'].astype(str)
        assert np.all(q['fim']-q['inicio']+1==60)
    with np.load(pv,allow_pickle=False) as q:
        assert q['sensores'].astype(str).tolist()==SENSORES
        Xv=q['X']; ids=pd.DataFrame(dict(experiment=q['experimentos'].astype(str),row_id=q['row_id']))
    man=pd.read_csv(raiz/'01_pacote_extraido/SKAB_V1_SHARED/02_Protocol/SKAB_V1_split_manifest.csv')
    man=man[man.scenario.eq('B')]
    assert set(et)==set(man[man.split.eq('train')].experiment)
    assert set(ids.experiment)==set(man[man.split.eq('validation')].experiment)
    assert not set(ids.experiment)&set(man[man.split.eq('test')].experiment)
    ref=pd.read_csv(pp)
    refn=ids.merge(ref[(ref.Modelo=='Isolation_Forest')&(ref.Regime=='Normal')],on=K,validate='one_to_one',sort=False)
    sv=-modelo.score_samples(obj['scaler_if'].transform(atributos(Xv)))
    st=-modelo.score_samples(obj['scaler_if'].transform(atributos(Xt)))
    lim=float(np.percentile(st,95))
    np.testing.assert_allclose(sv,refn.y_score,rtol=0,atol=1e-8)
    np.testing.assert_array_equal((sv>lim).astype(int),refn.y_pred)
    print('Referencia normal reproduzida; P95:',lim)
    saida=R/'07_avaliacao_validacao/uncertainty_1_26_B'
    if saida.exists(): saida=saida.with_name(saida.name+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    tab,pr=calcular(Xt,et,Xv,ids,ref,modelo,saida)
    assert sha(pm)==h
    pol=dict(etapa='1.26.B',cenario='B',particao='validation',teste_utilizado=False,
        membros=N,seed=SEED,regime='Normal',selecao_normal_assistida_por_rotulos=True,
        reamostragem='20 experimentos de treino com reposicao; janelas inteiras; seed das arvores tambem varia',
        normalizacao_mediana_IQR='fixa do treino normal original',padronizacao_atributos='StandardScaler reajustado por membro no treino reamostrado',
        limiar='P95 de cada treino reamostrado; score > limiar',margem='score/limiar - 1',
        incerteza='discordancia empirica do ensemble; nao probabilidade calibrada nem intervalo preditivo formal',
        referencia_preservada=True,ensemble_apenas_diagnostico=True,
        limitacoes=['12 membros; variabilidade de amostragem e aleatoriedade combinadas','normalizacao robusta fixa','nao representa incerteza de todos os detectores'],
        sklearn=sklearn.__version__,hashes={x.name:sha(x) for x in [pt,pv,pm,pp]})
    (saida/'politica_SKAB_1_26_B.json').write_text(json.dumps(pol,ensure_ascii=False,indent=2),encoding='utf-8')
    zipout=saida/'Resultados_SKAB_1_26_B_Mapa_Incerteza.zip'
    with zipfile.ZipFile(zipout,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(saida.iterdir()):
            if f!=zipout:z.write(f,f.name)
    print('ETAPA 1.26.B CONCLUIDA |',N,'membros |',len(tab),'observacoes |',len(pr),'AUC-PR | 9 arquivos')
    print('ZIP:',zipout)
    files.download(str(zipout))

if __name__=='__main__':main()

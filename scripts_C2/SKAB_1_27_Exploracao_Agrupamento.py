"""SKAB 1.27: EDA e agrupamento exploratorio; somente treino normal e validacao B."""
from pathlib import Path
from datetime import datetime
import hashlib, json, zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits
import sklearn

ROOT = Path('/content/drive/MyDrive/Processamento_IA_Trabalho_C2/SKAB_V1_C2')
SEED = 42
SENS = ['Accelerometer1RMS','Accelerometer2RMS','Current','Pressure','Temperature','Thermocouple','Voltage','Volume Flow RateRMS']
SHORT = ['Acc1','Acc2','Current','Pressure','Temp','TC','Voltage','Flow']
SUFFIX = '_SKAB_1_27'

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def run(npz_path, pred_path, out_base, download=False):
    npz_path,pred_path,out_base = map(Path,(npz_path,pred_path,out_base))
    assert npz_path.is_file(), f'Arquivo ausente: {npz_path}'
    assert pred_path.is_file(), f'Arquivo ausente: {pred_path}'
    print('Entradas conferidas; nenhum arquivo de teste sera aberto.')
    with np.load(npz_path,allow_pickle=False) as a:
        assert a['sensores'].tolist()==SENS
        xt,xv=a['X_treino'].astype(float),a['X_validacao'].astype(float)
        med,scale=a['mediana'],a['escala']
        et,ev=a['experimentos_treino'].astype(str),a['experimentos_validacao'].astype(str)
        it,iv=a['row_id_treino'],a['row_id_validacao']
    assert xt.shape==(14176,8) and xv.shape==(7661,8)
    assert np.isfinite(xt).all() and np.isfinite(xv).all() and np.all(scale>0)
    assert len(set(et))==20 and len(set(ev))==7 and set(et).isdisjoint(ev)
    kt=pd.DataFrame({'experiment':et,'row_id':it})
    kv=pd.DataFrame({'experiment':ev,'row_id':iv})
    assert not kt.duplicated().any() and not kv.duplicated().any()
    pred=pd.read_csv(pred_path)
    pred=pred[(pred.Modelo=='Isolation_Forest')&(pred.Regime=='Normal')][['experiment','row_id','y_true']]
    assert len(pred)==7661 and not pred.duplicated(['experiment','row_id']).any()
    # Labels only stored for interpretation; no fitting uses validation data or labels.
    val=kv.merge(pred,on=['experiment','row_id'],how='left',validate='1:1',sort=False)
    assert val[['experiment','row_id']].equals(kv) and val.y_true.notna().all()
    y=val.y_true.to_numpy(dtype=int)
    assert set(val.y_true.unique())=={0,1} and (y==0).sum()==4987 and (y==1).sum()==2674
    out=out_base
    if out.exists() and any(out.iterdir()):
        out=out_base.with_name(out_base.name+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True,exist_ok=True)
    def save(df,name):
        df.to_csv(out/(name+SUFFIX+'.csv'),index=False)
    def figsave(fig,name):
        fig.tight_layout();fig.savefig(out/(name+SUFFIX+'.png'),dpi=300,bbox_inches='tight');plt.close(fig)
    # Recovered original-scale values using existing inverse normalization.
    rawt=xt*scale+med;rawv=xv*scale+med
    sets={'Treino_normal':rawt,'Validacao_total':rawv,'Validacao_normal':rawv[y==0],'Validacao_anomala':rawv[y==1]}
    stats=[];corr=[]
    for name,x in sets.items():
        tab=pd.DataFrame(x,columns=SENS)
        for s in SENS:
            v=tab[s];stats.append(dict(Conjunto=name,Sensor=s,N=len(v),Media=v.mean(),DP=v.std(ddof=0),Min=v.min(),P25=v.quantile(.25),Mediana=v.median(),P75=v.quantile(.75),Max=v.max()))
        for method in ['pearson','spearman']:
            c=tab.corr(method=method)
            for i in SENS:
                for j in SENS:
                    corr.append(dict(Conjunto=name,Metodo=method,Sensor_1=i,Sensor_2=j,Correlacao=c.loc[i,j]))
    save(pd.DataFrame(stats),'estatisticas_descritivas');save(pd.DataFrame(corr),'correlacoes')
    # Exploratory PCA and K-means: all transformations fitted only on normal training points.
    with threadpool_limits(limits=2):
        scaler=StandardScaler().fit(xt);zt=scaler.transform(xt);zv=scaler.transform(xv)
        pca=PCA(n_components=8,svd_solver='full').fit(zt)
        pt,pv=pca.transform(zt),pca.transform(zv)
        rng=np.random.default_rng(SEED);si=np.sort(rng.choice(len(zt),size=2000,replace=False))
        rows=[];models={}
        for k in range(2,7):
            km=KMeans(n_clusters=k,n_init=10,random_state=SEED).fit(zt)
            score=silhouette_score(zt[si],km.labels_[si]);models[k]=km
            rows.append(dict(K=k,Silhouette_treino=score,Inercia_treino=km.inertia_,N_amostra_silhouette=len(si)))
            print('K:',k,'silhouette:',round(score,6))
        best=max(rows,key=lambda q:(q['Silhouette_treino'],-q['K']))['K'];km=models[best]
        ct,cv=km.labels_,km.predict(zv)
        dt=km.transform(zt)[np.arange(len(zt)),ct];dv=km.transform(zv)[np.arange(len(zv)),cv]
    ptab=pd.DataFrame({'Componente':np.arange(1,9),'Variancia_explicada':pca.explained_variance_ratio_,'Variancia_acumulada':np.cumsum(pca.explained_variance_ratio_)})
    save(ptab,'pca_variancia')
    save(pd.DataFrame(pca.components_.T,index=SENS,columns=[f'PC{i}' for i in range(1,9)]).rename_axis('Sensor').reset_index(),'pca_coeficientes')
    ktab=pd.DataFrame(rows);ktab['Selecionado']=ktab.K.eq(best);save(ktab,'selecao_k')
    def assignments(keys,p,c,d,split,labels):
        a=keys.copy();a['Conjunto']=split;a['PC1']=p[:,0];a['PC2']=p[:,1];a['Cluster']=c;a['Distancia_centro']=d;a['y_true']=labels;return a
    df=pd.concat([assignments(kt,pt,ct,dt,'Treino_normal',np.zeros(len(kt),dtype=int)),assignments(kv,pv,cv,dv,'Validacao',y)],ignore_index=True)
    save(df,'projecoes_agrupamentos')
    summary=df.groupby(['Conjunto','Cluster','y_true'],as_index=False).agg(N=('row_id','size'),Distancia_mediana=('Distancia_centro','median'),Distancia_media=('Distancia_centro','mean'))
    save(summary,'resumo_clusters')
    exp=df.groupby(['Conjunto','experiment','Cluster','y_true'],as_index=False).agg(N=('row_id','size'),Distancia_media=('Distancia_centro','mean'))
    save(exp,'clusters_experimentos')
    centers=pd.DataFrame(scaler.inverse_transform(km.cluster_centers_)*scale+med,columns=SENS);centers.insert(0,'Cluster',np.arange(best));save(centers,'centroides_escala_original')
    # Figures: train-fit PCA projection, same axes for interpretation by label or assigned cluster.
    fig,ax=plt.subplots(figsize=(7,5));c=pd.DataFrame(rawt,columns=SENS).corr();im=ax.imshow(c,vmin=-1,vmax=1,cmap='coolwarm');ax.set_xticks(range(8),SHORT,rotation=40,ha='right');ax.set_yticks(range(8),SHORT)
    for i in range(8):
        for j in range(8):ax.text(j,i,f'{c.iloc[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if abs(c.iloc[i,j])>.7 else 'black')
    fig.colorbar(im,ax=ax,label='Pearson');ax.set_title('Correlacao — treino normal');figsave(fig,'correlacao_treino')
    fig,ax=plt.subplots(figsize=(7,4));ax.bar(ptab.Componente,100*ptab.Variancia_explicada,label='Individual');ax.plot(ptab.Componente,100*ptab.Variancia_acumulada,'o-',label='Acumulada');ax.set(xlabel='Componente',ylabel='Variancia explicada (%)',ylim=(0,105));ax.legend();figsave(fig,'pca_variancia')
    fig,ax=plt.subplots(figsize=(6,4));ax.plot(ktab.K,ktab.Silhouette_treino,'o-');ax.axvline(best,ls='--',color='gray');ax.set(xlabel='K',ylabel='Silhouette (amostra do treino)',xticks=ktab.K);figsave(fig,'selecao_k')
    fig,ax=plt.subplots(figsize=(7,5));ax.scatter(pt[:,0],pt[:,1],s=3,alpha=.15,label='Treino normal');ax.scatter(pv[y==0,0],pv[y==0,1],s=5,alpha=.35,label='Validacao normal');ax.scatter(pv[y==1,0],pv[y==1,1],s=5,alpha=.4,label='Validacao anomala');ax.set(xlabel=f'PC1 ({100*ptab.Variancia_explicada.iloc[0]:.1f}%)',ylabel=f'PC2 ({100*ptab.Variancia_explicada.iloc[1]:.1f}%)');ax.legend(markerscale=3);figsave(fig,'pca_classes')
    fig,ax=plt.subplots(figsize=(7,5));
    for k in range(best): ax.scatter(pv[cv==k,0],pv[cv==k,1],s=5,alpha=.45,label=f'Cluster {k}')
    cp=pca.transform(km.cluster_centers_);ax.scatter(cp[:,0],cp[:,1],marker='X',s=110,c='black',label='Centroides do treino');ax.set(xlabel='PC1',ylabel='PC2',title='Validacao — atribuicoes K-means');ax.legend(markerscale=2);figsave(fig,'pca_clusters')
    policy={'etapa':'1.27','cenario':'B','teste_utilizado':False,'selecao_normal_assistida_por_rotulos':True,'escopo':'EDA complementar de pontos instantaneos; treino normal e validacao B; nao constitui detector novo','stats':'escala original reconstruida da normalizacao salva; DP populacional','correlacoes':['Pearson','Spearman'],'padronizacao':'StandardScaler ajustado exclusivamente em treino normal','PCA':'8 componentes ajustados em treino normal; 2 para visualizacao','KMeans':'8 atributos padronizados; k=2..6; maior silhouette em amostra fixa de 2000 pontos normais do treino; n_init=10','k_selecionado':int(best),'seed':SEED,'rotulos_validacao':'somente descricao apos ajuste; sem selecao por rotulos','limitacoes':['PCA 2D nao representa toda variancia','K-means favorece grupos aproximadamente esfericos','observacoes temporais dependentes','agrupamento nao identifica falhas nem classes fisicas automaticamente','treinamento normal selecionado por rotulos'],'sklearn':sklearn.__version__,'hashes':{npz_path.name:digest(npz_path),pred_path.name:digest(pred_path)}}
    (out/('politica'+SUFFIX+'.json')).write_text(json.dumps(policy,indent=2,ensure_ascii=False),encoding='utf-8')
    names=sorted(out.iterdir());assert len(names)==15 and all(p.is_file() for p in names)
    zp=out.parent/('Resultados_SKAB_1_27_Exploracao_Agrupamento'+('' if out==out_base else '_'+out.name.split(out_base.name+'_',1)[-1])+'.zip')
    if zp.exists(): zp=zp.with_name(zp.stem+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.zip')
    with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in names:z.write(p,p.name)
    with zipfile.ZipFile(zp) as z: assert z.testzip() is None
    print(f'ETAPA 1.27 CONCLUIDA | {len(df)} observacoes | K={best} | {len(names)} arquivos')
    print('Variancia PC1+PC2:',float(ptab.Variancia_acumulada.iloc[1]));print(summary.to_string(index=False));print('ZIP:',zp)
    if download:
        from google.colab import files
        files.download(str(zp))
    return zp

if __name__=='__main__':
    if not ROOT.is_dir():
        raise FileNotFoundError('Monte o Google Drive antes de executar.')
    R=ROOT/'02_resultados_C2';B=R/'08_experimento_normal'
    run(B/'01_preparacao_1_20_B'/'dados_pontuais_normal_SKAB_1_20_B.npz',B/'04_avaliacao_comparativa_1_20_E'/'previsoes_avaliadas_SKAB_1_20_E.csv',R/'07_avaliacao_validacao'/'exploracao_agrupamento_1_27',download=True)

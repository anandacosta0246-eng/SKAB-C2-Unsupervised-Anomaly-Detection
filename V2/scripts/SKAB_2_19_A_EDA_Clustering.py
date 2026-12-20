"""SKAB V2 C2: descriptive EDA and exploratory K-means, independent of frozen detectors."""
import argparse, datetime, hashlib, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from threadpoolctl import threadpool_limits
import sklearn, joblib

SENSORS=['Accelerometer1RMS','Accelerometer2RMS','Current','Pressure','Temperature','Thermocouple','Voltage','Volume Flow RateRMS']
SHORT=['Accelerometer 1','Accelerometer 2','Current','Pressure','Temperature','Thermocouple','Voltage','Flow rate']
KEY=['experiment','row_id']; SEED=42
ZIP='Resultados_SKAB_2_19_A_EDA_Clustering.zip'
SOURCES={
'03':('Resultados_SKAB_2_03_Preparacao_Temporal.zip','5490325e8a1149639c644c90e29685318cdcec32a1c305b5cab293fb3a5784a9'),
'14':('Resultados_SKAB_2_14_Avaliacao_Final_Teste.zip','b3260336174d1041b821e9cb280c006381e7f81115cf057e4f82cd0529aed5da'),
'18B':('Resultados_SKAB_2_18_B_Incerteza.zip','79113f86e68d0e3cca4d2756b940b6daeb62f008c9323a7a1b83a39ef09cc764')}

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
def need(ok,msg):
    if not ok:raise ValueError(msg)

def analyze(train,test,out,dpi,check):
    # Labels only define normal-fit eligibility and post-hoc descriptive categories.
    normal=train[train.anomaly.eq(0)].copy(); sc=StandardScaler().fit(normal[SENSORS]); x=sc.transform(normal[SENSORS]);
    check(np.isfinite(x).all() and np.allclose(x.mean(0),0,atol=1e-8),'Normal-only standardized fit')
    pca=PCA(n_components=8,svd_solver='full').fit(x)
    check(np.isclose(pca.explained_variance_ratio_.sum(),1),'Full PCA variance')
    rng=np.random.default_rng(SEED); sample=np.sort(rng.choice(len(x),min(4000,len(x)),replace=False)); rows=[]; candidates={}
    with threadpool_limits(limits=2):
        for k in range(2,7):
            km=KMeans(n_clusters=k,n_init=20,random_state=SEED,max_iter=300).fit(x)
            lab=km.labels_[sample]; check(len(np.unique(km.labels_))==k and len(np.unique(lab))==k,f'All clusters represented: k={k}')
            sil=float(silhouette_score(x[sample],lab)); rows.append(dict(k=k,silhouette=sil,inertia=float(km.inertia_),davies_bouldin=float(davies_bouldin_score(x,km.labels_)),calinski_harabasz=float(calinski_harabasz_score(x,km.labels_)),sample_n=len(sample),min_cluster_size=int(np.bincount(km.labels_).min())))
            candidates[k]=km;print(f'k={k}: silhouette={sil:.6f}',flush=True)
    ranking=pd.DataFrame(rows).sort_values(['silhouette','k'],ascending=[False,True]); k=int(ranking.iloc[0].k);km=candidates[k]; ranking['selected']=ranking.k.eq(k);ranking.to_csv(out/'kmeans_selection_2_19_A.csv',index=False)
    normal.iloc[sample][KEY].to_csv(out/'silhouette_sample_2_19_A.csv',index=False)
    pc=pd.DataFrame({'component':np.arange(1,9),'explained_variance':pca.explained_variance_,'variance_ratio':pca.explained_variance_ratio_,'cumulative_ratio':np.cumsum(pca.explained_variance_ratio_)})
    pc.to_csv(out/'pca_variance_2_19_A.csv',index=False)
    pd.DataFrame(pca.components_.T,index=SENSORS,columns=[f'PC{i}' for i in range(1,9)]).rename_axis('sensor').to_csv(out/'pca_coefficients_2_19_A.csv')
    pd.DataFrame({'sensor':SENSORS,'mean_normal_train':sc.mean_,'scale_normal_train':sc.scale_}).to_csv(out/'scaler_2_19_A.csv',index=False)
    centers=pd.DataFrame(km.cluster_centers_,columns=SENSORS); centers.insert(0,'cluster',range(k)); centers.to_csv(out/'cluster_centroids_2_19_A.csv',index=False)
    models=out/'exploratory_models';models.mkdir();joblib.dump(sc,models/'scaler.joblib');joblib.dump(pca,models/'pca.joblib');joblib.dump(km,models/'kmeans.joblib')
    frames=[];stats=[];corrs=[]
    for name,d in [('development',train),('test',test)]:
        a=sc.transform(d[SENSORS]);p=pca.transform(a); labels=km.predict(a);dist=km.transform(a).min(1)
        f=d[KEY+['datetime','family','segmento','anomaly','changepoint']].copy();f['partition']=name;f['cluster']=labels;f['distance_to_centroid']=dist
        for j in range(8):f[f'PC{j+1}']=p[:,j]
        check(len(f)==len(d) and np.isfinite(p).all() and np.isfinite(dist).all() and f.cluster.between(0,k-1).all(),f'Complete exploratory projection: {name}');frames.append(f)
        for condition,g in [('all',d),('normal',d[d.anomaly.eq(0)]),('anomalous',d[d.anomaly.eq(1)])]:
            for s in SENSORS:
                v=g[s];stats.append(dict(partition=name,condition=condition,sensor=s,n=len(v),mean=v.mean(),std=v.std(),min=v.min(),q25=v.quantile(.25),median=v.median(),q75=v.quantile(.75),max=v.max()))
            for method in ['pearson','spearman']:
                c=g[SENSORS].corr(method=method)
                for s in SENSORS:
                    for t in SENSORS:corrs.append(dict(partition=name,condition=condition,method=method,sensor_1=s,sensor_2=t,correlation=c.loc[s,t]))
    f=pd.concat(frames,ignore_index=True);check(not f.duplicated(KEY).any() and len(f)==len(train)+len(test),'Unique full coverage')
    f.to_csv(out/'exploratory_assignments_2_19_A.csv',index=False);pd.DataFrame(stats).to_csv(out/'descriptive_statistics_2_19_A.csv',index=False);pd.DataFrame(corrs).to_csv(out/'correlations_2_19_A.csv',index=False)
    composition=f.groupby(['partition','cluster'],as_index=False).agg(n=('anomaly','size'),anomalous=('anomaly','sum'));composition['normal']=composition.n-composition.anomalous;composition['anomaly_fraction']=composition.anomalous/composition.n
    composition.to_csv(out/'cluster_composition_2_19_A.csv',index=False)
    f.groupby(['partition','family','cluster','anomaly']).size().rename('n').reset_index().to_csv(out/'cluster_family_2_19_A.csv',index=False)
    f.groupby(['partition','experiment','cluster','anomaly']).size().rename('n').reset_index().to_csv(out/'cluster_experiment_2_19_A.csv',index=False)
    check(composition.n.sum()==len(f) and composition.anomalous.sum()==f.anomaly.sum(),'Cluster composition reconciliation')
    png=out/'en/graficos_png';pdf=out/'en/graficos_pdf';png.mkdir(parents=True);pdf.mkdir(parents=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'figure.facecolor':'white','savefig.facecolor':'white'})
    files=[]
    def save(fig,name):
        fig.tight_layout();fig.savefig(png/f'{name}.png',dpi=dpi,bbox_inches='tight');fig.savefig(pdf/f'{name}.pdf',dpi=dpi,bbox_inches='tight');plt.close(fig);files.append(name);print('Figure:',name,flush=True)
    fig,ax=plt.subplots(figsize=(8,4));ax.bar(pc.component,pc.variance_ratio*100,color='#35618D',label='Individual');ax.plot(pc.component,pc.cumulative_ratio*100,'o-',color='#B95263',label='Cumulative');ax.set(xlabel='Principal component',ylabel='Explained variance (%)',xticks=range(1,9),ylim=(0,105),title='PCA fitted on normal development observations');ax.legend();save(fig,'01_pca_variance')
    fig,ax=plt.subplots(figsize=(8,4.8));im=ax.imshow(pca.components_.T,cmap='RdBu_r',vmin=-1,vmax=1,aspect='auto');ax.set(xticks=range(8),xticklabels=[f'PC{i}' for i in range(1,9)],yticks=range(8),yticklabels=SHORT,title='PCA component coefficients');fig.colorbar(im,ax=ax,label='Coefficient');save(fig,'02_pca_coefficients')
    fig,axs=plt.subplots(1,2,figsize=(10,4));r=ranking.sort_values('k');axs[0].plot(r.k,r.silhouette,'o-',color='#35618D');axs[0].scatter([k],[ranking.iloc[0].silhouette],marker='*',s=130,color='#B95263',label='Selected');axs[0].legend();axs[0].set(xlabel='Number of clusters',ylabel='Silhouette score',xticks=range(2,7));axs[1].plot(r.k,r.inertia,'o-',color='#238C83');axs[1].set(xlabel='Number of clusters',ylabel='Within-cluster sum of squares',xticks=range(2,7));fig.suptitle('K-means selection using normal development data only');save(fig,'03_kmeans_selection')
    fig,axs=plt.subplots(1,2,figsize=(11,5),sharex=True,sharey=True);colors=plt.get_cmap('tab10')
    for ax,(name,g) in zip(axs,f.groupby('partition',sort=False)):
        for c,h in g.groupby('cluster'):ax.scatter(h.PC1,h.PC2,s=3,alpha=.42,color=colors(int(c)),label=f'Cluster {c+1}',rasterized=True)
        ax.set(title=name.capitalize(),xlabel=f'PC1 ({pc.variance_ratio.iloc[0]*100:.1f}%)');ax.legend(markerscale=3,fontsize=8)
    axs[0].set_ylabel(f'PC2 ({pc.variance_ratio.iloc[1]*100:.1f}%)');fig.suptitle('Fixed K-means clusters in PCA projection');save(fig,'04_cluster_projection')
    fig,axs=plt.subplots(1,2,figsize=(11,5),sharex=True,sharey=True)
    for ax,(name,g) in zip(axs,f.groupby('partition',sort=False)):
        for y,c,l in [(0,'#35618D','Normal'),(1,'#B95263','Anomalous')]:
            h=g[g.anomaly.eq(y)];ax.scatter(h.PC1,h.PC2,s=3,alpha=.4,color=c,label=l,rasterized=True)
        ax.set(title=name.capitalize(),xlabel='PC1');ax.legend(markerscale=3)
    axs[0].set_ylabel('PC2');fig.suptitle('PCA projection with labels for post-hoc interpretation');save(fig,'05_class_projection')
    fig,ax=plt.subplots(figsize=(9,4.6));v=km.cluster_centers_;lim=max(1,np.abs(v).max());im=ax.imshow(v,aspect='auto',cmap='RdBu_r',vmin=-lim,vmax=lim);ax.set(xticks=range(8),xticklabels=SHORT,yticks=range(k),yticklabels=[f'Cluster {i+1}' for i in range(k)],title='K-means centroids in standardized sensor space');plt.setp(ax.get_xticklabels(),rotation=35,ha='right');fig.colorbar(im,ax=ax,label='Standardized value');save(fig,'06_centroid_profiles')
    fig,axs=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax,(name,g) in zip(axs,composition.groupby('partition',sort=False)):
        q=g.set_index('cluster').reindex(range(k),fill_value=0);ax.bar(range(k),q.normal,color='#35618D',label='Normal');ax.bar(range(k),q.anomalous,bottom=q.normal,color='#B95263',label='Anomalous');ax.set(title=name.capitalize(),xlabel='Cluster',xticks=range(k),xticklabels=range(1,k+1));ax.legend()
    axs[0].set_ylabel('Observations');fig.suptitle('Post-hoc class composition of clusters');save(fig,'07_cluster_composition')
    fig,axs=plt.subplots(1,2,figsize=(12,5.8));
    for ax,d,name in [(axs[0],normal,'Normal development'),(axs[1],test,'Full test (descriptive only)')]:
        im=ax.imshow(d[SENSORS].corr().values,cmap='RdBu_r',vmin=-1,vmax=1);ax.set(xticks=range(8),xticklabels=SHORT,yticks=range(8),yticklabels=SHORT,title=name);plt.setp(ax.get_xticklabels(),rotation=60,ha='right');fig.colorbar(im,ax=ax,shrink=.65,label='Pearson r')
    save(fig,'08_sensor_correlations')
    check(len(files)==8 and len(list(png.glob('*.png')))==len(list(pdf.glob('*.pdf')))==8,'Eight figures in each format')
    return k,float(ranking.iloc[0].silhouette),len(files)

def main(root,dpi):
    v=root.resolve()/'SKAB_V2_C2';need(v.is_dir(),'SKAB V2 folder missing');checks=[];sources={}
    def check(ok,msg):
        checks.append({'verificacao':msg,'resultado':'OK' if ok else 'FALHA'});print(checks[-1]['resultado'],msg,flush=True);need(ok,msg)
    packs={}
    for code,(name,h) in SOURCES.items():
        matches=[p for p in v.rglob(name) if sha(p)==h];check(len(matches)==1,f'Pinned source {code} (unique matching hash)');p=matches[0];packs[code]=p;sources[p]=h
        with zipfile.ZipFile(p) as z:check(z.testzip() is None,f'ZIP integrity {code}')
    with zipfile.ZipFile(packs['03']) as z:
        inv=pd.read_csv(z.open('inventario_dados_preparados_2_03.csv'));check(json.loads(z.read('status_2_03.json'))['status']=='PREPARACAO_TEMPORAL_OK','Temporal preparation approved')
    frames={}
    for part,n,nn,ex in [('train',29466,19163,27),('test',7935,5171,7)]:
        r=inv[inv.arquivo.eq(f'dados_preparados/dados_temporais_{part}_2_03.csv')];check(len(r)==1,f'Inventory {part}');r=r.iloc[0];p=packs['03'].parent/r.arquivo;check(p.is_file() and sha(p)==r.sha256,f'Pinned raw temporal table {part}');sources[p]=r.sha256
        d=pd.read_csv(p).sort_values(KEY).reset_index(drop=True);check(len(d)==n==r.linhas and d.anomaly.eq(0).sum()==nn and d.anomaly.isin([0,1]).all() and d.experiment.nunique()==ex and d.split.eq(part).all() and not d.duplicated(KEY).any() and np.isfinite(d[SENSORS].to_numpy(float)).all(),f'Identity and coverage {part}');frames[part]=d
    train,test=frames['train'],frames['test'];check(not set(train.experiment)&set(test.experiment),'No experiment overlap')
    with zipfile.ZipFile(packs['14']) as z:
        d=pd.read_csv(z.open('previsoes_teste_2_14.csv'));b=d[d.modelo.eq('IF')].sort_values(KEY).reset_index(drop=True)
        check(len(b)==len(test) and b[KEY].equals(test[KEY]) and np.array_equal(b.y_true,test.anomaly) and np.array_equal(b.changepoint,test.changepoint) and np.array_equal(pd.to_datetime(b.datetime),pd.to_datetime(test.datetime)),'Test identities and labels agree with frozen evaluation')
    with zipfile.ZipFile(packs['18B']) as z:check(json.loads(z.read('status_2_18_B.json'))['status']=='INCERTEZA_OK','Uncertainty stage approved')
    out=v/'12_resultados_consolidados'/('2_19_A_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'));out.mkdir(parents=True)
    k,sil,nfig=analyze(train,test,out,dpi,check)
    for p,h in sources.items():check(sha(p)==h,'Source preserved: '+p.name)
    pd.DataFrame(checks).to_csv(out/'auditoria_2_19_A.csv',index=False);pd.DataFrame([{'arquivo':str(p.relative_to(v)),'sha256':h} for p,h in sources.items()]).to_csv(out/'fontes_2_19_A.csv',index=False)
    dump(out/'politica_2_19_A.json',dict(fit='normal development only; 8 standardized sensors; exploratory full PCA; KMeans on all 8 standardized features, not just PC1/PC2',selection='maximum silhouette on fixed sample of up to 4000 normal development rows; ties smaller k; in-sample descriptive criterion',k_candidates=list(range(2,7)),seed=SEED,n_init=20,test='fixed transforms and descriptive labels only',labels='normal fit eligibility and post-hoc interpretation; no labels as features',detectors_retrained=False,thresholds_changed=False,exploratory_models_fitted=True,cluster_ids='arbitrary zero-based IDs in tables; one-based in plots',scatter='rasterized point layers in PDF, text/axes vector',versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__)))
    status=dict(status='EDA_CLUSTERING_OK',verificacoes_ok=len(checks),verificacoes_falha=0,n_development=len(train),n_normal_fit=int(train.anomaly.eq(0).sum()),n_test=len(test),selected_k=k,silhouette=sil,figures=nfig,dpi_png=dpi,language='en',detectors_retrained=False,thresholds_changed=False);dump(out/'status_2_19_A.json',status)
    pd.DataFrame([{'arquivo':str(p.relative_to(out)),'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(out.rglob('*')) if p.is_file()]).to_csv(out/'inventario_2_19_A.csv',index=False)
    with zipfile.ZipFile(out/ZIP,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p.name!=ZIP:z.write(p,str(p.relative_to(out)))
    print(json.dumps(status,indent=2));print('PASTA:',out);print('RESULTADO: EDA_CLUSTERING_OK')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--root',type=Path,required=True);a.add_argument('--dpi',type=int,default=600);args=a.parse_args();need(72<=args.dpi<=1200,'Invalid DPI');main(args.root,args.dpi)

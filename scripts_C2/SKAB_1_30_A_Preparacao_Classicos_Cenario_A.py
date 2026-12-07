"""Cenario A: treino nas primeiras 400 linhas de cada experimento.
Parte A: preparar e ajustar quatro detectores classicos. Nao avaliar o teste A.
Nao reutiliza pesos, normalizacao ou limiares do cenario B.
"""
from pathlib import Path
import hashlib, json, zipfile, tempfile, shutil
import numpy as np
import pandas as pd
import sklearn, joblib
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

ROOT=Path('/content/drive/MyDrive/Processamento_IA_Trabalho_C2/SKAB_V1_C2')
SENSORES=['Accelerometer1RMS','Accelerometer2RMS','Current','Pressure','Temperature','Thermocouple','Voltage','Volume Flow RateRMS']
SEED=42

def check(ok,msg):
    if not ok: raise RuntimeError(msg)

def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def readj(p): return json.loads(Path(p).read_text(encoding='utf-8'))

def attrs(w,order):
    w=np.asarray(w,dtype=np.float64)
    a=[w.mean(1),np.median(w,axis=1),w.std(1,ddof=0),w[:,-1,:],w[:,-1,:]-w[:,0,:],np.abs(np.diff(w,axis=1)).mean(1)]
    return np.concatenate(a,axis=1) if order=='estatistica' else np.stack(a,axis=2).reshape(len(w),48)

def prepare(raw):
    raw=raw.sort_values(['experiment','row_id']).reset_index(drop=True)
    x=raw[SENSORES].to_numpy(dtype=np.float64)
    check(np.isfinite(x).all(),'Sinais de treino nao finitos')
    med=np.median(x,axis=0); q25,q75=np.percentile(x,[25,75],axis=0); iqr=q75-q25; scale=np.where(iqr==0,1,iqr)
    xn=(x-med)/scale; windows=[]; meta=[]
    for exp,g in raw.groupby('experiment',sort=False):
        t=g.datetime.to_numpy(dtype='datetime64[ns]'); dt=np.diff(t)/np.timedelta64(1,'s');check(np.all(dt>0),f'Timestamps invalidos: {exp}')
        inds=g.index.to_numpy(); ids=g.row_id.to_numpy(); cuts=np.r_[0,np.flatnonzero(dt>2)+1,len(g)]
        for a,b in zip(cuts[:-1],cuts[1:]):
            for i in range(int(a),int(b)-59,10):
                windows.append(xn[inds[i:i+60]])
                meta.append((exp,int(ids[i]),int(ids[i+59])))
    check(len(windows)>0,'Sem janelas completas de treino')
    w=np.asarray(windows,dtype=np.float32); meta=pd.DataFrame(meta,columns=['experiment','inicio','fim'])
    check(w.shape==(len(meta),60,8) and not meta.duplicated().any() and (meta.fim<400).all(),'Janelas invalidas')
    return raw,xn,med,iqr,scale,w,meta

def fit_classics(x,w):
    scp=StandardScaler().fit(x); xp=scp.transform(x); pca=PCA(n_components=.95,svd_solver='full').fit(xp); z=pca.transform(xp)
    check(np.all(pca.explained_variance_>0),'PCA com variancia nula')
    t2=np.sum(z**2/pca.explained_variance_,axis=1); spe=np.sum((xp-pca.inverse_transform(z))**2,axis=1)
    print('PCA ajustado:',pca.n_components_,'componentes',flush=True)
    fi=attrs(w,'estatistica'); si=StandardScaler().fit(fi); fi=si.transform(fi)
    iso=IsolationForest(n_estimators=300,max_samples=256,contamination='auto',max_features=1.0,bootstrap=False,n_jobs=-1,random_state=SEED).fit(fi); a=-iso.score_samples(fi)
    print('Isolation Forest ajustado',flush=True)
    fs=attrs(w,'sensor'); ss=StandardScaler().fit(fs); fs=ss.transform(fs)
    svm=OneClassSVM(kernel='rbf',gamma='scale',nu=.05,cache_size=200,tol=.001,shrinking=True).fit(fs); b=-svm.score_samples(fs)
    print('One-Class SVM ajustado',flush=True)
    scores={'PCA_T2':t2,'PCA_SPE':spe,'Isolation_Forest':a,'One_Class_SVM':b}
    check(all(np.isfinite(s).all() for s in scores.values()),'Scores invalidos')
    lim={k:float(np.percentile(s,95)) for k,s in scores.items()}
    models={'pca':pca,'scaler_pca':scp,'isolation_forest':iso,'scaler_if':si,'one_class_svm':svm,'scaler_svm':ss,'limiares':lim,'sensores':SENSORES}
    return models,scores

def main(root=ROOT,download=True):
    root=Path(root); R=root/'02_resultados_C2'; P=root/'01_pacote_extraido/SKAB_V1_SHARED'; F=R/'07_avaliacao_validacao/congelamento_cenario_B_1_28'; B=R/'09_teste_independente_B_1_29_B'; out=R/'10_benchmark_A_1_30'/'01_preparacao_classicos'
    check(not out.exists(),f'Saida ja existe: {out}. Nao sobrescrever; confira os resultados existentes.')
    bp=readj(B/'politica_teste_SKAB_1_29_B.json'); fp=readj(F/'politica_congelamento_SKAB_1_28.json')
    check(bp['cenario']=='B' and bp['particao']=='test' and bp['teste_utilizado'] and not bp['novos_treinamentos'] and not bp['recalibracao'] and bp['sha256_congelamento']==sha(F/'politica_congelamento_SKAB_1_28.json'),'Teste B ou congelamento invalido')
    inv=pd.read_csv(F/'inventario_hashes_SKAB_1_28.csv');check(len(inv)==47 and dict(zip(inv.arquivo,inv.sha256))==fp['hashes'],'Inventario B invalido')
    for r in inv.itertuples(): check(sha(root/r.arquivo)==r.sha256,f'Hash B divergente: {r.arquivo}')
    check(list(fp['sensores'])==SENSORES,'Sensores divergentes')
    # A mesma copia do manifesto compartilhado ja congelada em B.
    man=pd.read_csv(P/'02_Protocol/SKAB_V1_split_manifest.csv'); a=man[man.scenario.eq('A')]; tr=a[a.split.eq('train')].sort_values('experiment'); te=a[a.split.eq('test')].sort_values('experiment')
    check(len(tr)==len(te)==34 and tr.experiment.is_unique and te.experiment.is_unique and tr.experiment.tolist()==te.experiment.tolist(),'Manifesto A invalido')
    check(tr.start_row.eq(0).all() and tr.end_row_exclusive.eq(400).all() and te.start_row.eq(400).all() and (te.end_row_exclusive-te.start_row).sum()==23801,'Particoes A divergentes')
    # Hashes originais registrados na auditoria do pacote (nao calculados dos dados atuais).
    expected=HASHES_RAW
    check(set(tr.experiment)==set(expected),'Experimentos A divergentes')
    raw=[]; hashes={}
    for r in tr.itertuples():
        f=P/'01_Data/data'/r.experiment; h=sha(f);check(h==expected[r.experiment],f'Hash bruto divergente: {r.experiment}');hashes[r.experiment]=h
        # Apenas primeiras 400 linhas, sem ler rotulos para o ajuste.
        g=pd.read_csv(f,sep=';',nrows=400,usecols=SENSORES+['datetime']);check(len(g)==400,f'Treino incompleto: {r.experiment}');g['datetime']=pd.to_datetime(g.datetime);g['experiment']=r.experiment;g['row_id']=np.arange(400);raw.append(g)
    raw=pd.concat(raw,ignore_index=True);check(len(raw)==13600,'Treino A incompleto')
    raw,x,med,iqr,scale,w,meta=prepare(raw)
    print('Treino A:',len(raw),'pontos;',len(w),'janelas completas; nenhum trecho de teste usado no ajuste',flush=True)
    models,scores=fit_classics(x,w)
    # Auditoria dos rotulos apenas depois do ajuste; nao altera os modelos.
    audit=[]
    for r in tr.itertuples():
        g=pd.read_csv(P/'01_Data/data'/r.experiment,sep=';',nrows=400,usecols=['anomaly']);check(len(g)==400 and g.anomaly.isin([0,1]).all(),'Rotulos treino invalidos');n=int(g.anomaly.sum());audit.append(dict(experiment=r.experiment,Observacoes=400,Normais=400-n,Anomalas=n,Janelas=int(meta.experiment.eq(r.experiment).sum())))
    audit=pd.DataFrame(audit);check(int(audit.loc[audit.experiment.eq('other/2.csv'),'Anomalas'].iloc[0])==296,'Caso other/2 divergente do protocolo')
    summary=pd.DataFrame([dict(Modelo=k,N_scores=len(v),Limiar_P95=models['limiares'][k],Sinalizadas_treino=int((v>models['limiares'][k]).sum()),Taxa_treino_pct=100*np.mean(v>models['limiares'][k])) for k,v in scores.items()])
    out.parent.mkdir(parents=True,exist_ok=True); tmp=Path(tempfile.mkdtemp(prefix='A_1_30_',dir=out.parent))
    try:
        joblib.dump(models,tmp/'modelos_classicos_SKAB_1_30_A.joblib')
        np.savez_compressed(tmp/'dados_treino_SKAB_1_30_A.npz',X_pontual=x,X=w,sensores=np.array(SENSORES),mediana=med,iqr=iqr,escala=scale,experimentos_pontuais=raw.experiment.to_numpy(dtype=str),row_id_pontual=raw.row_id.to_numpy(),experimentos=meta.experiment.to_numpy(dtype=str),inicio=meta.inicio.to_numpy(),fim=meta.fim.to_numpy())
        np.savez_compressed(tmp/'scores_treino_classicos_SKAB_1_30_A.npz',**scores)
        audit.to_csv(tmp/'auditoria_treino_SKAB_1_30_A.csv',index=False);meta.to_csv(tmp/'metadados_janelas_SKAB_1_30_A.csv',index=False);summary.to_csv(tmp/'limiares_classicos_SKAB_1_30_A.csv',index=False)
        pd.DataFrame({'Sensor':SENSORES,'Mediana':med,'IQR':iqr,'Escala':scale}).to_csv(tmp/'normalizacao_SKAB_1_30_A.csv',index=False)
        pca=models['pca']; pd.DataFrame({'PC':np.arange(1,pca.n_components_+1),'Variancia_explicada':pca.explained_variance_ratio_,'Variancia_acumulada':np.cumsum(pca.explained_variance_ratio_)}).to_csv(tmp/'variancia_PCA_SKAB_1_30_A.csv',index=False)
        pol=dict(etapa='1.30.A',cenario='A',regime='Original_sem_selecao_rotulos',benchmark='particao oficial, pipeline proprio; nao equivale automaticamente ao leaderboard',n_treino=13600,n_teste_reservado=23801,experimentos=34,janelas=len(w),janela=60,passo_treino=10,lacuna_maxima_s=2,percentil=95,regra='score > limiar',normalizacao='mediana/IQR apenas treino A, sem clipping',rotulos_usados_no_ajuste=False,rotulos_treino_auditados_apos_ajuste=True,anomalias_treino=int(audit.Anomalas.sum()),teste_A_avaliado=False,pesos_B_reutilizados=False,limiares_B_reutilizados=False,hiperparametros='mesma familia e configuracao de referencia definida antes do teste B, nao selecionada por resultados de B',lstmpendente=True,plano_LSTM={'arquitetura':[64,32,32,64],'janela':60,'batch_size':32,'max_epocas':200,'patience':25,'seed':42,'learning_rate':.001,'clipnorm':1.0,'monitoramento':'grupo de experimentos de treino A; nenhuma observacao do teste A','limiar':'P95 do treino A'},hashes_raw=hashes,sha256_politica_B=sha(B/'politica_teste_SKAB_1_29_B.json'),sha256_script=sha(Path(__file__)),versoes={'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__},hashes_produtos={p.name:sha(p) for p in sorted(tmp.iterdir())})
        (tmp/'politica_SKAB_1_30_A.json').write_text(json.dumps(pol,indent=2,ensure_ascii=False),encoding='utf-8')
        # ZIP leve de auditoria; modelos e matrizes permanecem no Drive para a proxima etapa.
        zp=tmp/'Resultados_SKAB_1_30_A_Preparacao_Classicos.zip'
        with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(tmp.iterdir()):
                if f.suffix in {'.csv','.json'}: z.write(f,f.name)
        check(not out.exists(),'Saida surgiu durante a execucao; nao sobrescrever');tmp.rename(out)
    except BaseException:
        print('Saida parcial (nao substituir resultados):',tmp);raise
    print(summary.to_string(index=False));print('Anomalias presentes no treino oficial:',int(audit.Anomalas.sum()));print(f'ETAPA 1.30.A CONCLUIDA | 13600 pontos | {len(w)} janelas | 4 detectores | teste A nao avaliado');print('ZIP:',out/zp.name)
    if download:
        from google.colab import files
        files.download(str(out/zp.name))
    return out/zp.name

HASHES_RAW = {'other/1.csv': '3beaf861bdfe9b4f4eff8e7567c1dd3f506fbd0ce667fc9399d04bd2dc70623d', 'other/10.csv': '72683644f6f17689f619076a66a9ec02cbc0502bd669924c4c33951d1bdad9b0', 'other/11.csv': '98a2fff3b6516205ae2e12f2dd30d7f08465fe4321a1bd5cf823396985ecb37b', 'other/12.csv': 'b0882efbcf2669223ae78bee61c9f10074a9b2375f0e86b8957ae5ce4aad1e72', 'other/13.csv': 'b3f1da02064d11234836a9fa1a2536bb0d3b6c6998ab60b0b71869b98e94d860', 'other/14.csv': 'c7f361e55397cc9efd4a76b6876111eda79b650d10aeb007342ca5972152eaef', 'other/2.csv': '951c326bf36366fa7615b8f28d22f80b3878036069a690f42b3e223737a6a8d1', 'other/3.csv': 'f3c19a89f74f62a475c246b9263f161f7a734dd88304de803939cebaa55c7ebd', 'other/4.csv': '56ca23f4eb61d1347d079eb9a35c60a59b8b64e160c00dd0c2ec69e0df0b2a4b', 'other/5.csv': '7347b326df3a92c0810c69add0e5621939af7a1c1cb4755081d088e72d36920f', 'other/6.csv': 'eb8f05622a62c855040ea358b87be35fb1a4a3720ba0610569bab384db4b6e04', 'other/7.csv': '1bee14f49bfc817ba2c335fb427baa71153d8f8ab52e72652f15f74e4b77daec', 'other/8.csv': '12c138ed99c198e0a7ece886fe01bfd16bbdde206fad6c5d74322b6b9d6488d0', 'other/9.csv': '11c4514b0bc706acff637fea6707ad9258ac878fe9dff3d0b11d2b618d94d8ea', 'valve1/0.csv': '16af3f71313a23dd33d9b7b8065d836d05c3f9257588881cc7fbe07c076d9dc8', 'valve1/1.csv': 'fe4493bf805baef4e6dfb864094275d8cc2ea80a16b3735e2752b18b6aefd812', 'valve1/10.csv': 'ee16be8e4b870c779491e3d1dc9e0ecbfaf29eb013e032abff7a33f2cbbfe2ad', 'valve1/11.csv': '89660fae4ed5c918db014409bbbc29f498fd99c7e956fab2620d18dea700a973', 'valve1/12.csv': '90adfa9bc86d4556e6a4ce734436fd5685af79c189cd9828f8df75a7f468ce07', 'valve1/13.csv': 'd6cb6a97437215d3066a87e1fcc5fa4e68017629c043c5315920e3cf1060841c', 'valve1/14.csv': '5f0bb9bc33c5e6c259263e32e25915c4d24c82b0a94554d48808626da05c1d71', 'valve1/15.csv': '75cc86ab25d7091eee024739fa06d048753480d5d7d1507077231cab4f1b7a7e', 'valve1/2.csv': '90492413469261886c8896c327241448df5da73fd7739cabfec8dd82de3c0ce4', 'valve1/3.csv': 'cb6afea108eddfd8447307e405f86bbb764b8d8e9130d7849a46e1303e19b8b2', 'valve1/4.csv': '983aed9dc09991a57911091373c580e1b86d06aa983cd51678f108fd8d709654', 'valve1/5.csv': '78974991ec87b7f9b9b6b2944f4b525468a9beb36c59b06cd7650d9a15eca14a', 'valve1/6.csv': '97469c0e0c9c0e0ee5d30794f1f36c6785df5816a112a8b16c59637e8c894685', 'valve1/7.csv': 'ca2c9c6d6fa302c642acec6fbedac495bd12fececeee0a755d45a54e340e0f30', 'valve1/8.csv': '0c4afb92248b5b35b4c9d734a91ed8318346901f04579074903730569e60416c', 'valve1/9.csv': '2aa1ae1b2ff505caecda24802b877dc686924bbbeeb7e7db4faa261efb5ed5bd', 'valve2/0.csv': 'a6670e7a68c7c6ba62c649bd9d350633e80db624578e9529f2b736ced5e32bde', 'valve2/1.csv': 'b35d27f664eb0851ab73e5eb06633404c7eeaf532edff7e40c68eb9379f2012b', 'valve2/2.csv': '2c3005cf28b88db715b7f4694e826ff252cba4dbb1eba679b040961f80477e60', 'valve2/3.csv': '86927555d5c523e587d41500bd5dee4e2468289ec1b988ac17755aeae697d7f8'}

if __name__=='__main__': main()

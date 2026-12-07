"""Audit frozen models on validation ONLY before the independent test.
No fit, no threshold calibration, no test data access.
"""
from pathlib import Path
import hashlib, json, zipfile, os
os.environ.setdefault('TF_DETERMINISTIC_OPS','1')
import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
ROOT=Path('/content/drive/MyDrive/Processamento_IA_Trabalho_C2/SKAB_V1_C2')
ID=['experiment','row_id']; K=['Modelo','Regime']
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def load_npz(p):
    with np.load(p,allow_pickle=False) as z: return {k:z[k] for k in z.files}
def find_obj(obj,cls):
    found=[]; seen=set()
    def visit(x):
        if id(x) in seen:return
        seen.add(id(x))
        if isinstance(x,cls):found.append(x)
        elif isinstance(x,dict):
            for v in x.values():visit(v)
        elif isinstance(x,(tuple,list)):
            for v in x:visit(v)
        elif hasattr(x,'named_steps'):visit(dict(x.named_steps))
    visit(obj); require(len(found)==1,f'{cls.__name__}: {len(found)} objetos');return found[0]
def attrs(X,order):
    X=np.asarray(X,dtype=np.float64)
    a=[X.mean(1),np.median(X,axis=1),X.std(1,ddof=0),X[:,-1,:],X[:,-1,:]-X[:,0,:],np.abs(np.diff(X,axis=1)).mean(1)]
    return np.concatenate(a,axis=1) if order=='estatistica' else np.stack(a,axis=2).reshape(len(X),48)
def make_windows(x,t):
    d=np.diff(t)/np.timedelta64(1,'s');require(np.all(d>0),'Timestamps nao estritamente crescentes')
    w=np.empty((len(x),60,8),dtype=np.float32); pad=np.empty(len(x),dtype=int);start=0
    for j in range(len(x)):
        if j and d[j-1]>2:start=j
        lo=max(start,j-59); block=x[lo:j+1]; k=60-len(block);pad[j]=k
        w[j,:k]=x[lo];w[j,k:]=block
    return w,pad
def aligned(arr,exp,row,target):
    idx=pd.MultiIndex.from_arrays([exp,row],names=ID); require(idx.is_unique,'IDs duplicados no NPZ')
    pos=idx.get_indexer(pd.MultiIndex.from_frame(target[ID]));require(len(idx)==len(target) and np.all(pos>=0),'IDs NPZ divergentes');return arr[pos]
def main(root=ROOT):
    root=Path(root); R=root/'02_resultados_C2'; V=R/'07_avaliacao_validacao'; freeze=V/'congelamento_cenario_B_1_28'
    policy=json.loads((freeze/'politica_congelamento_SKAB_1_28.json').read_text());cfg=pd.read_csv(freeze/'configuracoes_SKAB_1_28.csv');inv=pd.read_csv(freeze/'inventario_hashes_SKAB_1_28.csv')
    require(policy['cenario']=='B' and not policy['teste_utilizado'] and len(cfg)==10 and len(inv)==47,'Congelamento invalido')
    require(dict(zip(inv.arquivo,inv.sha256))==policy['hashes'],'Inventario e politica divergentes')
    for r in inv.itertuples():
        p=root/r.arquivo;require(p.is_file() and p.stat().st_size==r.bytes and digest(p)==r.sha256,f'Hash divergente: {r.arquivo}')
    print('47 hashes conferidos; nenhum arquivo bruto de teste sera aberto',flush=True)
    def frozen(name):
        ps=[root/a for a in inv.arquivo if Path(a).name==name];require(len(ps)==1,f'Arquivo congelado ausente/ambiguo: {name}');return ps[0]
    S=policy['sensores'];ref=pd.read_csv(frozen('previsoes_avaliadas_SKAB_1_20_E.csv')); target=ref[(ref.Modelo=='Isolation_Forest')&(ref.Regime=='Original')][ID+['datetime','y_true','changepoint']].sort_values(ID).reset_index(drop=True);target.datetime=pd.to_datetime(target.datetime)
    require(len(target)==7661 and not target.duplicated(ID).any() and set(target.experiment)==set(policy['particoes']['validation']),'Validacao divergente')
    rawdir=root/'01_pacote_extraido/SKAB_V1_SHARED/01_Data/data'; raw=[]; rawhash={}
    for exp in sorted(policy['particoes']['validation']):
        p=rawdir/exp; df=pd.read_csv(p,sep=None,engine='python');df.columns=df.columns.str.strip();df['experiment']=exp;df['row_id']=np.arange(len(df));df.datetime=pd.to_datetime(df.datetime);rawhash[exp]=digest(p);raw.append(df)
    raw=pd.concat(raw,ignore_index=True).sort_values(ID).reset_index(drop=True);require(len(raw)==len(target) and raw[ID].equals(target[ID]) and raw.datetime.equals(target.datetime) and np.array_equal(raw.anomaly,target.y_true) and np.array_equal(raw.changepoint,target.changepoint),'Dados brutos de validacao divergentes')
    xraw=raw[S].to_numpy(dtype=np.float64);require(np.isfinite(xraw).all(),'Sinais invalidos')
    on=load_npz(frozen('parametros_normalizacao_SKAB_1_5.npz')); nn=load_npz(frozen('dados_pontuais_normal_SKAB_1_20_B.npz'))
    def normpar(z):
        def get(names):
            for n in names:
                if n in z:return np.asarray(z[n],dtype=np.float64)
            raise RuntimeError(f'Chaves de normalizacao nao encontradas: {list(z)}; esperado {names}')
        require(list(z['sensores'])==S,'Ordem dos sensores divergente')
        med=get(['mediana','medianas']);scale=get(['escala','escalas','iqr_ajustado','iqr_safe','iqr']);scale=np.where(scale==0,1,scale);require(med.shape==scale.shape==(8,) and np.isfinite(med).all() and np.isfinite(scale).all() and (scale>0).all(),'Parametros de normalizacao invalidos');return med,scale
    meta=pd.read_csv(frozen('metadados_validacao_integral_SKAB_1_7.csv')).sort_values(ID).reset_index(drop=True);require(meta[ID].equals(target[ID]),'Metadados divergentes')
    data={}; prep=[]
    for reg,z,n in [('Original',on,'janelas_validacao_integral_SKAB_1_7.npz'),('Normal',nn,'janelas_validacao_normal_SKAB_1_20_B.npz')]:
        med,scale=normpar(z);x=(xraw-med)/scale;w=[];pads=[]
        for exp,g in raw.groupby('experiment',sort=False):
            ww,pp=make_windows(x[g.index],g.datetime.to_numpy());w.append(ww);pads.append(pp)
        w=np.concatenate(w);pads=np.concatenate(pads);require(np.array_equal(pads,meta.linhas_preenchidas),'Preenchimento divergente')
        saved=load_npz(frozen(n));require(list(saved['sensores'])==S,'Sensores divergentes');old=aligned(saved['X'],saved['experimentos'],saved['row_id'],target)
        e=float(np.max(np.abs(w.astype(float)-old.astype(float))));require(np.allclose(w,old,rtol=1e-6,atol=3e-7),f'Janelas reconstruidas divergentes {reg}: {e}')
        if reg=='Normal':
            xold=aligned(nn['X_validacao'],nn['experimentos_validacao'],nn['row_id_validacao'],target);require(np.allclose(x,xold,rtol=1e-8,atol=1e-8),'Pontos normais divergentes')
        data[reg]=(x,w);prep.append(dict(Regime=reg,Observacoes=len(x),Janelas_preenchidas=int((pads>0).sum()),Erro_maximo_janelas=e));print(reg,'preparacao reproduzida; erro maximo',e,flush=True)
    import tensorflow as tf
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    cache={}; audit=[]
    for r in cfg.itertuples():
        reg=r.Regime; m=r.Modelo;x,w=data[reg];p=root/r.Arquivo_modelo
        if p not in cache:cache[p]=tf.keras.models.load_model(p,compile=False) if p.suffix=='.keras' else joblib.load(p)
        obj=cache[p]
        if m=='Isolation_Forest':
            est,sc=(obj['isolation_forest'],obj['scaler_if']) if reg=='Normal' else (find_obj(obj,IsolationForest),find_obj(obj,StandardScaler));s=-est.score_samples(sc.transform(attrs(w,'estatistica')))
        elif m=='One_Class_SVM':
            est,sc=(obj['one_class_svm'],obj['scaler_svm']) if reg=='Normal' else (find_obj(obj,OneClassSVM),find_obj(obj,StandardScaler));s=-est.score_samples(sc.transform(attrs(w,'sensor')))
        elif m.startswith('PCA_'):
            pca=obj['pca'];sc=obj['scaler_pca'] if reg=='Normal' else obj['padronizador'];v=sc.transform(x);pc=pca.transform(v);s=np.sum(pc**2/pca.explained_variance_,axis=1) if m=='PCA_T2' else np.sum((v-pca.inverse_transform(pc))**2,axis=1)
        else:
            rec=obj.predict(w,batch_size=32,verbose=0);require(rec.shape==w.shape,'Reconstrucao invalida');s=np.mean((w.astype(np.float64)-rec.astype(np.float64))**2,axis=(1,2))
        g=ref[(ref.Modelo==m)&(ref.Regime==reg)].sort_values(ID).reset_index(drop=True);require(g[ID].equals(target[ID]),'IDs de referencia divergentes')
        err=float(np.max(np.abs(s-g.y_score.to_numpy())));lim=float(r.Limiar);y=(s>lim).astype(int);nd=int(np.sum(y!=g.y_pred.to_numpy()));tol=1e-5 if m=='LSTM_Autoencoder' else 1e-7
        audit.append(dict(Modelo=m,Regime=reg,N=len(s),Limiar=lim,Erro_maximo_score=err,Divergencias_predicao=nd,Tolerancia_absoluta=tol,Aprovado=bool(np.isfinite(s).all() and err<=tol and nd==0)))
        print(m,reg,'erro maximo:',err,'divergencias:',nd,flush=True)
    a=pd.DataFrame(audit);ok=bool(a.Aprovado.all());out=V/'reproducao_validacao_1_29_A';out.mkdir(exist_ok=True)
    a.to_csv(out/'auditoria_inferencia_SKAB_1_29_A.csv',index=False);pd.DataFrame(prep).to_csv(out/'auditoria_preparacao_SKAB_1_29_A.csv',index=False)
    pol=dict(etapa='1.29.A',cenario='B',particao='validation',teste_utilizado=False,novos_treinamentos=False,recalibracao=False,aprovado=ok,hashes_congelados_verificados=47,sha256_politica_congelamento=digest(freeze/'politica_congelamento_SKAB_1_28.json'),sha256_script=digest(Path(__file__)),hashes_raw_validacao=rawhash,versoes=dict(sklearn=sklearn.__version__,tensorflow=tf.__version__,numpy=np.__version__,pandas=pd.__version__))
    (out/'politica_reproducao_SKAB_1_29_A.json').write_text(json.dumps(pol,indent=2),encoding='utf-8')
    zp=out/'Resultados_SKAB_1_29_A_Reproducao_Validacao.zip'
    with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED) as z:
        for n in ['auditoria_inferencia_SKAB_1_29_A.csv','auditoria_preparacao_SKAB_1_29_A.csv','politica_reproducao_SKAB_1_29_A.json']:z.write(out/n,n)
    print('ETAPA 1.29.A |', 'APROVADA' if ok else 'DIVERGENCIA - NAO ABRIR TESTE', '|',len(a),'configuracoes |',a.N.sum(),'scores');print('ZIP:',zp)
    from google.colab import files
    files.download(str(zp))
if __name__=='__main__':main()

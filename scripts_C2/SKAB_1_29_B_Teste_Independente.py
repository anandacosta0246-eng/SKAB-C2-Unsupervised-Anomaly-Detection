"""Teste B: modelos congelados, sem fit ou ajuste de limiar.
Funcoes de inferencia da auditoria 1.29.A preservadas.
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
def normpar(z,S):
    def get(names):
        for n in names:
            if n in z:return np.asarray(z[n],dtype=np.float64)
        raise RuntimeError(f'Chaves de normalizacao nao encontradas: {list(z)}; esperado {names}')
    require(list(z['sensores'])==S,'Ordem dos sensores divergente')
    med=get(['mediana','medianas']);scale=get(['escala','escalas','iqr_ajustado','iqr_safe','iqr']);scale=np.where(scale==0,1,scale);require(med.shape==scale.shape==(8,) and np.isfinite(med).all() and np.isfinite(scale).all() and (scale>0).all(),'Parametros de normalizacao invalidos');return med,scale
import importlib.util
from sklearn.metrics import precision_recall_curve, auc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def event(g):
    g=g.sort_values('row_id'); y=g.y_true.to_numpy(int); pr=g.y_pred.to_numpy(int); cp=g.changepoint.to_numpy(int); t=pd.DatetimeIndex(g.datetime)
    ix=np.flatnonzero(cp==1); require(len(ix)>0,'CP1 ausente'); i=int(ix[0]); hit=np.flatnonzero((y==1)&(pr==1)); dt=np.r_[np.inf,np.diff(t)/np.timedelta64(1,'s')]; false=(y==0)&(pr==1); prev=np.r_[False,false[:-1]]; starts=(pr==1)&~np.r_[False,pr[:-1].astype(bool)]
    active=bool(i>0 and pr[i-1] and pr[i] and dt[i]<=2)
    lead=np.nan
    if active:
        j=i
        while j>0 and pr[j-1] and dt[j]<=2: j-=1
        sec=(t[i]-t[j]).total_seconds()
        if 0<sec<=60 and y[j]==0: lead=sec
    new=np.flatnonzero(starts & (y==1) & (np.arange(len(g))>=i))
    return dict(CP1=t[i],Evento_detectado=bool(len(hit)),TP_evento=len(hit),Atraso_s=(t[hit[0]]-t[i]).total_seconds() if len(hit) else np.nan,Atraso_nova_ativacao_s=(t[new[0]]-t[i]).total_seconds() if len(new) else np.nan,Alarme_ja_ativo_CP1=active,Antecedencia_candidata_s=lead,Episodios_falsos=int((false&~prev).sum()),Episodios_falsos_estritos=int((false&(~prev|(dt!=1))).sum()),Exposicao_normal_s=int((y==0).sum()),CP_reais=len(ix))

def main(root=ROOT,download=True):
    root=Path(root); R=root/'02_resultados_C2'; V=R/'07_avaliacao_validacao'; F=V/'congelamento_cenario_B_1_28'; A=V/'reproducao_validacao_1_29_A'; P=root/'01_pacote_extraido/SKAB_V1_SHARED'; rawdir=P/'01_Data/data'
    out=R/'09_teste_independente_B_1_29_B'; require(not out.exists(),f'Saida ja existe: {out}. Nao sobrescrever; confira os arquivos existentes.')
    pol=json.loads((F/'politica_congelamento_SKAB_1_28.json').read_text()); ap=json.loads((A/'politica_reproducao_SKAB_1_29_A.json').read_text()); cfg=pd.read_csv(F/'configuracoes_SKAB_1_28.csv'); inv=pd.read_csv(F/'inventario_hashes_SKAB_1_28.csv'); aud=pd.read_csv(A/'auditoria_inferencia_SKAB_1_29_A.csv')
    require(pol['cenario']=='B' and not pol['teste_utilizado'] and ap['aprovado'] and not ap['teste_utilizado'] and ap['sha256_politica_congelamento']==digest(F/'politica_congelamento_SKAB_1_28.json'),'Reproducao ou congelamento invalido')
    require(len(cfg)==len(aud)==10 and not cfg.duplicated(K).any() and not aud.duplicated(K).any() and aud.Aprovado.eq(True).all() and aud.Divergencias_predicao.eq(0).all() and aud.N.eq(7661).all() and (aud.Erro_maximo_score<=aud.Tolerancia_absoluta).all(),'Auditoria A invalida')
    j=cfg.merge(aud,on=K,validate='one_to_one');require(len(j)==10 and np.allclose(j.Limiar_x,j.Limiar_y,rtol=0,atol=1e-14),'Limiares divergentes')
    require(len(inv)==47 and dict(zip(inv.arquivo,inv.sha256))==pol['hashes'],'Inventario divergente')
    for r in inv.itertuples():
        f=root/r.arquivo;require(f.is_file() and f.stat().st_size==r.bytes and digest(f)==r.sha256,f'Hash divergente: {f}')
    def frozen(name):
        ps=[root/a for a in inv.arquivo if Path(a).name==name];require(len(ps)==1,f'Arquivo congelado ausente/ambiguo: {name}');return ps[0]
    import tensorflow as tf
    tf.keras.utils.set_random_seed(42);tf.config.experimental.enable_op_determinism()
    versions=dict(sklearn=sklearn.__version__,tensorflow=tf.__version__,numpy=np.__version__,pandas=pd.__version__)
    require(versions==ap['versoes'],f'Ambiente diferente da reproducao A: {versions} vs {ap["versoes"]}')
    man=pd.read_csv(frozen('SKAB_V1_split_manifest.csv'));sel=man[(man.scenario=='B')&(man.split=='test')].copy();require(len(sel)==7 and set(sel.experiment)==set(pol['particoes']['test']) and (sel.end_row_exclusive-sel.start_row).sum()==7935,'Manifesto B divergente')
    S=pol['sensores']; on=load_npz(frozen('parametros_normalizacao_SKAB_1_5.npz')); nn=load_npz(frozen('dados_pontuais_normal_SKAB_1_20_B.npz')); pars={r:normpar(z,S) for r,z in [('Original',on),('Normal',nn)]}
    spec=importlib.util.spec_from_file_location('skab_eval',frozen('SKAB_V1_evaluation.py'));av=importlib.util.module_from_spec(spec);spec.loader.exec_module(av)
    print('47 hashes e reproducao A conferidos. Iniciando teste B sem ajuste.',flush=True)
    # Leitura somente dos sete experimentos reservados. Rotulos nao entram nas entradas.
    # Hashes originais registrados no pacote compartilhado (auditoria anterior).
    expected_raw={'other/10.csv': '72683644f6f17689f619076a66a9ec02cbc0502bd669924c4c33951d1bdad9b0', 'other/12.csv': 'b0882efbcf2669223ae78bee61c9f10074a9b2375f0e86b8957ae5ce4aad1e72', 'other/3.csv': 'f3c19a89f74f62a475c246b9263f161f7a734dd88304de803939cebaa55c7ebd', 'valve1/1.csv': 'fe4493bf805baef4e6dfb864094275d8cc2ea80a16b3735e2752b18b6aefd812', 'valve1/13.csv': 'd6cb6a97437215d3066a87e1fcc5fa4e68017629c043c5315920e3cf1060841c', 'valve1/2.csv': '90492413469261886c8896c327241448df5da73fd7739cabfec8dd82de3c0ce4', 'valve2/1.csv': 'b35d27f664eb0851ab73e5eb06633404c7eeaf532edff7e40c68eb9379f2012b'}
    require(set(sel.experiment)==set(expected_raw),'Experimentos de teste divergentes')
    raw=[];rawhash={}
    for r in sel.itertuples():
        f=rawdir/r.experiment;rawhash[r.experiment]=digest(f);require(rawhash[r.experiment]==expected_raw[r.experiment],f'Hash bruto divergente: {f}');d=pd.read_csv(f,sep=';');d.columns=d.columns.str.strip();require(r.start_row==0 and r.end_row_exclusive==len(d),'Particao deve conter experimento completo');d=d[S+['datetime']].copy();d['datetime']=pd.to_datetime(d.datetime);d['experiment']=r.experiment;d['row_id']=np.arange(len(d));raw.append(d)
    raw=pd.concat(raw,ignore_index=True).sort_values(ID).reset_index(drop=True);require(len(raw)==7935 and not raw.duplicated(ID).any(),'Cobertura bruta divergente');xraw=raw[S].to_numpy(float);require(np.isfinite(xraw).all(),'Sinais invalidos')
    data={};prep=[]
    for reg,(med,scale) in pars.items():
        x=(xraw-med)/scale;w=[];pads=[]
        for exp,g in raw.groupby('experiment',sort=False):
            ww,pp=make_windows(x[g.index],g.datetime.to_numpy());w.append(ww);pads.append(pp);prep.append(dict(Regime=reg,experiment=exp,Observacoes=len(g),Janelas_preenchidas=int((pp>0).sum())))
        data[reg]=(x,np.concatenate(w),np.concatenate(pads))
    cache={}; predictions=[]; contributions=[]
    # Todas as inferencias antes da avaliacao com rotulos.
    for r in cfg.itertuples():
        reg=r.Regime;m=r.Modelo;x,w,pads=data[reg];p=root/r.Arquivo_modelo
        require(r.Arquivo_modelo in pol['hashes'],'Modelo fora do inventario')
        if p not in cache:cache[p]=tf.keras.models.load_model(p,compile=False) if p.suffix=='.keras' else joblib.load(p)
        obj=cache[p]
        if m=='Isolation_Forest':
            est,sc=(obj['isolation_forest'],obj['scaler_if']) if reg=='Normal' else (find_obj(obj,IsolationForest),find_obj(obj,StandardScaler));s=-est.score_samples(sc.transform(attrs(w,'estatistica')))
        elif m=='One_Class_SVM':
            est,sc=(obj['one_class_svm'],obj['scaler_svm']) if reg=='Normal' else (find_obj(obj,OneClassSVM),find_obj(obj,StandardScaler));s=-est.score_samples(sc.transform(attrs(w,'sensor')))
        elif m.startswith('PCA_'):
            pca=obj['pca'];sc=obj['scaler_pca'] if reg=='Normal' else obj['padronizador'];v=sc.transform(x);pc=pca.transform(v);s=np.sum(pc**2/pca.explained_variance_,axis=1) if m=='PCA_T2' else np.sum((v-pca.inverse_transform(pc))**2,axis=1)
        elif m=='LSTM_Autoencoder':
            rec=obj.predict(w,batch_size=32,verbose=0);require(rec.shape==w.shape,'Reconstrucao invalida');err=(w.astype(np.float64)-rec.astype(np.float64))**2;s=err.mean(axis=(1,2));c=raw[ID].copy();c['Regime']=reg
            for k,sensor in enumerate(S):c['MSE__'+sensor]=err.mean(axis=1)[:,k]
            contributions.append(c)
        else:raise RuntimeError(m)
        require(s.shape==(7935,) and np.isfinite(s).all(),'Scores invalidos');g=raw[ID].copy();g['Modelo']=m;g['Regime']=reg;g['Limiar']=r.Limiar;g['y_score']=s;g['y_pred']=(s>r.Limiar).astype(int);g['linhas_preenchidas']=0 if m.startswith('PCA_') else pads;predictions.append(g);print('Inferencia:',m,reg,len(g),flush=True)
    pred=pd.concat(predictions,ignore_index=True);require(len(pred)==79350 and not pred.duplicated(K+ID).any(),'Previsoes incompletas')
    rows=[];per=[];ev=[];families=[];temporal=[];evaluated=[];truth=None
    for key,g in pred.groupby(K):
        ident=dict(zip(K,key));met,pe,h=av.evaluate_predictions(g,rawdir,man,'B','test',require_full_coverage=True);h=h.merge(g[ID+['Limiar','linhas_preenchidas']],on=ID,validate='one_to_one');h=h.sort_values(ID);require(len(h)==7935 and h._merge.eq('both').all(),'Avaliacao incompleta')
        md=h[ID+['datetime','y_true','changepoint']].reset_index(drop=True)
        if truth is None:truth=md
        else:pd.testing.assert_frame_equal(truth,md)
        h['Familia']=h.experiment.str.split('/').str[0];h['Tipo_janela']=np.where(h.linhas_preenchidas.gt(0),'Preenchida','Completa');h['Modelo'],h['Regime']=key;evaluated.append(h)
        pr,rc,_=precision_recall_curve(h.y_true,h.y_score);met['AUC_PR_trapezoidal']=auc(rc,pr);met['Limiar']=float(g.Limiar.iloc[0]);local=[];cps=[];pcs=[]
        for exp,k in h.groupby('experiment'):
            d=event(k);d['FA_dia']=86400*d['Episodios_falsos']/d['Exposicao_normal_s'] if d['Exposicao_normal_s'] else np.nan;d['FA_dia_estrito']=86400*d['Episodios_falsos_estritos']/d['Exposicao_normal_s'] if d['Exposicao_normal_s'] else np.nan;local.append(dict(ident,experiment=exp,**d));t=pd.DatetimeIndex(k.datetime);cps.append(pd.Series(k.changepoint.to_numpy(int),index=t));pcs.append(pd.Series(np.abs(np.diff(k.y_pred.to_numpy(int),prepend=0)),index=t))
        ev.extend(local);l=pd.DataFrame(local);met.update(Eventos_detectados=int(l.Evento_detectado.sum()),Eventos_perdidos=7-int(l.Evento_detectado.sum()),Atraso_medio_s=l.Atraso_s.mean(),Antecedencias_candidatas=int(l.Antecedencia_candidata_s.notna().sum()),Episodios_falsos=int(l.Episodios_falsos.sum()),Episodios_falsos_estritos=int(l.Episodios_falsos_estritos.sum()),Exposicao_normal_s=int(l.Exposicao_normal_s.sum()))
        met.update(Atraso_mediano_s=l.Atraso_s.median(),Atraso_nova_ativacao_medio_s=l.Atraso_nova_ativacao_s.mean(),Alarmes_ja_ativos_CP1=int(l.Alarme_ja_ativo_CP1.sum()),Candidatos_antecedencia=int(l.Antecedencia_candidata_s.notna().sum()),Antecedencia_media_candidata_s=l.Antecedencia_candidata_s.mean())
        for v in ['','_estrito']:met['FA_dia'+v]=86400*met['Episodios_falsos'+('' if not v else '_estritos')]/met['Exposicao_normal_s']
        tm=dict(ident,CP_reais=int(l.CP_reais.sum()),CP_previstos=int(sum(x.sum() for x in pcs)),Metodo_CP='Transicoes_observadas')
        try:
            a=av.temporal_metrics(cps,pcs);ad=a['ADD_official'];nb=a['NAB_official'];require(int(ad[3])==tm['CP_reais'],'CP oficial divergente');n=tm['CP_reais']-int(ad[1]);tm.update(Status='OK',ADD_s=pd.Timedelta(ad[0]).total_seconds() if n>0 and not pd.isna(ad[0]) else np.nan,CP_detectados=n,CP_perdidos=int(ad[1]),FP_temporais=int(ad[2]),NAB_Standard=float(nb['Standard']),NAB_LowFP=float(nb['LowFP']),NAB_LowFN=float(nb['LowFN']))
        except Exception as e:tm.update(Status='ERRO',Erro=repr(e))
        temporal.append(tm);rows.append(dict(ident,**met));per.append(pe.assign(**ident))
        for fam,k in h.groupby('Familia'):families.append(dict(ident,Familia=fam,**av.binary_metrics(k.y_true,k.y_pred,k.y_score)))
    metrics=pd.DataFrame(rows).merge(pd.DataFrame(temporal),on=K,validate='one_to_one');events=pd.DataFrame(ev);evals=pd.concat(evaluated,ignore_index=True)
    val=pd.read_csv(frozen('metricas_gerais_SKAB_1_20_E.csv'));cols=['F1','average_precision','MCC','FAR_pct','MAR_pct','Eventos_detectados','Atraso_medio_s','FA_dia'];comp=metrics[K+cols].merge(val[K+cols],on=K,suffixes=('_teste','_validacao'),validate='one_to_one')
    for c in cols:comp['Delta_'+c]=comp[c+'_teste']-comp[c+'_validacao']
    regime=metrics[metrics.Regime=='Normal'][['Modelo']+cols].merge(metrics[metrics.Regime=='Original'][['Modelo']+cols],on='Modelo',suffixes=('_normal','_original'),validate='one_to_one')
    for c in cols:regime['Delta_'+c]=regime[c+'_normal']-regime[c+'_original']
    require(len(metrics)==10 and len(events)==70 and len(evals)==79350 and not evals.duplicated(K+ID).any(),'Contagens finais invalidas')
    out.mkdir(parents=True);tables={'previsoes_avaliadas':evals,'metricas_gerais':metrics,'metricas_experimentos':pd.concat(per,ignore_index=True),'metricas_familias':pd.DataFrame(families),'eventos_temporais':events,'metricas_ADD_NAB':pd.DataFrame(temporal),'comparacao_validacao_teste':comp,'comparacao_regimes':regime,'auditoria_preparacao':pd.DataFrame(prep),'erros_sensores_LSTM':pd.concat(contributions,ignore_index=True)}
    for name,d in tables.items():d.to_csv(out/f'{name}_SKAB_1_29_B.csv',index=False)
    for col,label in [('F1','F1'),('FAR_pct','FAR (%)'),('average_precision','AP'),('Eventos_detectados','Eventos detectados')]:
        ax=metrics.pivot(index='Modelo',columns='Regime',values=col).plot.bar(figsize=(9,5),rot=25);ax.set_ylabel(label);ax.set_title('Cenario B — teste independente');ax.figure.tight_layout();ax.figure.savefig(out/f'{col}_SKAB_1_29_B.png',dpi=300);plt.close(ax.figure)
    for reg in ['Original','Normal']:
        g=events[events.Regime==reg].pivot(index='Modelo',columns='experiment',values='Atraso_s');fig,ax=plt.subplots(figsize=(11,4));im=ax.imshow(np.ma.masked_invalid(g.values),aspect='auto');ax.set_xticks(range(len(g.columns)),g.columns,rotation=30,ha='right');ax.set_yticks(range(len(g)),g.index)
        for i in range(len(g)):
            for k in range(len(g.columns)):ax.text(k,i,'ND' if pd.isna(g.iloc[i,k]) else f'{g.iloc[i,k]:g}',ha='center',va='center',color='black' if pd.isna(g.iloc[i,k]) else 'white')
        fig.colorbar(im,ax=ax,label='s');ax.set_title(reg+' — atraso CP1 (ND: nao detectado)');fig.tight_layout();fig.savefig(out/f'atrasos_{reg}_SKAB_1_29_B.png',dpi=300);plt.close(fig)
    policy=dict(etapa='1.29.B',cenario='B',particao='test',teste_utilizado=True,novos_treinamentos=False,recalibracao=False,teste_pristine_blind=False,sha256_congelamento=digest(F/'politica_congelamento_SKAB_1_28.json'),sha256_reproducao=digest(A/'politica_reproducao_SKAB_1_29_A.json'),sha256_script=digest(Path(__file__)),hashes_raw_teste=rawhash,hashes_congelados_verificados=47,versoes=versions,FA_dia='episodios por dia equivalente: 1s nominal por observacao normal; nao dias reais',antecedencia='alarme iniciado ate 60s antes e continuo ate CP1, lacunas <=2s; candidato, nao prova fisica',ADD_NAB_status=[{k:v for k,v in t.items() if k in K+['Status','Erro']} for t in temporal])
    (out/'politica_teste_SKAB_1_29_B.json').write_text(json.dumps(policy,indent=2,ensure_ascii=False))
    zp=out/'Resultados_SKAB_1_29_B_Teste_Independente.zip'
    with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f!=zp:z.write(f,f.name)
    print('ETAPA 1.29.B CONCLUIDA | 10 configuracoes | 79350 previsoes | 70 avaliacoes por evento | 17 arquivos');print(metrics[K+['F1','average_precision','FAR_pct','MAR_pct','Eventos_detectados','Atraso_medio_s','Antecedencias_candidatas','Status']].to_string(index=False));print('ZIP:',zp)
    if download:
        from google.colab import files
        files.download(str(zp))
    return zp
if __name__=='__main__':main()

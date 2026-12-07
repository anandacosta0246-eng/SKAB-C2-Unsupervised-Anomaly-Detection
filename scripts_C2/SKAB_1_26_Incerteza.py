# SKAB 1.26 — bootstrap pareado por experimento (validacao B)
import os, hashlib, json, zipfile
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, matthews_corrcoef
import matplotlib.pyplot as plt

RAIZ=Path("/content/drive/MyDrive/Processamento_IA_Trabalho_C2/SKAB_V1_C2")
BASE=RAIZ/"02_resultados_C2"
ENTRADA=Path(os.environ.get("SKAB_126_INPUT",str(BASE/"08_experimento_normal/04_avaliacao_comparativa_1_20_E")))
SAIDA=Path(os.environ.get("SKAB_126_OUTPUT",str(BASE/"07_avaliacao_validacao/uncertainty_1_26")))
B=2000
SEED=42
nomes=["previsoes_avaliadas_SKAB_1_20_E.csv","eventos_temporais_SKAB_1_20_E.csv"]
hashes=["ab2a2a4901085e1d67b047e1326e211d6052dbf0ad58b71127b7f387fe891f68","2e4582cfdf34d13bb5499666d9006f822aecce9cb8fe7cd21ebbc93264c5ee30"]
for n,h in zip(nomes,hashes):
    assert (ENTRADA/n).is_file(), f"Arquivo ausente: {ENTRADA/n}"
    assert hashlib.sha256((ENTRADA/n).read_bytes()).hexdigest()==h, f"Hash divergente: {n}"
p,t=[pd.read_csv(ENTRADA/n) for n in nomes]
K=["experiment","row_id"]
G=["Modelo","Regime"]
exps=sorted(p.experiment.unique())
assert len(exps)==7 and len(p)==76610 and len(t)==70
assert not p.duplicated(G+K).any() and not t.duplicated(G+["experiment"]).any()
assert set(p.Regime)=={"Original","Normal"}
assert p.groupby(G).ngroups==10
assert np.isfinite(p.y_score).all() and p.y_true.isin([0,1]).all() and p.y_pred.isin([0,1]).all()
assert (t.Percentil==95).all()
rng=np.random.default_rng(SEED)
W=rng.multinomial(len(exps),np.ones(len(exps))/len(exps),size=B)
# Primeira linha: conjunto completo; seguintes: bootstrap e leave-one-experiment-out
L=np.ones((7,7),dtype=int)-np.eye(7,dtype=int)
A=np.vstack([np.ones((1,7),dtype=int),W,L])
ids=np.arange(len(A))
tipos=np.array(["Completo"]+["Bootstrap"]*B+["LOEO"]*7)
metricas=["F1","AP","MCC","FAR_pct","MAR_pct","Cobertura_eventos_pct","Atraso_medio_s","FA_dia"]
def div(a,b,zero=np.nan):
    return np.divide(a,b,out=np.full(np.broadcast_shapes(np.shape(a),np.shape(b)),zero,dtype=float),where=b!=0)
def calcular(g,ev):
    g=g.sort_values(K).reset_index(drop=True)
    ev=ev.set_index("experiment").loc[exps]
    ci=pd.Categorical(g.experiment,categories=exps).codes
    y=g.y_true.to_numpy(dtype=int); pred=g.y_pred.to_numpy(dtype=int)
    s=g.y_score.to_numpy()
    counts=np.stack([np.bincount(ci,weights=v,minlength=7) for v in (y*pred,(1-y)*(1-pred),(1-y)*pred,y*(1-pred))],axis=1)
    tp,tn,fp,fn=(A@counts).T
    f1=div(2*tp,2*tp+fp+fn,0)
    mcc=div(tp*tn-fp*fn,np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)),0)
    # AP ponderada: agrupar empates de score antes de calcular precision e recall
    order=np.argsort(-s,kind="stable"); ss=s[order]; ys=y[order]; cc=ci[order]
    ends=np.r_[np.flatnonzero(ss[:-1]!=ss[1:]),len(ss)-1]
    ap=[]
    for i in range(0,len(A),32):
        w=A[i:i+32,cc]
        pos=np.cumsum(w*ys,axis=1)[:,ends]
        total=np.cumsum(w,axis=1)[:,ends]
        dp=np.diff(pos,axis=1,prepend=0)
        ap.extend(div(np.sum(dp*div(pos,total,0),axis=1),pos[:,-1]))
    det=ev.Evento_detectado.to_numpy(dtype=int)
    delay=ev.Atraso_s.to_numpy(dtype=float)
    assert np.isfinite(delay[det==1]).all()
    assert np.isnan(delay[det==0]).all()
    ed=A@det
    out=pd.DataFrame(dict(F1=f1,AP=ap,MCC=mcc,FAR_pct=100*div(fp,fp+tn),MAR_pct=100*div(fn,fn+tp),
        Cobertura_eventos_pct=100*div(ed,A.sum(axis=1)),
        Atraso_medio_s=div(A@np.nan_to_num(delay,nan=0),ed),
        FA_dia=86400*div(A@ev.Episodios_falsos.to_numpy(),A@ev.Exposicao_normal_s.to_numpy())))
    assert abs(out.AP.iloc[0]-average_precision_score(y,s))<1e-12
    assert abs(out.MCC.iloc[0]-matthews_corrcoef(y,pred))<1e-12
    return out
res=[]; ref=None
for (m,r),g in p.groupby(G,sort=True):
    keys=g.sort_values(K)[K+["y_true","datetime","changepoint"]].reset_index(drop=True)
    if ref is None: ref=keys
    else: pd.testing.assert_frame_equal(keys,ref)
    ev=t[(t.Modelo==m)&(t.Regime==r)]
    assert len(ev)==7
    out=calcular(g,ev)
    out.insert(0,"Modelo",m); out.insert(1,"Regime",r)
    out.insert(2,"Replica",ids); out.insert(3,"Tipo",tipos)
    res.append(out)
    print("Auditado:",m,r,flush=True)
res=pd.concat(res,ignore_index=True)
boot=res[res.Tipo=="Bootstrap"]
point=res[res.Tipo=="Completo"]
loeo=res[res.Tipo=="LOEO"].copy()
loeo["Experimento_excluido"]=loeo.Replica.map(dict(zip(range(B+1,B+8),exps)))
def resumo(vals,ponto):
    a=np.asarray(vals,dtype=float); a=a[np.isfinite(a)]
    return dict(Estimativa=ponto,N_validas=len(a),N_indefinidas=B-len(a),
                P2_5=np.quantile(a,.025) if len(a) else np.nan,
                P97_5=np.quantile(a,.975) if len(a) else np.nan)
ci=[]; dif=[]
for (m,r),g in boot.groupby(G):
    pt=point[(point.Modelo==m)&(point.Regime==r)].iloc[0]
    for met in metricas: ci.append(dict(Modelo=m,Regime=r,Metrica=met,**resumo(g[met],pt[met])))
for m,g in res.groupby("Modelo"):
    o=g[g.Regime=="Original"].set_index("Replica")
    n=g[g.Regime=="Normal"].set_index("Replica")
    delta=n[metricas]-o[metricas]
    for met in metricas: dif.append(dict(Modelo=m,Metrica=met,**resumo(delta.loc[1:B,met],delta.loc[0,met])))
ci=pd.DataFrame(ci); dif=pd.DataFrame(dif)
# Nao sobrescrever resultados anteriores
if SAIDA.exists(): SAIDA=SAIDA.with_name(SAIDA.name+"_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
SAIDA.mkdir(parents=True)
tables={"metricas_referencia":point,"intervalos_bootstrap":ci,"diferencas_pareadas":dif,"replicas_bootstrap":boot,"leave_one_out":loeo,"pesos_bootstrap":pd.DataFrame(W,columns=exps).assign(Replica=np.arange(1,B+1))}
for n,df in tables.items(): df.to_csv(SAIDA/f"{n}_SKAB_1_26.csv",index=False)
for met in ["F1","AP","MCC","FAR_pct"]:
    a=dif[dif.Metrica==met].reset_index(drop=True)
    fig,ax=plt.subplots(figsize=(9,4))
    for j,row in a.iterrows():
        ax.plot([row.P2_5,row.P97_5],[j,j],lw=2)
        ax.scatter(row.Estimativa,j,color="black",zorder=3)
    ax.axvline(0,color="gray",linestyle="--")
    ax.set_yticks(range(len(a)),a.Modelo)
    ax.set_xlabel(f"Normal - Original | {met}")
    ax.set_title("Bootstrap por experimento: intervalo percentil 95%")
    fig.tight_layout(); fig.savefig(SAIDA/f"delta_{met}_SKAB_1_26.png",dpi=300); plt.close(fig)
policy=dict(etapa="1.26",cenario="B",particao="validation",teste_utilizado=False,novo_treinamento=False,
    seed=SEED,replicas=B,experimentos=exps,reamostragem="experimentos inteiros, pareada, nao estratificada",
    intervalo="percentil 2.5 e 97.5; descritivo, somente 7 experimentos",
    delta="Normal - Original",AP="average precision ponderada por multiplicidade, empates agrupados",
    atraso="media condicional aos eventos detectados; indefinido se nenhum",
    FA_dia="86400 * episodios falsos / exposicao normal em segundos (convencao anterior)",
    hashes=dict(zip(nomes,hashes)),limitacoes=["N=7 grupos; intervalos instaveis e nao garantem cobertura nominal","Composicao de familias varia nas replicas; uma familia tem um unico experimento","Incerteza condicional aos modelos e limiares fixos, nao inclui variabilidade do treinamento","Sem ajuste de limiar ou selecao de modelo; sem teste","ADD/NAB nao reamostrados"])
(SAIDA/"politica_SKAB_1_26.json").write_text(json.dumps(policy,indent=2,ensure_ascii=False),encoding="utf-8")
ZIP=SAIDA/"Resultados_SKAB_1_26_Incerteza.zip"
with zipfile.ZipFile(ZIP,"w",compression=zipfile.ZIP_DEFLATED) as f:
    for ar in sorted(SAIDA.iterdir()):
        if ar!=ZIP: f.write(ar,ar.name)
print("ETAPA 1.26 CONCLUIDA",len(boot),"registros bootstrap",len(ci),"intervalos",len(dif),"deltas",len(loeo),"LOEO")
print(dif[dif.Metrica.isin(["F1","AP","MCC","FAR_pct"])].round(4).to_string(index=False))
print("ZIP:",ZIP)
if "SKAB_126_INPUT" not in os.environ:
    from google.colab import files
    files.download(str(ZIP))

# SKAB V1 - C2 | 1.24: explicabilidade da LSTM por decomposicao do MSE
from pathlib import Path
import hashlib, json, zipfile, datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score

SENSORES = ["Accelerometer1RMS","Accelerometer2RMS","Current","Pressure",
            "Temperature","Thermocouple","Voltage","Volume Flow RateRMS"]
CURTOS = ["Acc1","Acc2","Corrente","Pressao","Temperatura","Termopar","Tensao","Vazao"]
CHAVES = ["experiment","row_id"]
SUF = "SKAB_1_24"
REGIMES = ["Original","Normal"]

def localizar(pasta, nome):
    if (pasta/nome).is_file():
        return pasta/nome
    candidatos = sorted(p for q in pasta.parent.glob(pasta.name+"_*")
                         for p in [q/nome] if p.is_file())
    if len(candidatos)!=1:
        raise FileNotFoundError(f"{nome}: {candidatos}; pasta esperada {pasta}")
    return candidatos[0]

def run(raiz):
    R = raiz/"02_resultados_C2"
    orig = R/"06_modelos_nao_supervisionados"/"lstm_autoencoder_1_14"
    norm = R/"08_experimento_normal"/"03_lstm_1_20_D"
    E = R/"08_experimento_normal"/"04_avaliacao_comparativa_1_20_E"
    fontes = {
        "Original": (orig,"LSTM_SKAB_1_14"),
        "Normal": (norm,"LSTM_Normal_SKAB_1_20_D")
    }
    hashes={}
    def registrar(p):
        hashes[str(p.relative_to(raiz))]=hashlib.sha256(p.read_bytes()).hexdigest()
        return p
    ref=pd.read_csv(registrar(localizar(E,"previsoes_avaliadas_SKAB_1_20_E.csv")))
    ref=ref[ref.Modelo.eq("LSTM_Autoencoder")].copy()
    assert len(ref)==15322 and not ref.duplicated(["Regime"]+CHAVES).any()
    assert set(ref.Regime)==set(REGIMES)
    cols=["MSE__"+s for s in SENSORES]
    auditoria=[]; blocos=[]; pontos=[]
    for regime,(pasta,suf) in fontes.items():
        pol=json.loads(registrar(localizar(pasta,"politica_"+suf+".json")).read_text())
        assert pol["cenario"]=="B" and not pol["teste_utilizado"]
        assert pol["janela_observacoes"]==60 and pol["sensores"]==SENSORES
        assert pol["limiar_percentil"]==95 and pol["regra_score"]=="MSE da janela inteira"
        lim=float(pol["limiar"])
        x=pd.read_csv(registrar(localizar(pasta,"contribuicoes_sensores_"+suf+".csv")))
        diag=pd.read_csv(registrar(localizar(pasta,"diagnostico_sensores_"+suf+".csv"))).set_index("Sensor").loc[SENSORES]
        assert len(x)==7661 and not x.duplicated(CHAVES).any()
        g=ref[ref.Regime.eq(regime)].merge(x,on=CHAVES,how="outer",validate="one_to_one",indicator=True,suffixes=("_ref",""))
        assert g["_merge"].eq("both").all() and len(g)==7661
        assert g.y_true.isin([0,1]).all() and g.y_true.sum()==2674 and g.changepoint.sum()==28
        assert g.experiment.nunique()==7 and g.linhas_preenchidas.gt(0).sum()==720
        assert g.linhas_preenchidas.between(0,59).all()
        assert np.array_equal(pd.to_datetime(g.datetime),pd.to_datetime(g.datetime_ref))
        assert np.array_equal(g.historico_completo.astype(bool),g.linhas_preenchidas.eq(0))
        assert np.array_equal(g.Tipo_janela.eq("Completa"),g.linhas_preenchidas.eq(0))
        M=g[cols].to_numpy(float)
        assert np.isfinite(M).all() and (M>=0).all()
        assert np.allclose(M.mean(axis=1),g.y_score,atol=1e-12,rtol=0)
        assert np.allclose(g.y_score,g.y_score_ref,atol=1e-12,rtol=0)
        assert np.array_equal(g.y_score.gt(lim).astype(int),g.y_pred)
        assert np.allclose(M.mean(axis=0),diag.MSE_medio_validacao,atol=1e-10,rtol=0)
        mt=diag.MSE_medio_treino.to_numpy(float)
        assert np.isfinite(mt).all() and (mt>0).all()
        g["Limiar"]=lim
        g["Classe_resultado"]=np.select(
            [g.y_true.eq(1)&g.y_pred.eq(1),g.y_true.eq(0)&g.y_pred.eq(1),
             g.y_true.eq(1)&g.y_pred.eq(0)],["TP","FP","FN"],default="TN")
        g["datetime"]=pd.to_datetime(g.datetime)
        g["Tempo_CP1_s"]=np.nan
        for exp, part in g.groupby("experiment"):
            cps=part.loc[part.changepoint.eq(1),"datetime"].sort_values()
            assert len(cps)==4
            g.loc[part.index,"Tempo_CP1_s"]=(part.datetime-cps.iloc[0]).dt.total_seconds()
        # A contribuicao aditiva para o score original e MSE_sensor / 8.
        # Razao ao erro medio de treino e apenas diagnostica: nao e novo score.
        meta=["Regime"]+CHAVES+["datetime","Familia","Tipo_janela","linhas_preenchidas",
               "y_true","y_pred","changepoint","Classe_resultado","Tempo_CP1_s","y_score","Limiar"]
        pontos.append(g[meta+cols].copy())
        for j,s in enumerate(SENSORES):
            b=g[meta].copy()
            b["Sensor"]=s
            b["MSE_sensor"]=M[:,j]
            b["Contribuicao_score"]=M[:,j]/8
            b["Participacao_pct"]=np.divide(100*M[:,j],M.sum(axis=1),out=np.zeros(len(g)),where=M.sum(axis=1)>0)
            b["MSE_medio_treino"]=mt[j]
            b["Razao_MSE_treino"]=M[:,j]/mt[j]
            blocos.append(b)
        auditoria.append(dict(Regime=regime,Observacoes=len(g),Limiar=lim,
            Erro_maximo_decomposicao=float(np.max(abs(M.mean(axis=1)-g.y_score))),
            Erro_maximo_referencia=float(np.max(abs(g.y_score-g.y_score_ref))),
            Predicoes_identicas=True,Preenchidas=int(g.linhas_preenchidas.gt(0).sum())))
    P=pd.concat(pontos,ignore_index=True)
    D=pd.concat(blocos,ignore_index=True)
    assert len(D)==122576 and not D.duplicated(["Regime"]+CHAVES+["Sensor"]).any()
    p0=P[P.Regime=="Original"].sort_values(CHAVES)
    p1=P[P.Regime=="Normal"].sort_values(CHAVES)
    for k in CHAVES+["datetime","y_true","changepoint","Familia","linhas_preenchidas","Tempo_CP1_s"]:
        assert np.array_equal(p0[k].to_numpy(),p1[k].to_numpy()), k
    # Dois conceitos diferentes: participacao no erro total (razao de somas)
    # e media das participacoes de cada janela.
    def resumir(df,keys,escopo):
        a=df.groupby(keys,dropna=False).agg(
            N=("MSE_sensor","size"),MSE_medio=("MSE_sensor","mean"),
            MSE_mediano=("MSE_sensor","median"),Contribuicao_media=("Contribuicao_score","mean"),
            Soma_MSE=("MSE_sensor","sum"),Media_participacao_janela_pct=("Participacao_pct","mean"),
            Razao_media_treino=("Razao_MSE_treino","mean")).reset_index()
        a["Participacao_erro_total_pct"]=100*a.Soma_MSE/a.groupby([k for k in keys if k!="Sensor"]).Soma_MSE.transform("sum")
        a["Escopo"]=escopo
        return a
    global_=resumir(D,["Regime","Sensor"],"Global")
    grupos=[]
    for campo in ["Familia","experiment","Classe_resultado","Tipo_janela","y_true"]:
        g=resumir(D,["Regime",campo,"Sensor"],campo).rename(columns={campo:"Grupo"})
        grupos.append(g)
    G=pd.concat(grupos,ignore_index=True)
    # AP de cada MSE e somente diagnostico de discriminacao.
    # Nao ajustar limiar ou usar esses MSEs para mudar predicoes.
    ap=[]
    for (reg,s),g in D.groupby(["Regime","Sensor"]):
        ap.append(dict(Regime=reg,Sensor=s,AP_MSE_sensor=average_precision_score(g.y_true,g.MSE_sensor),
                       AP_score_modelo=average_precision_score(g.y_true,g.y_score)))
    AP=pd.DataFrame(ap)
    # Casos locais deterministas, sem escolher por importancia de sensores.
    casos=[]
    for (reg,exp),g in P.groupby(["Regime","experiment"]):
        g=g.sort_values("row_id")
        for classe in ["TP","FP","FN","TN"]:
            h=g[g.Classe_resultado.eq(classe)]
            if h.empty: continue
            criterios=[("Primeiro_TP",h.iloc[0])] if classe=="TP" else []
            criterios.append(("Maior_score_"+classe,h.sort_values(["y_score","row_id"],ascending=[False,True]).iloc[0]))
            for criterio,rr in criterios:
                a=D[(D.Regime==reg)&(D.experiment==exp)&(D.row_id==rr.row_id)].copy()
                a["Criterio"]=criterio
                casos.append(a)
    C=pd.concat(casos,ignore_index=True)
    # Diagnostico temporal por experimento, em intervalos fixos relativos a CP1.
    # Mantem inclusive observacoes anteriores ao inicio, sem afirmar antecedencia.
    T=D.copy()
    T["Faixa_CP1"]=pd.cut(T.Tempo_CP1_s,[-np.inf,-60,0,60,120,240,np.inf],
                           right=False,labels=["Antes_-60","-60_a_-1","0_a_59","60_a_119","120_a_239","240_ou_mais"])
    T=T.dropna(subset=["Faixa_CP1"])
    T["Faixa_CP1"]=T.Faixa_CP1.astype(str)
    T=resumir(T,["Regime","experiment","Faixa_CP1","Sensor"],"Temporal")
    saida=R/"07_avaliacao_validacao"/"explicabilidade_lstm_1_24"
    if saida.exists():
        saida=saida.with_name(saida.name+"_"+datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    saida.mkdir(parents=True)
    for nome,tab in [("auditoria",pd.DataFrame(auditoria)),("contribuicoes",D),
                     ("importancia_global",global_),("diagnosticos_grupos",G),
                     ("AP_diagnostica",AP),("casos_locais",C),("faixas_temporais",T)]:
        tab.to_csv(saida/f"{nome}_{SUF}.csv",index=False)
    def salvar(fig,nome):
        fig.tight_layout()
        fig.savefig(saida/f"{nome}_{SUF}.png",dpi=300,bbox_inches="tight")
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5))
    for i,reg in enumerate(REGIMES):
        y=global_[global_.Regime.eq(reg)].set_index("Sensor").loc[SENSORES,"Participacao_erro_total_pct"]
        ax.bar(np.arange(8)+(i-.5)*.36,y,.36,label=reg)
    ax.set_xticks(range(8),CURTOS,rotation=25,ha="right")
    ax.set_ylabel("Participacao no erro total (%)"); ax.legend()
    ax.set_title("Decomposicao global do MSE — validacao")
    salvar(fig,"participacao_global")
    fig,ax=plt.subplots(figsize=(11,5))
    for i,reg in enumerate(REGIMES):
        y=AP[AP.Regime.eq(reg)].set_index("Sensor").loc[SENSORES,"AP_MSE_sensor"]
        ax.bar(np.arange(8)+(i-.5)*.36,y,.36,label=reg)
    ax.axhline(2674/7661,ls="--",color="gray",label="Prevalencia")
    ax.set_xticks(range(8),CURTOS,rotation=25,ha="right")
    ax.set_ylabel("AP diagnostica");ax.legend()
    salvar(fig,"AP_por_sensor")
    for exp in sorted(P.experiment.unique()):
        fig,axs=plt.subplots(2,1,figsize=(12,7),sharex=True)
        for ax,reg in zip(axs,REGIMES):
            g=P[(P.experiment==exp)&(P.Regime==reg)].sort_values("row_id")
            t=g.Tempo_CP1_s.to_numpy(float)
            ax.stackplot(t,g[cols].to_numpy(float).T/8,labels=CURTOS,alpha=.8)
            ax.plot(t,g.y_score,color="black",lw=.7,label="Score")
            ax.axhline(g.Limiar.iloc[0],ls="--",color="red",label="P95")
            ax.fill_between(t,0,1,where=g.y_true.to_numpy()==1,transform=ax.get_xaxis_transform(),color="gray",alpha=.12)
            for cp in t[g.changepoint.to_numpy()==1]:
                ax.axvline(cp,ls=":",color="black",lw=.9)
            ax.set_title(reg);ax.set_ylabel("MSE / contribuicoes")
        axs[0].legend(ncol=5,fontsize=8,loc="upper right")
        axs[-1].set_xlabel("Tempo relativo a CP1 (s)")
        fig.suptitle(exp+" — decomposicao do score (cinza: rotulo anomalo)")
        salvar(fig,"temporal_"+exp.replace("/","_").replace(".csv",""))
    politica=dict(dataset="SKAB V1",cenario="B",particao="validation",etapa="1.24",
        regimes=REGIMES,janela=60,sensores=SENSORES,observacoes=15322,contribuicoes=len(D),
        novo_treinamento=False,nova_inferencia=False,recalibracao_limiar=False,teste_utilizado=False,
        modelo_final_selecionado=False,hashes_arquivos_fonte=hashes,
        definicoes={"contribuicao":"MSE_sensor / 8", "participacao_total":"100 * soma MSE_sensor / soma MSE todos sensores",
                    "razao_treino":"MSE_sensor / MSE medio de treino do sensor"},
        limitacoes=["Decomposicao do erro de saida, nao atribuicao causal da entrada",
                    "Normalizacoes e redes diferem entre regimes",
                    "Janelas sobrepostas; nao sao amostras independentes",
                    "AP por sensor apenas diagnostica; nenhuma regra de decisao alterada",
                    "Faixas temporais alinhadas a CP1; nao comprovam antecedencia fisica"])
    (saida/f"politica_{SUF}.json").write_text(json.dumps(politica,ensure_ascii=False,indent=2),encoding="utf-8")
    arquivos=sorted(saida.iterdir())
    assert len(arquivos)==17
    zipout=saida.parent/"Resultados_SKAB_1_24_Explicabilidade_LSTM.zip"
    if zipout.exists():
        zipout=zipout.with_name(zipout.stem+"_"+datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")+".zip")
    with zipfile.ZipFile(zipout,"w",zipfile.ZIP_DEFLATED) as z:
        for f in arquivos: z.write(f,f.name)
    with zipfile.ZipFile(zipout) as z: assert z.testzip() is None
    print(pd.DataFrame(auditoria).to_string(index=False))
    print(global_[["Regime","Sensor","Participacao_erro_total_pct","Razao_media_treino"]].round(6).to_string(index=False))
    print("ETAPA 1.24 CONCLUIDA | 15322 observacoes | 122576 contribuicoes | 17 arquivos")
    print("ZIP:",zipout)
    return zipout

if __name__=="__main__":
    from google.colab import drive,files
    if not Path("/content/drive/MyDrive").is_dir():
        drive.mount("/content/drive",timeout_ms=180000)
    raiz=Path("/content/drive/MyDrive/Processamento_IA_Trabalho_C2/SKAB_V1_C2")
    files.download(str(run(raiz)))

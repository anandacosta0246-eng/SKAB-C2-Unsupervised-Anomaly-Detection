"""SKAB C2 1.25: evidencia fisica e temporal, somente validacao B.
Colab: usa resultados existentes e sete CSVs brutos de validacao.
Auditoria offline: SKAB_125_ZIPS=/pasta com ZIPs; nao usa dados brutos.
"""
from pathlib import Path
import os, json, hashlib, zipfile, datetime, io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('/content/drive/MyDrive/Processamento_IA_Trabalho_C2/SKAB_V1_C2')
R=ROOT/'02_resultados_C2'; V=R/'07_avaliacao_validacao'
OFFLINE=os.getenv('SKAB_125_ZIPS')
SENS=['Accelerometer1RMS','Accelerometer2RMS','Current','Pressure','Temperature','Thermocouple','Voltage','Volume Flow RateRMS']
DESC={'other/13.csv':('Escoamento bifasico na entrada da bomba (cavitacao)','Vibracao, vazao e pressao'), 'other/6.csv':('Desequilibrio do rotor com comportamento linear','Vibracao; corrente como hipotese complementar'), 'other/9.csv':('Desequilibrio do rotor com comportamento exponencial','Vibracao; corrente como hipotese complementar'), 'valve1/15.csv':('Fechamento de valvula na entrada da bomba','Vazao e pressao; vibracao como hipotese complementar'), 'valve1/3.csv':('Fechamento de valvula na entrada da bomba','Vazao e pressao; vibracao como hipotese complementar'), 'valve1/5.csv':('Fechamento de valvula na entrada da bomba','Vazao e pressao; vibracao como hipotese complementar'), 'valve2/3.csv':('Fechamento de valvula na saida da bomba','Vazao e pressao')}
SOURCES={'E':('Resultados_SKAB_1_20_E_Comparacao_Regimes.zip', R/'08_experimento_normal/04_avaliacao_comparativa_1_20_E'), 'D3':('Resultados_SKAB_1_22_D3_Comparacao_Ablacao.zip', V/'robustez_sensores_1_22/06_comparacao_ablacao'), 'A':('Resultados_SKAB_1_23_A_SHAP_Isolation_Forest.zip', V/'shap_isolation_forest_1_23_A'), 'L':('Resultados_SKAB_1_24_Explicabilidade_LSTM(1).zip', V/'explicabilidade_lstm_1_24')}
HASH={}
def read(stage, name, csv=True):
    zname, folder=SOURCES[stage]
    if OFFLINE:
        with zipfile.ZipFile(Path(OFFLINE)/zname) as z: data=z.read(name)
    else:
        options=[p/name for p in [folder,*sorted(folder.parent.glob(folder.name+'_*'))] if (p/name).is_file()]
        if not options: raise FileNotFoundError(f'{name} nao encontrado em {folder}')
        contents=[p.read_bytes() for p in options]
        if len({hashlib.sha256(b).hexdigest() for b in contents})!=1:
            raise ValueError(f'Versoes diferentes de {name}: {options}. Identifique a pasta correta antes de continuar.')
        data=contents[0]
    HASH[name]=hashlib.sha256(data).hexdigest()
    return pd.read_csv(io.BytesIO(data)) if csv else json.loads(data)

def main():
    preds=read('E','previsoes_avaliadas_SKAB_1_20_E.csv')
    ev=read('E','eventos_temporais_SKAB_1_20_E.csv')
    ab=read('D3','eventos_temporais_SKAB_1_22_D3.csv')
    sh=read('A','shap_sensores_SKAB_1_23_A.csv')
    shobs=read('A','observacoes_explicadas_SKAB_1_23_A.csv')
    fam=read('A','importancia_familias_SKAB_1_23_A.csv')
    lstm=read('L','contribuicoes_SKAB_1_24.csv')
    for stage,name in [('E','politica_avaliacao_SKAB_1_20_E.json'),('D3','politica_comparacao_SKAB_1_22_D3.json'),('A','politica_SHAP_SKAB_1_23_A.json'),('L','politica_SKAB_1_24.json')]:
        pol=read(stage,name,False)
        assert pol.get('teste_utilizado') is False,(name,'teste nao confirmado como reservado')
    key=['Modelo','Regime','experiment']; idkey=key+['row_id']
    assert len(preds)==76610 and not preds.duplicated(idkey).any() and set(preds.experiment)==set(DESC)
    assert len(ev)==70 and not ev.duplicated(key).any() and len(ab)==1750
    assert set(preds.Regime)=={'Original','Normal'} and len(preds.Modelo.unique())==5
    assert preds.groupby(['Modelo','Regime']).size().eq(7661).all()
    preds['datetime']=pd.to_datetime(preds.datetime); ev['CP1']=pd.to_datetime(ev.CP1)
    assert len(lstm)==122576 and not lstm.duplicated(['Regime','experiment','row_id','Sensor']).any()
    assert not sh.duplicated(['Regime','experiment','row_id','Sensor']).any()
    refs=preds[(preds.Modelo=='Isolation_Forest')&(preds.Regime=='Original')].copy()
    refcols=['experiment','row_id','datetime','y_true','changepoint']
    for _,g in preds.groupby(['Modelo','Regime']):
        j=g[refcols].merge(refs[refcols],on=['experiment','row_id'],suffixes=('','_ref'),validate='one_to_one')
        assert len(j)==7661 and all(j[c].eq(j[c+'_ref']).all() for c in ['datetime','y_true','changepoint'])
    rows=[]; local=[]
    for _,r in ev.iterrows():
        g=preds[(preds.Modelo==r.Modelo)&(preds.Regime==r.Regime)&(preds.experiment==r.experiment)].sort_values(['datetime','row_id'])
        cp=g.loc[g.changepoint==1,'datetime'].min(); assert cp==r.CP1
        tp=g[(g.y_true==1)&(g.y_pred==1)]; detected=not tp.empty
        assert detected==r.Evento_detectado and len(tp)==r.TP_evento
        first=tp.iloc[0] if detected else None
        delay=(first.datetime-cp).total_seconds() if detected else np.nan
        assert (np.isnan(delay) and pd.isna(r.Atraso_s)) or np.isclose(delay,r.Atraso_s)
        d=r.to_dict(); d.update(Falha_documentada=DESC[r.experiment][0],Hipotese_fisica=DESC[r.experiment][1],Primeiro_TP_row_id=int(first.row_id) if detected else np.nan,Primeiro_TP_score=first.y_score if detected else np.nan,FP_pontuais=int(((g.y_true==0)&(g.y_pred==1)).sum()),N_anomalias=int(g.y_true.sum()),Status_temporal='Perdido' if not detected else ('Alarme_ja_ativo' if r.Alarme_ja_ativo_CP1 else 'Deteccao_a_partir_CP1'))
        rows.append(d)
        if not detected or r.Modelo not in ['Isolation_Forest','LSTM_Autoencoder']: continue
        base={'Modelo':r.Modelo,'Regime':r.Regime,'experiment':r.experiment,'row_id':int(first.row_id),'Atraso_s':delay,'Alarme_ja_ativo_CP1':r.Alarme_ja_ativo_CP1,'Score':first.y_score}
        if r.Modelo=='Isolation_Forest':
            o=shobs[(shobs.Regime==r.Regime)&(shobs.experiment==r.experiment)&(shobs.row_id==first.row_id)]
            h=sh[(sh.Regime==r.Regime)&(sh.experiment==r.experiment)&(sh.row_id==first.row_id)]
            assert len(o)==1 and len(h)==8 and np.isclose(o.y_score.iloc[0],first.y_score)
            assert np.isclose(o.Base_SHAP.iloc[0]+h.SHAP_liquido.sum(),first.y_score)
            for _,s in h.iterrows(): local.append(dict(base,Sensor=s.Sensor,Metodo='SHAP_liquido',Contribuicao=s.SHAP_liquido,Participacao_pct=np.nan))
        else:
            h=lstm[(lstm.Regime==r.Regime)&(lstm.experiment==r.experiment)&(lstm.row_id==first.row_id)]
            assert len(h)==8 and np.isclose(h.Contribuicao_score.sum(),first.y_score)
            for _,s in h.iterrows(): local.append(dict(base,Sensor=s.Sensor,Metodo='MSE_sensor/8',Contribuicao=s.Contribuicao_score,Participacao_pct=s.Participacao_pct))
    events=pd.DataFrame(rows); local=pd.DataFrame(local)
    candidates=events[events.Antecedencia_candidata_s.notna()].copy()
    candidates['Interpretacao']='Alarme anterior ao CP1; candidato, nao prova de previsao fisica; rotulo normal permanece FP.'
    ef=events.groupby(['Modelo','Regime','Familia'] if 'Familia' in events else ['Modelo','Regime',events.experiment.str.split('/').str[0].rename('Familia')]).agg(Eventos=('experiment','size'),Detectados=('Evento_detectado','sum'),Atraso_medio_s=('Atraso_s','mean'),Alarmes_ativos_CP1=('Alarme_ja_ativo_CP1','sum'),FP_pontuais=('FP_pontuais','sum')).reset_index()
    ab=ab[ab.Condicao=='Ablacao_efetiva'].merge(events[key+['Evento_detectado','Atraso_s','TP_evento']],on=key,suffixes=('','_ref'),validate='many_to_one')
    assert len(ab)==560
    ab['Mudanca_evento']=np.select([ab.Evento_detectado&~ab.Evento_detectado_ref,~ab.Evento_detectado&ab.Evento_detectado_ref],['Ganho','Perda'],default='Sem mudanca')
    ab['Delta_atraso_s']=ab.Atraso_s-ab.Atraso_s_ref
    lfam=lstm.groupby(['Regime','Familia','Sensor'],as_index=False).agg(MSE_medio=('MSE_sensor','mean'),Soma_MSE=('MSE_sensor','sum'))
    lfam['Participacao_erro_total_pct']=100*lfam.Soma_MSE/lfam.groupby(['Regime','Familia']).Soma_MSE.transform('sum')
    # Sinais brutos: somente sete arquivos de validacao, nunca teste.
    signal=[]
    if not OFFLINE:
        data_dir=ROOT/'01_pacote_extraido/SKAB_V1_SHARED/01_Data/data'
        for exp in DESC:
            f=data_dir/exp; assert f.is_file(),f
            raw=pd.read_csv(f,sep=None,engine='python'); raw.columns=raw.columns.str.strip()
            assert set(SENS+['datetime','anomaly','changepoint']).issubset(raw.columns),(f,raw.columns.tolist())
            raw['datetime']=pd.to_datetime(raw.datetime); raw['row_id']=np.arange(len(raw)); raw['experiment']=exp
            target=refs[refs.experiment==exp][refcols]
            m=target.merge(raw,on=['experiment','row_id'],suffixes=('','_raw'),validate='one_to_one')
            assert len(m)==len(target) and m.datetime.eq(m.datetime_raw).all() and m.y_true.eq(m.anomaly).all() and m.changepoint.eq(m.changepoint_raw).all(),f
            HASH['raw/'+exp]=hashlib.sha256(f.read_bytes()).hexdigest()
            cp=m.loc[m.changepoint==1,'datetime'].min(); t=(m.datetime-cp).dt.total_seconds()
            for sensor in SENS:
                pre=m.loc[t.ge(-60)&t.lt(0)&m.y_true.eq(0),sensor].astype(float)
                post=m.loc[t.ge(0)&t.lt(60)&m.y_true.eq(1),sensor].astype(float)
                assert np.isfinite(pre).all() and np.isfinite(post).all() and len(pre)>0 and len(post)>0,(exp,sensor)
                signal.append(dict(experiment=exp,Sensor=sensor,N_pre=len(pre),N_pos=len(post),Media_pre=pre.mean(),Media_pos=post.mean(),Delta_media=post.mean()-pre.mean(),Mediana_pre=pre.median(),Mediana_pos=post.median(),DP_pre=pre.std(ddof=0),DP_pos=post.std(ddof=0)))
        assert len(signal)==56
    out=Path(os.getenv('SKAB_125_OUT',str(V/'interpretacao_transientes_1_25')))
    if out.exists(): out=out.with_name(out.name+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True)
    tables={'eventos_referencia':events,'resumo_familias':ef,'antecedencias_candidatas':candidates,'explicacoes_primeiro_TP':local,'ablacao_por_evento':ab,'SHAP_familias':fam,'LSTM_familias':lfam}
    if signal: tables['sinais_brutos_CP1']=pd.DataFrame(signal)
    for n,t in tables.items(): t.to_csv(out/f'{n}_SKAB_1_25.csv',index=False)
    for regime in ['Original','Normal']:
        mat=events[events.Regime==regime].pivot(index='Modelo',columns='experiment',values='Atraso_s').reindex(columns=list(DESC))
        fig,ax=plt.subplots(figsize=(12,4)); img=ax.imshow(np.ma.masked_invalid(mat.values),aspect='auto',cmap='viridis'); ax.set_xticks(range(7),mat.columns,rotation=35,ha='right'); ax.set_yticks(range(len(mat)),mat.index)
        for i in range(len(mat)):
            for j in range(7):
                v=mat.iloc[i,j]; ax.text(j,i,'ND' if pd.isna(v) else f'{v:g}',ha='center',va='center',color='black' if pd.isna(v) or v>150 else 'white')
        ax.set_title(f'{regime}: atraso do primeiro TP (s); ND = evento nao detectado'); fig.colorbar(img,ax=ax,label='s'); fig.tight_layout(); fig.savefig(out/f'atrasos_{regime}_SKAB_1_25.png',dpi=300); plt.close(fig)
    policy={'etapa':'1.25','cenario':'B','particao':'validation','teste_utilizado':False,'novo_treinamento':False,'nova_inferencia':False,'sinais_brutos_verificados':bool(signal),'fonte_descricao_falhas':'https://github.com/waico/SKAB/blob/master/data/README.md','hashes':HASH,'limitacoes':['CP1 e rotulo, nao instante fisico independente','Antecedencia candidata permanece FP sob rotulo oficial','SHAP e decomposicao MSE medem aspectos distintos; nao comparar magnitudes diretamente','Ablacao altera treinamento e limiar; nao causalidade','Comparacao bruta local antes/depois CP1 descritiva, sem prova causal; janelas temporais podem conter lacunas']}
    (out/'politica_SKAB_1_25.json').write_text(json.dumps(policy,indent=2,ensure_ascii=False),encoding='utf-8')
    archive=out.parent/('Resultados_SKAB_1_25_Interpretacao_Transientes'+('_offline' if OFFLINE else '')+'.zip')
    if archive.exists(): archive=archive.with_name(archive.stem+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()): z.write(f,f.name)
    print('ETAPA 1.25 |',len(events),'eventos |',len(local),'contribuicoes locais |',len(ab),'ablacoes por evento |',len(candidates),'antecedencias candidatas |',len(signal),'diagnosticos de sinais brutos')
    print('ZIP:',archive)
    if not OFFLINE:
        from google.colab import files
        files.download(str(archive))
    else: print('Auditoria offline parcial: sinais brutos pendentes de reproducao no Colab.')

if __name__=='__main__': main()

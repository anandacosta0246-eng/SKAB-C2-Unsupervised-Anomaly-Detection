#!/usr/bin/env python3
"""SKAB V2: analise temporal descritiva sobre previsoes congeladas 2.14.
Nao ajusta modelos, nao altera limiares, nao usa dados externos.
"""
import argparse, hashlib, json, zipfile
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd

EXPECTED='b3260336174d1041b821e9cb280c006381e7f81115cf057e4f82cd0529aed5da'
MODELS=['IF','T2','SPE','OCSVM','LSTM']
POLICIES={'P95':'y_pred_P95','complementar':'y_pred_complementar'}
NAME='Resultados_SKAB_2_14_Avaliacao_Final_Teste.zip'
OUTNAME='Resultados_SKAB_2_15_Analise_Temporal.zip'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path); ap.add_argument('--zip',type=Path); ap.add_argument('--out',type=Path); args=ap.parse_args()
    if args.zip: src=args.zip
    else:
        if not args.root: ap.error('Informe --root ou --zip')
        v2=args.root/'SKAB_V2_C2'
        matches=[p for p in (v2/'08_avaliacao_teste').rglob(NAME) if sha(p)==EXPECTED]
        if not matches: raise RuntimeError('ZIP 2.14 auditado nao localizado no Drive')
        src=sorted(matches)[0]
    if args.out: out=args.out
    elif args.root: out=args.root/'08_avaliacao_teste'/datetime.now(timezone.utc).strftime('2_15_%Y%m%dT%H%M%S_%fZ') if args.root.name=='SKAB_V2_C2' else args.root/'SKAB_V2_C2'/'08_avaliacao_teste'/datetime.now(timezone.utc).strftime('2_15_%Y%m%dT%H%M%S_%fZ')
    else: ap.error('Informe --out com --zip')
    out.mkdir(parents=True,exist_ok=False)
    checks=[]
    def ck(ok,msg):
        checks.append({'verificacao':msg,'resultado':'OK' if ok else 'FALHA'})
        if not ok: raise AssertionError(msg)
    ck(sha(src)==EXPECTED,'SHA256 do ZIP 2.14')
    with zipfile.ZipFile(src) as z:
        ck(z.testzip() is None,'CRC do ZIP 2.14')
        inv=pd.read_csv(z.open('inventario_2_14.csv'))
        ck(set(inv.arquivo)==set(z.namelist())-{'inventario_2_14.csv'},'Inventario integral')
        for r in inv.itertuples():
            b=z.read(r.arquivo); ck(hashlib.sha256(b).hexdigest()==r.sha256 and len(b)==r.bytes,'Integridade: '+r.arquivo)
        st=json.loads(z.read('status_2_14.json')); pol=json.loads(z.read('politica_2_14.json'))
        ck(st['status']=='AVALIACAO_TESTE_OK' and st['verificacoes_falha']==0,'Status anterior')
        ck(not st['ajuste_realizado'] and not st['teste_usado_para_ajuste'] and not st['limiares_alterados'],'Sem ajuste ou alteracao de limiares')
        df=pd.read_csv(z.open('previsoes_teste_2_14.csv'),float_precision='round_trip')
        metrics=pd.read_csv(z.open('metricas_teste_2_14.csv'))
    ck(len(df)==39675 and set(df.modelo)==set(MODELS),'39.675 previsoes e cinco detectores')
    ck(not df.duplicated(['modelo','experiment','row_id']).any(),'Chaves unicas')
    df['datetime']=pd.to_datetime(df.datetime,errors='raise')
    df=df.sort_values(['modelo','experiment','row_id']).reset_index(drop=True)
    meta=['experiment','row_id','datetime','family','segmento','delta_t_s','y_true','changepoint','historico_completo_60']
    ref=df[df.modelo=='IF'][meta].reset_index(drop=True)
    ck(len(ref)==7935 and ref.experiment.nunique()==7 and ref.y_true.sum()==2764,'Cobertura e rotulos do teste')
    ck(ref.changepoint.sum()==27,'27 marcadores changepoint')
    ck(ref.groupby('experiment').segmento.nunique().sum()==43,'43 segmentos')
    for c in ['y_true','changepoint',*POLICIES.values()]: ck(df[c].isin([0,1]).all(),'Binario: '+c)
    ck(np.isfinite(df.y_score).all(),'Escores finitos')
    for m in MODELS:
        g=df[df.modelo==m].reset_index(drop=True)
        ck(g[meta].equals(ref),'Alinhamento temporal '+m)
        cfg=pol['protocolo']['detectores'][m]
        for policy,col in POLICIES.items():
            lim=cfg['limiar_referencia' if policy=='P95' else 'limiar_complementar']
            ck(np.array_equal(g[col].to_numpy(),(g.y_score.to_numpy()>lim).astype(int)),f'Classificacao congelada {m} {policy}')
            r=metrics[(metrics.modelo==m)&(metrics.politica==policy)].iloc[0]
            y=g.y_true.to_numpy(); p=g[col].to_numpy()
            ck(int(((y==0)&(p==1)).sum())==r.FP and int(((y==1)&(p==1)).sum())==r.TP,f'Matriz conferida {m} {policy}')
    events=[]; cps=[]; false=[]; episodes=[]
    for (m,e),g in df.groupby(['modelo','experiment'],sort=False):
        g=g.reset_index(drop=True); y=g.y_true.to_numpy(); seg=g.segmento.to_numpy(); t=g.datetime; n=len(g)
        dt=t.diff().dt.total_seconds().to_numpy(); same=np.r_[False,seg[1:]==seg[:-1]]
        ck(np.all((dt[1:]>0)) and np.allclose(dt[1:],g.delta_t_s.to_numpy()[1:]),f'Timestamps {m} {e}')
        ck(np.array_equal(same[1:],dt[1:]<=2),f'Segmentacao {m} {e}')
        prev_y=np.r_[-1,y[:-1]]; normal=y==0
        exposure=float(np.nansum(np.where(same & normal & (prev_y==0),dt,0)))
        start=np.flatnonzero((y==1)&(prev_y!=1)); end=np.flatnonzero((y==1)&(np.r_[y[1:],-1]!=1)); cp=np.flatnonzero(g.changepoint.to_numpy()==1)
        ck(len(start)==len(end)==1 and g.changepoint.iloc[start[0]]==1,f'Evento rotulado e inicio CP {m} {e}')
        def sec(i,j): return float((t.iloc[j]-t.iloc[i]).total_seconds())
        def first(indices): return int(indices[0]) if len(indices) else None
        for policy,col in POLICIES.items():
            p=g[col].to_numpy(); prev_p=np.r_[0,p[:-1]]; f=normal&(p==1); prev_f=np.r_[False,f[:-1]]
            fs=np.flatnonzero(f&(~prev_f|~same)); fe=np.flatnonzero(f&(~np.r_[f[1:],False]|~np.r_[same[1:],False]))
            ck(len(fs)==len(fe),f'Episodios FP {m} {e} {policy}')
            onset_count=0; carry_count=0; boundary_count=0
            for j,(a,b) in enumerate(zip(fs,fe),1):
                kind='inicio_observado' if same[a] and prev_p[a]==0 else ('persistente_apos_anomalia' if same[a] and prev_y[a]==1 and prev_p[a]==1 else 'inicio_segmento_indeterminado')
                onset_count+=kind=='inicio_observado'; carry_count+=kind=='persistente_apos_anomalia'; boundary_count+=kind=='inicio_segmento_indeterminado'
                episodes.append(dict(modelo=m,politica=policy,experiment=e,episodio=j,tipo=kind,row_inicio=int(g.row_id.iloc[a]),row_fim=int(g.row_id.iloc[b]),inicio=str(t.iloc[a]),fim=str(t.iloc[b]),n_pontos=int(b-a+1),duracao_entre_amostras_s=sec(a,b)))
            false.append(dict(modelo=m,politica=policy,experiment=e,family=g.family.iloc[0],normais=int(normal.sum()),exposicao_normal_s=exposure,FP=int(f.sum()),episodios_FP=len(fs),inicios_observados=onset_count,persistentes_apos_anomalia=carry_count,inicios_segmento_indeterminados=boundary_count))
            for j,(a,b) in enumerate(zip(start,end),1):
                hit=first(np.flatnonzero(p[a:b+1]==1)+a)
                pre=np.flatnonzero((np.arange(n)<a)&(y==0)&(p==1)&(seg==seg[a])&((t.iloc[a]-t).dt.total_seconds().to_numpy()<=60))
                pre_first=first(pre); pre_last=int(pre[-1]) if len(pre) else None
                events.append(dict(modelo=m,politica=policy,experiment=e,family=g.family.iloc[0],evento=j,row_inicio=int(g.row_id.iloc[a]),row_fim=int(g.row_id.iloc[b]),inicio=str(t.iloc[a]),fim=str(t.iloc[b]),n_anomalas=int(b-a+1),detectado=int(hit is not None),primeiro_alarme_row=None if hit is None else int(g.row_id.iloc[hit]),primeiro_alarme=None if hit is None else str(t.iloc[hit]),atraso_s=None if hit is None else sec(a,hit),detecao_apos_lacuna=None if hit is None else int(seg[hit]!=seg[a]),duracao_observada_entre_extremos_s=sec(a,b),n_alarmes_pre_60s=len(pre),antecedencia_primeiro_s=None if pre_first is None else sec(pre_first,a),antecedencia_ultimo_s=None if pre_last is None else sec(pre_last,a)))
            for j,a in enumerate(cp):
                # Intervalos distintos, sem atribuir um mesmo alarme a dois marcadores.
                b=int(cp[j+1]-1) if j+1<len(cp) else n-1
                kind='inicio_anomalia' if y[a]==1 and prev_y[a]!=1 else ('mudanca_interna' if y[a]==1 else 'retorno_normal' if prev_y[a]==1 else 'mudanca_normal')
                eligible=np.arange(a,b+1); eligible=eligible[y[eligible]==y[a]]
                hits=eligible[p[eligible]==1]; hit=first(hits)
                cps.append(dict(modelo=m,politica=policy,experiment=e,family=g.family.iloc[0],marcador=j+1,tipo=kind,row_id=int(g.row_id.iloc[a]),datetime=str(t.iloc[a]),y_true=int(y[a]),fim_intervalo=str(t.iloc[b]),n_pontos=len(eligible),sinalizacao=int(hit is not None),primeiro_alarme_row=None if hit is None else int(g.row_id.iloc[hit]),tempo_ate_sinalizacao_s=None if hit is None else sec(a,hit),apos_lacuna=None if hit is None else int(seg[hit]!=seg[a]),alarme_no_marcador=int(p[a])))
    ev=pd.DataFrame(events); cp=pd.DataFrame(cps); fa=pd.DataFrame(false); ep=pd.DataFrame(episodes)
    ck(len(ev)==70 and len(cp)==270,'7 eventos e 27 marcadores por modelo/politica')
    ck(len(fa)==70 and not fa.duplicated(['modelo','politica','experiment']).any(),'Uma linha por experimento/politica')
    ep_counts=ep.groupby(['modelo','politica','experiment']).agg(n_episodios=('episodio','size'),n_FP=('n_pontos','sum')).reset_index()
    reconc=fa.merge(ep_counts,on=['modelo','politica','experiment'],how='left').fillna({'n_episodios':0,'n_FP':0})
    ck((reconc.FP==reconc.n_FP).all() and (reconc.episodios_FP==reconc.n_episodios).all(),'Episodios reconciliados com pontos FP')
    ck(fa.groupby('experiment').exposicao_normal_s.nunique().eq(1).all(),'Exposicao identica para todos os modelos e politicas')
    ck((fa.episodios_FP==fa.inicios_observados+fa.persistentes_apos_anomalia+fa.inicios_segmento_indeterminados).all(),'Decomposicao dos episodios')
    for (m,p),r in fa.groupby(['modelo','politica']):
        mr=metrics[(metrics.modelo==m)&(metrics.politica==p)].iloc[0]
        ck(r.FP.sum()==mr.FP and r.normais.sum()==5171,f'Totais FP {m} {p}')
    def event_summary(g):
        delay=g.atraso_s.dropna(); lead=g.antecedencia_primeiro_s.dropna()
        return pd.Series(dict(eventos=len(g),detectados=int(g.detectado.sum()),recall_eventos=g.detectado.mean(),atraso_mediano_s=delay.median() if len(delay) else np.nan,atraso_medio_s=delay.mean() if len(delay) else np.nan,atraso_min_s=delay.min() if len(delay) else np.nan,atraso_max_s=delay.max() if len(delay) else np.nan,eventos_com_pre_alerta=int((g.n_alarmes_pre_60s>0).sum()),antecedencia_mediana_s=lead.median() if len(lead) else np.nan,detecoes_apos_lacuna=int(g.detecao_apos_lacuna.fillna(0).sum())))
    es=pd.DataFrame([dict(modelo=m,politica=p,**event_summary(g).to_dict()) for (m,p),g in ev.groupby(['modelo','politica'],sort=False)])
    fs=fa.groupby(['modelo','politica'],sort=False)[['normais','exposicao_normal_s','FP','episodios_FP','inicios_observados','persistentes_apos_anomalia','inicios_segmento_indeterminados']].sum().reset_index()
    for table in [fa,fs]:
        table['exposicao_normal_dias']=table.exposicao_normal_s/86400
        for c in ['FP','episodios_FP','inicios_observados']:
            table[c+'_por_dia']=table[c]/table.exposicao_normal_dias.replace(0,np.nan)
        table['FPR']=table.FP/table.normais
    cpsummary=cp.groupby(['modelo','politica','tipo'],sort=False).agg(marcadores=('marcador','size'),com_sinalizacao=('sinalizacao','sum'),tempo_mediano_s=('tempo_ate_sinalizacao_s','median')).reset_index()
    tables={'eventos_2_15':ev,'resumo_eventos_2_15':es,'changepoints_2_15':cp,'resumo_changepoints_2_15':cpsummary,'falsos_alarmes_experimento_2_15':fa,'resumo_falsos_alarmes_2_15':fs,'episodios_FP_2_15':ep,'auditoria_2_15':pd.DataFrame(checks)}
    for name,tab in tables.items(): tab.to_csv(out/(name+'.csv'),index=False)
    policy={'etapa':'2.15','origem_2_14_sha256':EXPECTED,'politicas':POLICIES,'evento':'bloco contiguo de rotulos anomaly=1 na ordem do experimento; lacunas internas nao criam novos eventos; atrasos em segundos de relogio, com indicador de cruzamento de lacuna','deteccao':'primeira previsao positiva dentro do evento, nao exige novo inicio de alarme; nao detectado fica sem atraso','pre_alerta':'sinalizacoes em pontos normais nos 60 segundos anteriores ao inicio, no mesmo segmento; primeira e ultima registradas; nao provam antecipacao causal e continuam falsos positivos','transiente':'marcadores changepoint do SKAB; proxy operacional, nao delimitacao fisica validada; janela ate imediatamente antes do proximo marcador ou fim do experimento; sinalizacoes em retorno normal nao sao deteccoes corretas','episodio_FP':'sequencia maxima de pontos normais sinalizados consecutivos dentro do segmento; reinicia em lacuna, experimento ou classe anomala; inclui persistencia e estado inicial desconhecido','exposicao':'soma de intervalos reais entre duas amostras normais consecutivas no mesmo segmento (1 ou 2 s); exclui lacunas e fronteiras normal/anomalia; conservadora','taxa':'episodios_FP / dias de exposicao normal; tambem reporta inicios observados e pontos FP por dia; extrapolacao de poucos minutos, nao medicao de dias reais','selecionado_apos_teste':'definicoes temporais descritivas explicitadas apos etapa 2.14; nao usadas para selecionar modelo/limiar','ajuste_realizado':False,'limiares_alterados':False,'aprovacao_professor':'pendente','teste_previamente_avaliado_V1':True}
    (out/'politica_2_15.json').write_text(json.dumps(policy,ensure_ascii=False,indent=2),encoding='utf8')
    status={'status':'ANALISE_TEMPORAL_OK','verificacoes_ok':len(checks),'verificacoes_falha':0,'modelos':5,'experimentos':7,'eventos_reais':7,'changepoints_reais':27,'politicas':2,'ajuste_realizado':False,'limiares_alterados':False}
    (out/'status_2_15.json').write_text(json.dumps(status,indent=2),encoding='utf8')
    pd.DataFrame([dict(arquivo=p.name,sha256=sha(p),bytes=p.stat().st_size) for p in sorted(out.iterdir()) if p.is_file()]).to_csv(out/'inventario_2_15.csv',index=False)
    with zipfile.ZipFile(out/OUTNAME,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file() and p.name!=OUTNAME: z.write(p,p.name)
    print(es.to_string(index=False)); print(fs.to_string(index=False)); print('Verificacoes aprovadas:',len(checks)); print('Pacote:',out/OUTNAME); print('RESULTADO: ANALISE_TEMPORAL_OK')

if __name__=='__main__': main()

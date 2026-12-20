"""SKAB C2 B V2: preparacao temporal, sem ajuste, sem alteracao do V1.
Uso: python SKAB_2_03_Preparacao_Temporal.py --root PASTA
"""
from pathlib import Path
import argparse, datetime, hashlib, json, zipfile
import numpy as np
import pandas as pd

SENSORS = ['Accelerometer1RMS','Accelerometer2RMS','Current','Pressure','Temperature','Thermocouple','Voltage','Volume Flow RateRMS']
ZIP = 'Resultados_SKAB_2_03_Preparacao_Temporal.zip'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p, v): p.write_text(json.dumps(v, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
def need(ok, msg):
    if not ok: raise ValueError(msg)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=Path('/content/drive/MyDrive/Processamento_IA_Trabalho_C2')); a=ap.parse_args()
    root=a.root.resolve(); v1=root/'SKAB_V1_C2'; v2=root/'SKAB_V2_C2'; audit=v2/'01_auditoria'; proto=v2/'00_protocolo_compartilhado_C1_C2'; base=v2/'02_preparacao_temporal'
    need(all(p.is_dir() and p.resolve()==p for p in (v1,v2,audit,proto,base)), 'Estrutura V1/V2 ausente ou insegura')
    out=base/('2_03_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')); out.mkdir(); data=out/'dados_preparados'; data.mkdir()
    checks=[]; stats=[]; gaps=[]; segments=[]; normal=[]; delta_rows=[]; output_inventory=[]
    def check(ok,msg):
        checks.append({'verificacao':msg,'resultado':'OK' if ok else 'FALHA'}); print(checks[-1]['resultado'],msg,flush=True); need(ok,msg)
    try:
        stfiles=sorted(audit.glob('2_02_*/status_2_02.json')); check(bool(stfiles),'Etapa 2.02 encontrada'); stfile=stfiles[-1]; st=json.loads(stfile.read_text()); check(st['status']=='CONTAGENS_E_ESTRUTURA_OK' and st['verificacoes_falha']==0,'Auditoria 2.02 aprovada')
        lock=json.loads((proto/'SKAB_V2_protocol_lock.json').read_text()); mp=proto/'SKAB_V2_B_split_manifest.csv'; cv=proto/'SKAB_V2_internal_cv_manifest.csv'
        check(sha(mp)==lock['split_manifest_sha256'] and sha(cv)==lock['cv_manifest_sha256'],'Manifestos congelados intactos')
        m=pd.read_csv(mp); inv=pd.read_csv(stfile.parent/'inventario_dados_brutos_2_02.csv'); diag=pd.read_csv(stfile.parent/'diagnostico_experimentos_2_02.csv')
        check(len(m)==len(inv)==len(diag)==34 and m.experiment.is_unique and inv.experiment.is_unique and diag.experiment.is_unique and set(m.experiment)==set(inv.experiment)==set(diag.experiment),'Identidade dos 34 experimentos')
        check(m.groupby('split').size().to_dict()=={'test':7,'train':27},'Particionamento compartilhado')
        iv=inv.set_index('experiment'); dg=diag.set_index('experiment'); tables={'train':[],'test':[]}
        for r in m.itertuples(index=False):
            exp=r.experiment; i=iv.loc[exp]; d=dg.loc[exp]; p=Path(i.arquivo).resolve()
            check(p.is_file() and p.is_relative_to(v1) and p.relative_to(Path(st['fonte']).resolve()).as_posix()==exp and i.split==r.split and d.split==r.split and sha(p)==i.sha256,'Identidade e hash bruto: '+exp)
            f=pd.read_csv(p,sep=None,engine='python',encoding='utf-8-sig'); f.columns=f.columns.str.strip()
            required=['datetime','anomaly','changepoint']+SENSORS; need(set(required).issubset(f.columns),'Colunas ausentes: '+exp)
            t=pd.to_datetime(f.datetime,errors='raise'); y=pd.to_numeric(f.anomaly,errors='raise'); cp=pd.to_numeric(f.changepoint,errors='raise'); x=f[SENSORS].apply(pd.to_numeric,errors='raise')
            need(t.notna().all() and t.is_monotonic_increasing and t.is_unique and np.isfinite(x.to_numpy(dtype=float)).all() and y.isin([0,1]).all() and cp.isin([0,1]).all(),'Qualidade incompatível com 2.02: '+exp)
            n=len(f); counts=(n,int(y.eq(0).sum()),int(y.eq(1).sum()),int(cp.sum()),int((y.eq(1)&~y.shift().eq(1)).sum()))
            need(counts==(r.n_samples,r.n_normal,r.n_anomaly,r.changepoints,r.anomaly_episodes),'Contagens divergentes: '+exp)
            dt=t.diff().dt.total_seconds(); gap=dt.gt(2); seg=gap.cumsum().astype(int); normal_mask=y.eq(0); start=normal_mask & (gap | ~normal_mask.shift(1,fill_value=False)); ns=start.cumsum().sub(1).where(normal_mask).astype('Int64')
            need(int(dt.gt(1).sum())==int(d.intervalos_acima_cadencia) and float(dt.dropna().mode().iloc[0])==1.0,'Cadência divergente: '+exp)
            # Normal segments use labels only for training eligibility; evaluation segments use timestamps only.
            frame=pd.DataFrame({'experiment':exp,'family':r.family,'split':r.split,'row_id':np.arange(n,dtype=np.int64),'datetime':t,'anomaly':y.astype(int),'changepoint':cp.astype(int),'delta_t_s':dt,'gap_inicio':gap,'segmento':seg,'segmento_normal_treino':ns if r.split=='train' else pd.Series(pd.NA,index=f.index,dtype='Int64')})
            frame=pd.concat([frame,x],axis=1); tables[r.split].append(frame)
            for j in np.flatnonzero(gap.to_numpy()): gaps.append({'experiment':exp,'split':r.split,'row_id_anterior':int(j-1),'row_id_inicio':int(j),'datetime_anterior':str(t.iloc[j-1]),'datetime_inicio':str(t.iloc[j]),'delta_t_s':float(dt.iloc[j])})
            for val,cnt in dt.dropna().value_counts().items(): delta_rows.append({'experiment':exp,'split':r.split,'delta_t_s':float(val),'quantidade':int(cnt)})
            for sid,g in frame.groupby('segmento',sort=False):
                length=len(g); segments.append({'experiment':exp,'split':r.split,'segmento':int(sid),'row_id_inicio':int(g.row_id.iloc[0]),'row_id_fim':int(g.row_id.iloc[-1]),'n_obs':length,'duracao_observada_s':float((g.datetime.iloc[-1]-g.datetime.iloc[0]).total_seconds()),'historico_completo_60':max(0,length-59),'historico_incompleto_60':min(59,length)})
            if r.split=='train':
                for sid,g in frame[normal_mask].groupby('segmento_normal_treino',sort=False):
                    length=len(g); need(g.anomaly.eq(0).all() and g.segmento.nunique()==1 and np.all(np.diff(g.row_id)==1),'Segmento normal inválido: '+exp)
                    normal.append({'experiment':exp,'family':r.family,'segmento_normal_treino':int(sid),'segmento':int(g.segmento.iloc[0]),'row_id_inicio':int(g.row_id.iloc[0]),'row_id_fim':int(g.row_id.iloc[-1]),'n_obs':length,'janelas_potenciais_60_stride10':max(0,1+(length-60)//10)})
            stats.append({'experiment':exp,'family':r.family,'split':r.split,'n_samples':n,'n_normal':counts[1],'n_anomaly':counts[2],'changepoints':counts[3],'intervalos_1s':int(dt.eq(1).sum()),'intervalos_1_a_2s':int((dt.gt(1)&dt.le(2)).sum()),'gaps_acima_2s':int(gap.sum()),'segmentos_temporais':int(seg.nunique()),'segmentos_normais_treino':int(ns.nunique()) if r.split=='train' else 0,'max_delta_s':float(dt.max())})
            check(sha(p)==i.sha256,'Original preservado: '+exp)
        for part, frames in tables.items():
            df=pd.concat(frames,ignore_index=True); expected=m[m.split==part]; check(len(df)==expected.n_samples.sum() and int(df.anomaly.eq(0).sum())==expected.n_normal.sum() and int(df.anomaly.sum())==expected.n_anomaly.sum() and int(df.changepoint.sum())==expected.changepoints.sum() and not df.duplicated(['experiment','row_id']).any(),'Cobertura e rótulos preservados: '+part)
            if part=='train': check(df.segmento_normal_treino.notna().equals(df.anomaly.eq(0)),'Somente normais elegíveis para ajuste')
            else: check(df.segmento_normal_treino.isna().all(),'Teste sem segmentos elegíveis para ajuste')
            dest=data/f'dados_temporais_{part}_2_03.csv'; df.to_csv(dest,index=False); output_inventory.append({'arquivo':str(dest.relative_to(out)),'sha256':sha(dest),'linhas':len(df)})
        ss=pd.DataFrame(stats); sg=pd.DataFrame(segments); nn=pd.DataFrame(normal); check(int(sg.n_obs.sum())==37401 and len(sg)==int(ss.gaps_acima_2s.sum())+34 and int(nn.n_obs.sum())==19163,'Cobertura dos segmentos temporais e normais')
        check(int(ss.intervalos_1_a_2s.sum()+ss.gaps_acima_2s.sum())==int(diag.intervalos_acima_cadencia.sum()),'Reconciliação dos intervalos irregulares')
        summary=ss.groupby('split',as_index=False).agg(experimentos=('experiment','size'),observacoes=('n_samples','sum'),normais=('n_normal','sum'),anomalias=('n_anomaly','sum'),intervalos_1s=('intervalos_1s','sum'),intervalos_1_a_2s=('intervalos_1_a_2s','sum'),gaps_acima_2s=('gaps_acima_2s','sum'),segmentos_temporais=('segmentos_temporais','sum'),segmentos_normais_treino=('segmentos_normais_treino','sum'))
        summary=summary.merge(sg.groupby('split',as_index=False)[['historico_completo_60','historico_incompleto_60']].sum(),on='split'); summary['janelas_normais_potenciais_60_stride10']=summary.split.map({'train':int(nn.janelas_potenciais_60_stride10.sum()),'test':0}); summary.to_csv(out/'resumo_particoes_2_03.csv',index=False)
        status='PREPARACAO_TEMPORAL_OK'; err=None
    except Exception as exc:
        status='PREPARACAO_TEMPORAL_COM_FALHAS'; err=str(exc); print('FALHA:',err,flush=True)
        checks.append({'verificacao':err,'resultado':'FALHA'})
    for name,rows,cols in [ ('auditoria',checks,['verificacao','resultado']),('diagnostico_experimentos',stats,None),('gaps',gaps,['experiment','split','row_id_anterior','row_id_inicio','datetime_anterior','datetime_inicio','delta_t_s']),('segmentos_temporais',segments,None),('segmentos_normais_treino',normal,None),('distribuicao_intervalos',delta_rows,None),('inventario_dados_preparados',output_inventory,None) ]:
        pd.DataFrame(rows,columns=cols).to_csv(out/f'{name}_2_03.csv',index=False)
    dump(out/'politica_temporal_2_03.json',{'gap_maximo_s':2,'novo_segmento':'delta_t_s > 2','row_id_base':0,'interpolacao':False,'reamostragem':False,'exclusao_outliers':False,'janelas_futuras':{'tamanho_observacoes':60,'stride_treino':10,'stride_avaliacao':1,'preenchimento_causal':'repetir primeira observação do segmento apenas no início da janela de avaliação; não executado nesta etapa'},'normalizacao_executada':False,'rotulos_como_atributos':False,'segmentos_normais':'somente treino, sem cruzar gaps ou anomalias','avaliacao':'segmentação exclusivamente temporal, sem usar rótulos para gerar segmentos','tempo':'usar timestamps reais; não assumir 60 observações = 60 segundos'})
    dump(out/'status_2_03.json',{'etapa':'2.03','status':status,'erro':err,'experimentos_processados':len(stats),'verificacoes_ok':sum(c['resultado']=='OK' for c in checks),'verificacoes_falha':sum(c['resultado']=='FALHA' for c in checks),'modelos_treinados':False,'janelas_construidas':False,'teste_usado_para_ajuste':False,'aprovacao_professor':'PENDENTE_CONFORME_2_01','proxima_etapa':'2.04 - folds compartilhados' if err is None else 'Revisar falhas','dados_preparados':str(data),'observacao':'ZIP contém apenas diagnósticos e metadados, não os dados dos sensores.'})
    with zipfile.ZipFile(out/ZIP,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file() and p.suffix in {'.csv','.json'}: z.write(p,p.name)
    print('RESULTADO:',status,flush=True); print('Pacote:',out/ZIP,flush=True)
    if err: raise SystemExit(1)

if __name__=='__main__': main()

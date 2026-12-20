"""Auditoria somente leitura do SKAB B_V2. Não ajusta modelos nem altera V1.
Uso: python SKAB_2_02_Auditoria_Dados_Brutos.py --root PASTA [--raw-dir PASTA]
"""
from pathlib import Path
import argparse, hashlib, json, zipfile, datetime
import numpy as np
import pandas as pd

SENSORS=['Accelerometer1RMS','Accelerometer2RMS','Current','Pressure','Temperature','Thermocouple','Voltage','Volume Flow RateRMS']
COLS=['datetime','anomaly','changepoint']+SENSORS
ZIP_NAME='Resultados_SKAB_2_02_Auditoria_Dados_Brutos.zip'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path('/content/drive/MyDrive/Processamento_IA_Trabalho_C2'))
    ap.add_argument('--raw-dir',type=Path,default=None)
    a=ap.parse_args(); root=a.root.resolve(); v1=root/'SKAB_V1_C2'; v2=root/'SKAB_V2_C2'
    audit=v2/'01_auditoria'; protocol=v2/'00_protocolo_compartilhado_C1_C2'
    if not v1.is_dir() or not audit.is_dir() or not protocol.is_dir() or v2.resolve()!=v2 or audit.resolve()!=audit or protocol.resolve()!=protocol:
        raise RuntimeError('Estrutura V1/V2 ausente ou insegura. Confira a etapa 2.01.')
    out=audit/('2_02_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')); out.mkdir()
    checks=[]; rows=[]; issues=[]; inventory=[]; candidates=[]; source=None
    def check(name, ok, details=''):
        checks.append(dict(verificacao=name,resultado='OK' if ok else 'FALHA',detalhe=str(details)))
        print(('OK ' if ok else 'FALHA ')+name,flush=True)
        return bool(ok)
    def require(name,ok,details=''):
        if not check(name,ok,details): raise ValueError(name+': '+str(details))
    def dump(name,obj): (out/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    try:
        statuses=sorted(audit.glob('2_01_*/status_2_01.json'))
        require('Etapa 2.01 disponível',bool(statuses))
        st=json.loads(statuses[-1].read_text()); require('Auditoria estrutural aprovada',st['status']=='AUDITORIA_ESTRUTURAL_OK')
        manifest=protocol/'SKAB_V2_B_split_manifest.csv'; cv=protocol/'SKAB_V2_internal_cv_manifest.csv'; lock=json.loads((protocol/'SKAB_V2_protocol_lock.json').read_text())
        require('Hash manifesto principal',sha(manifest)==lock['split_manifest_sha256'])
        require('Hash manifesto CV',sha(cv)==lock['cv_manifest_sha256'])
        inv=pd.read_csv(statuses[-1].parent/'inventario_sha256_2_01.csv')
        require('Arquivos compartilhados iguais aos auditados em 2.01',all((protocol/r.arquivo).is_file() and sha(protocol/r.arquivo)==r.sha256 for r in inv.itertuples()))
        m=pd.read_csv(manifest); ids=m.experiment.tolist()
        require('34 experimentos únicos e esperados',len(ids)==len(set(ids))==34 and set(m.split)=={'train','test'} and set(m.family)=={'other','valve1','valve2'} and all(len(Path(i).parts)==2 and Path(i).parts[0] in {'other','valve1','valve2'} and Path(i).name==i.split('/')[-1] and Path(i).suffix=='.csv' for i in ids))
        # Procura a raiz de dados pelo conjunto COMPLETO de caminhos do manifesto.
        # Não procura no V2 nem baixa dados novos; V1 continua somente leitura.
        search=a.raw_dir.resolve() if a.raw_dir else (v1/'01_pacote_extraido' if (v1/'01_pacote_extraido').is_dir() else v1)
        require('Pasta de busca existe',search.is_dir(),str(search))
        if a.raw_dir: roots={search}
        else: roots={p.parent.parent for p in search.rglob('10.csv') if p.parent.name=='other'} | {search}
        for p in sorted(roots):
            found=sum((p/i).is_file() for i in ids); candidates.append(dict(pasta=str(p),arquivos_encontrados=found,completa=found==34))
        complete=[Path(r['pasta']) for r in candidates if r['completa']]
        require('Raiz com todos os 34 CSVs encontrada',bool(complete),'Confira a pasta 01_pacote_extraido; se necessário informe --raw-dir.')
        if len(complete)>1:
            hashes=[[sha(p/i) for i in ids] for p in complete]
            require('Múltiplas cópias completas são idênticas',all(h==hashes[0] for h in hashes),'Se houver versões diferentes, informe --raw-dir explicitamente.')
        source=complete[0]; print('Fonte:',source,flush=True)
        for r in m.itertuples():
            p=source/r.experiment
            try:
                before=sha(p); inventory.append(dict(experiment=r.experiment,split=r.split,arquivo=str(p),sha256=before,bytes=p.stat().st_size))
                df=pd.read_csv(p,sep=None,engine='python',encoding='utf-8-sig'); df.columns=df.columns.str.strip()
                if not set(COLS).issubset(df.columns) or len(df.columns)!=len(set(df.columns)):
                    raise ValueError('Colunas ausentes/duplicadas: '+str(list(df.columns)))
                y=pd.to_numeric(df.anomaly,errors='coerce'); cp=pd.to_numeric(df.changepoint,errors='coerce')
                binary=bool(y.isin([0,1]).all() and cp.isin([0,1]).all())
                n0=int(y.eq(0).sum()); n1=int(y.eq(1).sum()); nc=int(cp.eq(1).sum()); ne=int((y.eq(1)&~y.shift(1).eq(1)).sum())
                count_ok=(len(df),n0,n1,nc,ne)==(r.n_samples,r.n_normal,r.n_anomaly,r.changepoints,r.anomaly_episodes)
                dt=pd.to_datetime(df.datetime,errors='coerce'); bad_dt=int(dt.isna().sum()); delta=dt.diff().dt.total_seconds(); positive=delta[delta>0]; mode=positive.mode(); cadence=float(mode.iloc[0]) if len(mode) else None
                x=df[SENSORS].apply(pd.to_numeric,errors='coerce'); missing=int(df[SENSORS].isna().sum().sum()); nonnum=int((x.isna()&df[SENSORS].notna()).sum().sum()); infinite=int(np.isinf(x.to_numpy(dtype=float)).sum())
                gaps=int((delta>cadence).sum()) if cadence is not None else None
                duplicate_ts=int(dt[dt.notna()].duplicated().sum()); backwards=int((delta<0).sum()); duplicate_rows=int(df.duplicated().sum())
                row=dict(experiment=r.experiment,family=r.family,split=r.split,n_samples=len(df),n_normal=n0,n_anomaly=n1,changepoints=nc,anomaly_episodes=ne,contagens_iguais=count_ok,rotulos_binarios=binary,sensores_presentes=8,datetime_invalidos=bad_dt,duplicatas_timestamp=duplicate_ts,duplicatas_linha=duplicate_rows,intervalos_negativos=backwards,cadencia_modal_segundos=cadence,intervalos_acima_cadencia=gaps,celulas_sensor_ausentes=missing,celulas_sensor_nao_numericas=nonnum,celulas_sensor_infinitas=infinite,colunas_extras=';'.join(sorted(set(df.columns)-set(COLS))),sha256_inalterado=sha(p)==before)
                rows.append(row)
                check('Identidade, rótulos e contagens: '+r.experiment,count_ok and binary and row['sha256_inalterado'],f'obtido={(len(df),n0,n1,nc,ne)}; esperado={(r.n_samples,r.n_normal,r.n_anomaly,r.changepoints,r.anomaly_episodes)}')
                # Problemas de qualidade são registrados, não corrigidos nesta etapa.
                for key in ['datetime_invalidos','duplicatas_timestamp','duplicatas_linha','intervalos_negativos','intervalos_acima_cadencia','celulas_sensor_ausentes','celulas_sensor_nao_numericas','celulas_sensor_infinitas']:
                    if row[key]: issues.append(dict(experiment=r.experiment,split=r.split,ocorrencia=key,quantidade=row[key]))
                if cadence is None: issues.append(dict(experiment=r.experiment,split=r.split,ocorrencia='cadencia_nao_identificada',quantidade=1))
            except Exception as exc:
                check('Leitura: '+r.experiment,False,str(exc))
        require('Todos os experimentos lidos',len(rows)==34)
        observed=pd.DataFrame(rows); fields=['n_samples','n_normal','n_anomaly','changepoints','anomaly_episodes']
        for part in ['train','test']:
            require('Totais conferidos: '+part,observed[observed.split==part][fields].sum().equals(m[m.split==part][fields].sum()))
    except Exception as exc:
        check('Conclusão da execução',False,str(exc))
        print('Auditoria interrompida:',exc,flush=True)
    ok=bool(checks) and all(r['resultado']=='OK' for r in checks) and len(rows)==34
    pd.DataFrame(checks).to_csv(out/'auditoria_2_02.csv',index=False)
    pd.DataFrame(rows,columns=['experiment','family','split','n_samples','n_normal','n_anomaly','changepoints','anomaly_episodes','contagens_iguais','rotulos_binarios','sensores_presentes','datetime_invalidos','duplicatas_timestamp','duplicatas_linha','intervalos_negativos','cadencia_modal_segundos','intervalos_acima_cadencia','celulas_sensor_ausentes','celulas_sensor_nao_numericas','celulas_sensor_infinitas','colunas_extras','sha256_inalterado']).to_csv(out/'diagnostico_experimentos_2_02.csv',index=False)
    pd.DataFrame(issues,columns=['experiment','split','ocorrencia','quantidade']).to_csv(out/'ocorrencias_qualidade_2_02.csv',index=False)
    pd.DataFrame(inventory,columns=['experiment','split','arquivo','sha256','bytes']).to_csv(out/'inventario_dados_brutos_2_02.csv',index=False)
    pd.DataFrame(candidates,columns=['pasta','arquivos_encontrados','completa']).to_csv(out/'localizacao_dados_2_02.csv',index=False)
    if rows:
        summary=pd.DataFrame(rows).groupby('split',as_index=False).agg(experimentos=('experiment','size'),observacoes=('n_samples','sum'),normais=('n_normal','sum'),anomalias=('n_anomaly','sum'),changepoints=('changepoints','sum'),episodios=('anomaly_episodes','sum'))
    else: summary=pd.DataFrame(columns=['split','experimentos','observacoes','normais','anomalias','changepoints','episodios'])
    summary.to_csv(out/'resumo_particoes_2_02.csv',index=False)
    dump('status_2_02.json',dict(etapa='2.02',status='CONTAGENS_E_ESTRUTURA_OK' if ok else 'AUDITORIA_COM_FALHAS',fonte=str(source) if source else None,experimentos_lidos=len(rows),verificacoes_ok=sum(r['resultado']=='OK' for r in checks),verificacoes_falha=sum(r['resultado']=='FALHA' for r in checks),ocorrencias_qualidade=len(issues),dados_corrigidos=False,modelos_treinados=False,teste_usado_para_ajuste=False,aprovacao_professor='PENDENTE_CONFORME_2_01',proxima_etapa='2.03 - preparação temporal, após revisão das ocorrências' if ok else 'Corrigir divergências de auditoria antes de avançar',observacao='Intervalos acima da cadência modal são indícios de gaps, não uma política final de segmentação. Não há exportação de valores dos sensores.'))
    with zipfile.ZipFile(out/ZIP_NAME,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.suffix in {'.csv','.json'}: z.write(p,p.name)
    print('\nRESULTADO:', 'CONTAGENS_E_ESTRUTURA_OK' if ok else 'AUDITORIA_COM_FALHAS',flush=True)
    print('Pacote:',out/ZIP_NAME,flush=True)
    if not ok: raise SystemExit(1)

if __name__=='__main__': main()

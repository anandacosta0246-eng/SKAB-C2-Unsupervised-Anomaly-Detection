"""C2 SKAB V2: reproduce shared experiment folds; create metadata-only row indices.
No fitting, normalization, or reading test sensor values. Run with --root PATH.
"""
import argparse, datetime, hashlib, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

ZIP = 'Resultados_SKAB_2_04_Folds_Compartilhados.zip'
def sha(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1048576), b''): h.update(block)
    return h.hexdigest()
def dump(p,obj): p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=Path('/content/drive/MyDrive/Processamento_IA_Trabalho_C2')); args=ap.parse_args()
    root=args.root.resolve(); v2=root/'SKAB_V2_C2'; proto=v2/'00_protocolo_compartilhado_C1_C2'; temporal=v2/'02_preparacao_temporal'; base=v2/'03_validacao_cruzada'
    if not all(p.is_dir() and p.resolve()==p for p in (v2,proto,temporal,base)): raise ValueError('Estrutura V2 ausente ou insegura')
    out=base/('2_04_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')); out.mkdir(); indices=out/'indices'; indices.mkdir()
    checks=[]; summary=[]; family=[]; inventory=[]; sources={}; err=None
    def check(ok,msg):
        checks.append({'verificacao':msg,'resultado':'OK' if ok else 'FALHA'}); print(checks[-1]['resultado'],msg,flush=True)
        if not ok: raise ValueError(msg)
    def save_index(df,name):
        p=indices/name; df.to_csv(p,index=False); inventory.append({'arquivo':str(p.relative_to(out)),'linhas':len(df),'sha256':sha(p)})
    try:
        lock=json.loads((proto/'SKAB_V2_protocol_lock.json').read_text()); mp=proto/'SKAB_V2_B_split_manifest.csv'; cp=proto/'SKAB_V2_internal_cv_manifest.csv'; op=proto/'SKAB_V2_oof_experiment_manifest.csv'
        check(sha(mp)==lock['split_manifest_sha256'] and sha(cp)==lock['cv_manifest_sha256'],'Manifestos principais congelados')
        m=pd.read_csv(mp); cv=pd.read_csv(cp); oof=pd.read_csv(op)
        check(len(m)==34 and m.experiment.is_unique and m.groupby('split').size().to_dict()=={'test':7,'train':27},'Particao principal: 34 experimentos')
        train=m[m.split=='train'].set_index('experiment'); test=set(m[m.split=='test'].experiment); exps=set(train.index)
        check(len(cv)==81 and not cv.duplicated(['fold','experiment']).any() and set(cv.fold)=={1,2,3} and set(cv.cv_split)=={'train','validation'} and set(cv.experiment)==exps and set(cv.split)=={'train'},'Manifesto CV: 81 associacoes sem teste')
        fields=['family','n_samples','n_normal','n_anomaly','start_row','end_row_exclusive','changepoints']
        check(cv.set_index('experiment')[fields].eq(train.loc[cv.experiment,fields].set_axis(cv.experiment)).all().all(),'Metadados CV correspondem ao manifesto principal')
        val=cv[cv.cv_split=='validation']; check(len(val)==27 and val.experiment.is_unique and set(val.experiment)==exps,'Cada experimento valida exatamente uma vez')
        check(len(oof)==27 and oof.experiment.is_unique and set(zip(oof.experiment,oof.fold))==set(zip(val.experiment,val.fold)) and set(oof.cv_split)=={'validation'},'Manifesto OOF coincide com CV')
        stfiles=sorted(temporal.glob('2_03_*/status_2_03.json')); check(bool(stfiles),'Etapa 2.03 localizada'); stp=stfiles[-1]; st=json.loads(stp.read_text())
        check(st['status']=='PREPARACAO_TEMPORAL_OK' and st['verificacoes_falha']==0 and not st['teste_usado_para_ajuste'],'Preparacao temporal aprovada')
        run=stp.parent; inv=pd.read_csv(run/'inventario_dados_preparados_2_03.csv'); check(len(inv)==2 and inv.arquivo.is_unique,'Inventario temporal: 2 arquivos')
        paths={}
        for part,n in [('train',29466),('test',7935)]:
            rel=f'dados_preparados/dados_temporais_{part}_2_03.csv'; rec=inv[inv.arquivo==rel]; p=run/rel
            check(len(rec)==1 and int(rec.iloc[0].linhas)==n and p.is_file() and p.resolve()==p and sha(p)==rec.iloc[0].sha256,'Hash e inventario temporal '+part)
            paths[part]=p
        sources={'etapa_2_03':str(run),'train_csv':str(paths['train']),'test_csv':str(paths['test']),'train_sha256':sha(paths['train']),'test_sha256':sha(paths['test']),'split_sha256':sha(mp),'cv_sha256':sha(cp),'oof_sha256':sha(op)}
        cols=['experiment','family','split','row_id','datetime','anomaly','changepoint','segmento','segmento_normal_treino']
        # Only development metadata is parsed; test file is hashed, never loaded into a dataframe.
        df=pd.read_csv(paths['train'],usecols=cols); df['datetime']=pd.to_datetime(df.datetime,errors='raise'); df=df.sort_values(['experiment','row_id']).reset_index(drop=True)
        check(len(df)==29466 and not df.duplicated(['experiment','row_id']).any() and set(df.experiment)==exps and set(df.split)=={'train'},'Cobertura e identidade do desenvolvimento')
        check(df.anomaly.isin([0,1]).all() and df.changepoint.isin([0,1]).all() and df.segmento_normal_treino.notna().equals(df.anomaly.eq(0)) and df.datetime.notna().all(),'Elegibilidade normal e rotulos binarios')
        for exp,g in df.groupby('experiment',sort=False):
            r=train.loc[exp]; dt=g.datetime.diff().dt.total_seconds(); seg=dt.gt(2).cumsum(); normal=g.anomaly.eq(0); ns=(normal & (dt.gt(2)|~normal.shift(1,fill_value=False))).cumsum().sub(1).where(normal)
            check(np.array_equal(g.row_id.to_numpy(),np.arange(r.start_row,r.end_row_exclusive)) and len(g)==r.n_samples and normal.sum()==r.n_normal and g.anomaly.sum()==r.n_anomaly and g.changepoint.sum()==r.changepoints and set(g.family)=={r.family} and g.datetime.is_unique and g.datetime.is_monotonic_increasing and np.array_equal(seg.to_numpy(),g.segmento.to_numpy()) and np.array_equal(ns.fillna(-1).to_numpy(),g.segmento_normal_treino.fillna(-1).to_numpy()),'Contagens e segmentos: '+exp)
        df['historico_disponivel']=df.groupby(['experiment','segmento']).cumcount()+1
        df['historico_completo_60']=df.historico_disponivel.ge(60)
        # Indices are keys, not input features; no sensor values exported.
        keys=['experiment','row_id','datetime','family','segmento','segmento_normal_treino','historico_completo_60']
        all_oof=[]
        for fold in [1,2,3]:
            f=cv[cv.fold==fold]; tr=set(f[f.cv_split=='train'].experiment); va=set(f[f.cv_split=='validation'].experiment)
            check(len(tr)==18 and len(va)==9 and not tr&va and tr|va==exps and not (tr|va)&test,'Fold '+str(fold)+': grupos completos sem intersecao')
            trdf=df[df.experiment.isin(tr)]; vadf=df[df.experiment.isin(va)]; fit=trdf[trdf.anomaly.eq(0)]
            for role,sub in [('train',trdf),('validation',vadf)]:
                mr=f[f.cv_split==role]; check(len(sub)==mr.n_samples.sum() and sub.anomaly.eq(0).sum()==mr.n_normal.sum() and sub.anomaly.sum()==mr.n_anomaly.sum(),'Fold '+str(fold)+' contagens '+role)
                for fam,g in sub.groupby('family'):
                    family.append({'fold':fold,'cv_split':role,'family':fam,'experimentos':g.experiment.nunique(),'observacoes':len(g),'normais':int(g.anomaly.eq(0).sum()),'anomalias':int(g.anomaly.sum())})
            windows=int(sum(max(0,1+(len(g)-60)//10) for _,g in fit.groupby(['experiment','segmento_normal_treino'])))
            check(len(fit)>0 and fit.anomaly.eq(0).all() and windows>0,'Fold '+str(fold)+' ajuste somente normal')
            save_index(fit[keys].assign(fold=fold),f'fold_{fold}_ajuste_normal.csv')
            # labels stay in a separate evaluation index, never feature columns.
            save_index(vadf[keys].drop(columns='segmento_normal_treino').assign(fold=fold),f'fold_{fold}_validacao_integral.csv')
            ev=vadf[['experiment','row_id','anomaly','changepoint']].assign(fold=fold); save_index(ev,f'fold_{fold}_rotulos_validacao.csv'); all_oof.append(ev)
            summary.append({'fold':fold,'experimentos_treino':len(tr),'experimentos_validacao':len(va),'observacoes_treino':len(trdf),'normais_ajuste':len(fit),'anomalias_excluidas_ajuste':int(trdf.anomaly.sum()),'observacoes_validacao':len(vadf),'normais_validacao':int(vadf.anomaly.eq(0).sum()),'anomalias_validacao':int(vadf.anomaly.sum()),'janelas_normais_potenciais_60_stride10':windows,'validacao_historico_incompleto_60':int((~vadf.historico_completo_60).sum())})
        oo=pd.concat(all_oof,ignore_index=True).sort_values(['experiment','row_id']); check(len(oo)==len(df) and not oo.duplicated(['experiment','row_id']).any() and oo[['experiment','row_id','anomaly','changepoint']].reset_index(drop=True).equals(df[['experiment','row_id','anomaly','changepoint']]),'OOF integral: 29466 chaves unicas, rotulos preservados')
        save_index(oo,'oof_rotulos_2_04.csv'); save_index(df.loc[df.anomaly.eq(0),keys],'ajuste_final_normal_2_04.csv')
        check(sha(mp)==sources['split_sha256'] and sha(cp)==sources['cv_sha256'] and sha(op)==sources['oof_sha256'] and sha(paths['train'])==sources['train_sha256'] and sha(paths['test'])==sources['test_sha256'],'Arquivos de entrada preservados')
        status='FOLDS_COMPARTILHADOS_OK'
    except Exception as e:
        err=str(e); status='FOLDS_COM_FALHAS'; print('FALHA:',err,flush=True)
        if not checks or checks[-1]['resultado']!='FALHA': checks.append({'verificacao':err,'resultado':'FALHA'})
    for name,rows in [('auditoria',checks),('resumo_folds',summary),('resumo_familias',family),('inventario_indices',inventory)]: pd.DataFrame(rows).to_csv(out/f'{name}_2_04.csv',index=False)
    dump(out/'fontes_2_04.json',sources)
    dump(out/'politica_2_04.json',{'folds':'manifesto compartilhado, sem sorteio','ajuste':'apenas normais do treino de cada fold','validacao':'integral, rotulos separados; selecao por rotulos ainda nao definida','teste':'somente hash; fora dos folds e do ajuste','normalizacao':False,'janelas_construidas':False,'indices':'chaves experiment,row_id; metadados e rotulos nao sao atributos','aprovacao_professor':'PENDENTE_CONFORME_2_01'})
    dump(out/'status_2_04.json',{'etapa':'2.04','status':status,'erro':err,'verificacoes_ok':sum(c['resultado']=='OK' for c in checks),'verificacoes_falha':sum(c['resultado']=='FALHA' for c in checks),'modelos_treinados':False,'normalizacao_executada':False,'teste_usado_para_ajuste':False,'diretorio_indices':str(indices),'proxima_etapa':'2.05 - normalizacao e janelas' if not err else 'Revisar falhas'})
    with zipfile.ZipFile(out/ZIP,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file() and p.suffix in {'.csv','.json'}: z.write(p,p.name)
    print('RESULTADO:',status,flush=True); print('Pacote:',out/ZIP,flush=True)
    if err: raise SystemExit(1)
if __name__=='__main__': main()

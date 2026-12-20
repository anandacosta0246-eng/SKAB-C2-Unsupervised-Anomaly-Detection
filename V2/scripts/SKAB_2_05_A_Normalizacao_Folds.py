"""SKAB C2 V2, etapa 2.05.A. Normalizacao independente dos tres folds.
Uso: python SKAB_2_05_A_Normalizacao_Folds.py --root /caminho/Processamento_IA_Trabalho_C2
Nao le os valores dos sensores de teste, nao cria janelas e nao treina detectores.
"""
import argparse, datetime, hashlib, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler
import joblib

SENSORS=['Accelerometer1RMS','Accelerometer2RMS','Current','Pressure','Temperature','Thermocouple','Voltage','Volume Flow RateRMS']
KEYS=['experiment','row_id']
ZIP='Resultados_SKAB_2_05_A_Normalizacao_Folds.zip'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def dump(p,obj): p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=Path('/content/drive/MyDrive/Processamento_IA_Trabalho_C2')); args=ap.parse_args()
    v2=args.root.resolve()/'SKAB_V2_C2'; base=v2/'04_normalizacao_e_janelas'; cvbase=v2/'03_validacao_cruzada'; proto=v2/'00_protocolo_compartilhado_C1_C2'; temporal=v2/'02_preparacao_temporal'
    if not all(p.is_dir() and p.resolve()==p for p in (v2,base,cvbase,proto,temporal)): raise ValueError('Estrutura V2 ausente ou insegura')
    out=base/('2_05_A_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')); out.mkdir(); data=out/'dados_normalizados'; data.mkdir()
    checks=[]; stats=[]; summary=[]; inventory=[]; sources={}; inputs={}; err=None
    def check(ok,msg):
        checks.append({'verificacao':msg,'resultado':'OK' if ok else 'FALHA'}); print(checks[-1]['resultado'],msg,flush=True)
        if not ok: raise ValueError(msg)
    def pin(p,expected=None):
        check(p.is_file() and p.resolve()==p and p.is_relative_to(v2),'Arquivo localizado: '+p.name)
        h=sha(p); check(expected is None or h==expected,'Integridade: '+p.name); inputs[p]=h; return h
    def record(p,rows=None): inventory.append({'arquivo':str(p.relative_to(out)),'linhas':rows,'sha256':sha(p)})
    try:
        stfiles=sorted(cvbase.glob('2_04_*/status_2_04.json')); check(bool(stfiles),'Etapa 2.04 localizada'); sp=stfiles[-1]; run=sp.parent; pin(sp); st=json.loads(sp.read_text())
        check(st['status']=='FOLDS_COMPARTILHADOS_OK' and st['verificacoes_falha']==0 and not st['teste_usado_para_ajuste'],'Etapa 2.04 aprovada')
        fp=run/'fontes_2_04.json'; ip=run/'inventario_indices_2_04.csv'; rp=run/'resumo_folds_2_04.csv'; pp=run/'politica_2_04.json'
        for p in (fp,ip,rp,pp): pin(p)
        src=json.loads(fp.read_text()); inv=pd.read_csv(ip); foldsum=pd.read_csv(rp).set_index('fold')
        check(len(inv)==11 and inv.arquivo.is_unique and set(foldsum.index)=={1,2,3},'Inventario e resumo dos folds completos')
        lockp=proto/'SKAB_V2_protocol_lock.json'; pin(lockp); lock=json.loads(lockp.read_text()); mp=proto/'SKAB_V2_B_split_manifest.csv'; cp=proto/'SKAB_V2_internal_cv_manifest.csv'; op=proto/'SKAB_V2_oof_experiment_manifest.csv'
        check(src['split_sha256']==lock['split_manifest_sha256'] and src['cv_sha256']==lock['cv_manifest_sha256'],'Hashes do protocolo congelado conferidos')
        for p,k in [(mp,'split_sha256'),(cp,'cv_sha256'),(op,'oof_sha256')]: pin(p,src[k])
        m=pd.read_csv(mp); cv=pd.read_csv(cp); train=m[m.split=='train']; test=set(m[m.split=='test'].experiment); exps=set(train.experiment)
        check(len(m)==34 and m.experiment.is_unique and len(exps)==27 and len(test)==7 and not exps&test,'Particao principal sem intersecao')
        check(len(cv)==81 and not cv.duplicated(['fold','experiment']).any() and set(cv.fold)=={1,2,3} and set(cv.experiment)==exps and set(cv.cv_split)=={'train','validation'},'CV compartilhada intacta')
        tdir=Path(src['etapa_2_03']); trp=Path(src['train_csv']); tep=Path(src['test_csv'])
        check(tdir.parent==temporal and trp==tdir/'dados_preparados/dados_temporais_train_2_03.csv' and tep==tdir/'dados_preparados/dados_temporais_test_2_03.csv','Origem temporal vinculada a etapa 2.04')
        pin(trp,src['train_sha256']); pin(tep,src['test_sha256']) # somente hash do teste; nunca parsear
        sources={'etapa_2_04':str(run),'etapa_2_03':str(tdir),'train_csv':str(trp),'train_sha256':src['train_sha256'],'test_sha256':src['test_sha256'],'split_sha256':src['split_sha256'],'cv_sha256':src['cv_sha256'],'oof_sha256':src['oof_sha256'],'indices_2_04':str(run/'indices'),'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__}
        cols=KEYS+['datetime','family','split','anomaly','changepoint','segmento','segmento_normal_treino']+SENSORS
        df=pd.read_csv(trp,usecols=cols).sort_values(KEYS).reset_index(drop=True); df['datetime']=pd.to_datetime(df.datetime,errors='raise')
        check(len(df)==29466 and not df.duplicated(KEYS).any() and set(df.experiment)==exps and set(df.split)=={'train'} and df.anomaly.isin([0,1]).all() and df.changepoint.isin([0,1]).all() and df.anomaly.eq(0).sum()==19163,'Desenvolvimento integral e rotulos binarios')
        check(np.isfinite(df[SENSORS].to_numpy(dtype=float)).all() and df.segmento_normal_treino.notna().equals(df.anomaly.eq(0)),'Sensores finitos e elegibilidade normal')
        for r in train.itertuples(index=False):
            g=df[df.experiment==r.experiment]; dt=g.datetime.diff().dt.total_seconds(); seg=dt.gt(2).cumsum(); normal=g.anomaly.eq(0); ns=(normal & (dt.gt(2)|~normal.shift(1,fill_value=False))).cumsum().sub(1).where(normal)
            check(np.array_equal(g.row_id.to_numpy(),np.arange(r.start_row,r.end_row_exclusive)) and len(g)==r.n_samples and normal.sum()==r.n_normal and g.anomaly.sum()==r.n_anomaly and g.changepoint.sum()==r.changepoints and g.datetime.is_unique and g.datetime.is_monotonic_increasing and np.array_equal(seg.to_numpy(),g.segmento.to_numpy()) and np.array_equal(ns.fillna(-1).to_numpy(),g.segmento_normal_treino.fillna(-1).to_numpy()),'Identidade temporal: '+r.experiment)
        df['historico_completo_60']=df.groupby(['experiment','segmento']).cumcount().ge(59)
        all_oof=[]
        def getindex(name):
            rel='indices/'+name; rec=inv[inv.arquivo==rel]; check(len(rec)==1,'Indice listado: '+name); p=run/rel; pin(p,rec.iloc[0].sha256); d=pd.read_csv(p); check(len(d)==int(rec.iloc[0].linhas) and not d.duplicated(KEYS).any(),'Chaves unicas: '+name); return d.sort_values(KEYS).reset_index(drop=True)
        def match(idx,expected,fields,msg):
            a=idx[fields].copy(); b=expected[fields].copy().reset_index(drop=True)
            if 'datetime' in fields: a['datetime']=pd.to_datetime(a.datetime,errors='raise')
            check(a.equals(b) or (len(a)==len(b) and all(a[c].astype(str).equals(b[c].astype(str)) for c in fields)),msg)
        for f in [1,2,3]:
            fc=cv[cv.fold==f]; tr=set(fc[fc.cv_split=='train'].experiment); va=set(fc[fc.cv_split=='validation'].experiment)
            check(len(tr)==18 and len(va)==9 and not tr&va and tr|va==exps and not (tr|va)&test,f'Fold {f}: separacao por experimentos')
            fit=df[df.experiment.isin(tr)&df.anomaly.eq(0)].reset_index(drop=True); val=df[df.experiment.isin(va)].reset_index(drop=True); sm=foldsum.loc[f]
            check(len(fit)==int(sm.normais_ajuste) and len(val)==int(sm.observacoes_validacao) and fit.anomaly.eq(0).all() and val.anomaly.eq(0).sum()==int(sm.normais_validacao),f'Fold {f}: contagens e treino normal')
            it=getindex(f'fold_{f}_ajuste_normal.csv'); iv=getindex(f'fold_{f}_validacao_integral.csv'); il=getindex(f'fold_{f}_rotulos_validacao.csv')
            meta=KEYS+['datetime','family','segmento','historico_completo_60']; match(it,fit,meta+['segmento_normal_treino'],f'Fold {f}: indice de ajuste coincide'); match(iv,val,meta,f'Fold {f}: indice de validacao coincide'); match(il,val,KEYS+['anomaly','changepoint'],f'Fold {f}: rotulos conferidos separadamente')
            check(all(set(i.fold)=={f} for i in (it,iv,il)),f'Fold {f}: identificacao do fold')
            scaler=StandardScaler(); x=fit[SENSORS]; y=val[SENSORS]; a=scaler.fit_transform(x); b=scaler.transform(y)
            check(scaler.n_features_in_==8 and int(scaler.n_samples_seen_)==len(fit) and list(scaler.feature_names_in_)==SENSORS and np.isfinite(a).all() and np.isfinite(b).all(),f'Fold {f}: scaler ajustado somente com normais')
            constant=scaler.var_==0; sd=a.std(axis=0,ddof=0); means=a.mean(axis=0)
            check(np.allclose(means,0,atol=1e-8,rtol=0) and np.allclose(sd[~constant],1,atol=1e-8,rtol=0) and np.allclose(sd[constant],0,atol=1e-8,rtol=0),f'Fold {f}: media zero e desvio unitario (exceto constantes)')
            check(np.allclose(scaler.inverse_transform(a),x.to_numpy(),rtol=1e-10,atol=1e-10) and np.allclose(scaler.inverse_transform(b),y.to_numpy(),rtol=1e-10,atol=1e-10),f'Fold {f}: transformacao reversivel')
            folder=data/f'fold_{f}'; folder.mkdir()
            p=folder/'standard_scaler.joblib'; joblib.dump(scaler,p); record(p)
            reloaded=joblib.load(p); check(np.array_equal(reloaded.transform(y),b),f'Fold {f}: scaler serializado reproduz transformacao')
            p=folder/'parametros_scaler.json'; dump(p,{'fold':f,'sensores':SENSORS,'media':scaler.mean_.tolist(),'variancia':scaler.var_.tolist(),'escala':scaler.scale_.tolist(),'n_amostras_ajuste':len(fit),'experimentos_ajuste':sorted(tr),'sklearn':sklearn.__version__}); record(p)
            for role,sub,z in [('ajuste_normal',fit,a),('validacao_integral',val,b)]:
                keys=meta+(['segmento_normal_treino'] if role=='ajuste_normal' else []); frame=pd.concat([sub[keys].reset_index(drop=True),pd.DataFrame(z,columns=SENSORS)],axis=1)
                p=folder/f'{role}_normalizado.csv'; frame.to_csv(p,index=False); record(p,len(frame)); check(len(frame)==len(sub) and not frame.duplicated(KEYS).any() and not {'anomaly','changepoint','split'}.intersection(frame.columns),f'Fold {f}: {role} sem rotulos nos atributos')
            for j,s in enumerate(SENSORS): stats.append({'fold':f,'sensor':s,'media_original_ajuste':float(scaler.mean_[j]),'desvio_original_ajuste':float(np.sqrt(scaler.var_[j])),'escala_aplicada':float(scaler.scale_[j]),'media_normalizada_ajuste':float(means[j]),'desvio_normalizado_ajuste':float(sd[j]),'media_normalizada_validacao':float(b[:,j].mean()),'desvio_normalizado_validacao':float(b[:,j].std()),'min_normalizado_validacao':float(b[:,j].min()),'max_normalizado_validacao':float(b[:,j].max()),'sensor_constante_ajuste':bool(constant[j])})
            summary.append({'fold':f,'experimentos_ajuste':len(tr),'experimentos_validacao':len(va),'observacoes_ajuste_normal':len(fit),'observacoes_validacao':len(val),'sensores':8,'sensores_constantes':int(constant.sum()),'historico_incompleto_validacao':int((~val.historico_completo_60).sum()),'janelas_normais_potenciais_60_stride10':int(sm.janelas_normais_potenciais_60_stride10)})
            all_oof.append(val[KEYS+['anomaly','changepoint']].assign(fold=f))
        oo=pd.concat(all_oof,ignore_index=True).sort_values(KEYS).reset_index(drop=True); check(len(oo)==29466 and not oo.duplicated(KEYS).any(),'OOF integral sem repeticao'); match(getindex('oof_rotulos_2_04.csv'),oo,KEYS+['anomaly','changepoint','fold'],'OOF coincide com indices originais')
        match(getindex('ajuste_final_normal_2_04.csv'),df[df.anomaly.eq(0)].reset_index(drop=True),KEYS,'Indice de ajuste final preservado; nao usado para fit nesta etapa')
        check(all(sha(p)==h for p,h in inputs.items()),'Arquivos de entrada preservados')
        status='NORMALIZACAO_FOLDS_OK'
    except Exception as exc:
        err=str(exc); status='NORMALIZACAO_FOLDS_COM_FALHAS'; print('FALHA:',err,flush=True)
        if not checks or checks[-1]['resultado']!='FALHA': checks.append({'verificacao':err,'resultado':'FALHA'})
    for name,rows in [('auditoria',checks),('estatisticas_sensores',stats),('resumo_folds',summary),('inventario_normalizados',inventory)]: pd.DataFrame(rows).to_csv(out/f'{name}_2_05_A.csv',index=False)
    dump(out/'fontes_2_05_A.json',sources)
    dump(out/'politica_2_05_A.json',{'scaler':'StandardScaler, ddof=0','ajuste':'somente observacoes normais dos 18 experimentos de treino de cada fold','validacao':'transform sem fit; cobertura integral','atributos':SENSORS,'metadados':'experiment, row_id, datetime, family, segmento, historico_completo_60 e segmento_normal_treino (somente ajuste)','rotulos':'permanecem separados nos indices 2.04','teste':'somente hash, nenhum valor de sensor lido','scaler_final':'adiado ate selecao de configuracoes','janelas_construidas':False,'detectores_treinados':False,'aprovacao_professor':'PENDENTE_CONFORME_2_01'})
    dump(out/'status_2_05_A.json',{'etapa':'2.05.A','status':status,'erro':err,'verificacoes_ok':sum(c['resultado']=='OK' for c in checks),'verificacoes_falha':sum(c['resultado']=='FALHA' for c in checks),'folds_normalizados':len(summary),'teste_usado_para_ajuste':False,'modelos_treinados':False,'janelas_construidas':False,'diretorio_normalizados':str(data),'proxima_etapa':'2.05.B - janelas por fold' if not err else 'Revisar falhas'})
    with zipfile.ZipFile(out/ZIP,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file() and p.suffix in {'.csv','.json'}: z.write(p,p.name)
    print('RESULTADO:',status,flush=True); print('Pacote:',out/ZIP,flush=True)
    if err: raise SystemExit(1)
if __name__=='__main__': main()

"""SKAB C2 V2 - etapa 2.05.B. Janelas causais por fold; nenhum detector treinado.
Uso: python SKAB_2_05_B_Janelas_Folds.py --root /caminho/Processamento_IA_Trabalho_C2
"""
import argparse, datetime, hashlib, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

SENSORS=['Accelerometer1RMS','Accelerometer2RMS','Current','Pressure','Temperature','Thermocouple','Voltage','Volume Flow RateRMS']
KEY=['experiment','row_id']
META=KEY+['datetime','family','segmento','historico_completo_60']
W=60; STRIDE=10
ZIP='Resultados_SKAB_2_05_B_Janelas_Folds.zip'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def dump(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def load(p): return json.loads(p.read_text(encoding='utf-8'))
def sorted_df(d): return d.sort_values(KEY).reset_index(drop=True)
def read_csv(p):
    d=sorted_df(pd.read_csv(p));
    if 'datetime' in d: d['datetime']=pd.to_datetime(d.datetime,errors='raise')
    return d

def build_train(d):
    xs=[]; rows=[]; ids=[]
    for (e,s,n),g in d.groupby(['experiment','segmento','segmento_normal_treino'],sort=False):
        v=g[SENSORS].to_numpy(np.float32); ri=g.row_id.to_numpy(np.int64); dt=g.datetime.to_numpy()
        for a in range(0,len(g)-W+1,STRIDE):
            b=a+W-1; xs.append(v[a:b+1]); ids.append(ri[a:b+1]); rows.append({'experiment':e,'row_id':int(ri[b]),'row_id_inicio':int(ri[a]),'datetime_inicio':str(dt[a]),'datetime':str(dt[b]),'family':g.family.iloc[b],'segmento':int(s),'segmento_normal_treino':int(n),'historico_completo_60':True,'linhas_reais':W,'linhas_preenchidas':0,'duracao_historico_s':float((dt[b]-dt[a])/np.timedelta64(1,'s'))})
    return np.asarray(xs,dtype=np.float32).reshape(-1,W,len(SENSORS)),pd.DataFrame(rows),np.asarray(ids,dtype=np.int64).reshape(-1,W)

def build_val(d):
    xs=[]; rows=[]; ids=[]
    for (e,s),g in d.groupby(['experiment','segmento'],sort=False):
        v=g[SENSORS].to_numpy(np.float32); ri=g.row_id.to_numpy(np.int64); dt=g.datetime.to_numpy()
        for b in range(len(g)):
            a=max(0,b-W+1); k=W-(b-a+1); idx=np.r_[np.zeros(k,dtype=int),np.arange(a,b+1)]; xs.append(v[idx]); ids.append(ri[idx]); rows.append({'experiment':e,'row_id':int(ri[b]),'row_id_inicio':int(ri[a]),'datetime_inicio':str(dt[a]),'datetime':str(dt[b]),'family':g.family.iloc[b],'segmento':int(s),'historico_completo_60':k==0,'linhas_reais':W-k,'linhas_preenchidas':k,'duracao_historico_s':float((dt[b]-dt[a])/np.timedelta64(1,'s'))})
    return np.asarray(xs,dtype=np.float32).reshape(-1,W,len(SENSORS)),pd.DataFrame(rows),np.asarray(ids,dtype=np.int64).reshape(-1,W)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=Path('/content/drive/MyDrive/Processamento_IA_Trabalho_C2')); ap.add_argument('--run-a',type=str,default=None,help='nome exato da execucao 2_05_A_... (opcional)'); args=ap.parse_args()
    v2=args.root.resolve()/'SKAB_V2_C2'; base=v2/'04_normalizacao_e_janelas'; proto=v2/'00_protocolo_compartilhado_C1_C2'; cvbase=v2/'03_validacao_cruzada'
    if not all(p.is_dir() and p.resolve()==p for p in (v2,base,proto,cvbase)): raise ValueError('Estrutura V2 ausente ou insegura')
    out=base/('2_05_B_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')); out.mkdir(); data=out/'janelas'; data.mkdir()
    checks=[]; summary=[]; inventory=[]; diagnostics=[]; sources={}; pins={}; err=None
    def check(ok,msg):
        checks.append({'verificacao':msg,'resultado':'OK' if ok else 'FALHA'}); print(checks[-1]['resultado'],msg,flush=True)
        if not ok: raise ValueError(msg)
    def pin(p,expected=None):
        check(p.is_file() and p.resolve()==p and p.is_relative_to(v2),'Arquivo localizado: '+p.name); h=sha(p); check(expected is None or h==expected,'Integridade: '+p.name); pins[p]=h; return p
    def record(p,n,shape=None): inventory.append({'arquivo':str(p.relative_to(out)),'linhas_ou_janelas':n,'shape_X':str(shape) if shape is not None else '', 'sha256':sha(p)})
    def indexed(folder,inv,rel):
        r=inv[inv.arquivo==rel]; check(len(r)==1,'Inventario unico: '+rel); return pin(folder/rel,r.iloc[0].sha256)
    def compare(a,b,cols,msg):
        check(len(a)==len(b) and all(a[c].reset_index(drop=True).equals(b[c].reset_index(drop=True)) or a[c].astype(str).reset_index(drop=True).equals(b[c].astype(str).reset_index(drop=True)) for c in cols),msg)
    def check_groups(d,cols,role):
        ok=True
        for _,g in d.groupby(cols,sort=False):
            dt=g.datetime.diff().dt.total_seconds().dropna(); ok=ok and g.row_id.diff().dropna().eq(1).all() and dt.gt(0).all() and dt.le(2).all()
        check(ok,role+': grupos consecutivos sem gaps > 2 s')
    try:
        choices=sorted(base.glob('2_05_A_*/status_2_05_A.json')) if not args.run_a else [base/args.run_a/'status_2_05_A.json']; check(bool(choices),'Etapa 2.05.A localizada'); sp=choices[-1]; pin(sp); a=sp.parent; st=load(sp)
        check(a.parent==base and a.name.startswith('2_05_A_') and st['status']=='NORMALIZACAO_FOLDS_OK' and st['verificacoes_falha']==0 and st['folds_normalizados']==3 and not st['teste_usado_para_ajuste'],'Normalizacao aprovada')
        src=load(pin(a/'fontes_2_05_A.json')); pol=load(pin(a/'politica_2_05_A.json')); inv=pd.read_csv(pin(a/'inventario_normalizados_2_05_A.csv')); sums=pd.read_csv(pin(a/'resumo_folds_2_05_A.csv')).set_index('fold')
        check(pol['atributos']==SENSORS and not pol['janelas_construidas'] and not pol['detectores_treinados'] and len(inv)==12 and inv.arquivo.is_unique and set(sums.index)=={1,2,3},'Politica e inventario da normalizacao')
        lock=load(pin(proto/'SKAB_V2_protocol_lock.json')); check(lock['split_manifest_sha256']==src['split_sha256'] and lock['cv_manifest_sha256']==src['cv_sha256'],'Protocolo congelado coincide')
        m=pd.read_csv(pin(proto/'SKAB_V2_B_split_manifest.csv',src['split_sha256'])); cv=pd.read_csv(pin(proto/'SKAB_V2_internal_cv_manifest.csv',src['cv_sha256'])); pin(proto/'SKAB_V2_oof_experiment_manifest.csv',src['oof_sha256'])
        dev=set(m[m.split=='train'].experiment); test=set(m[m.split=='test'].experiment); check(len(dev)==27 and len(test)==7 and not dev&test and len(cv)==81 and not cv.duplicated(['fold','experiment']).any(),'Particionamento compartilhado intacto')
        c=Path(src['etapa_2_04']); check(c.parent==cvbase and Path(src['indices_2_04'])==c/'indices','Origem dos indices vinculada a normalizacao'); cs=load(pin(c/'status_2_04.json')); check(cs['status']=='FOLDS_COMPARTILHADOS_OK' and cs['verificacoes_falha']==0,'Indices aprovados'); ci=pd.read_csv(pin(c/'inventario_indices_2_04.csv'))
        # Desenvolvimento bruto somente para verificar normalidade e identidade; teste nao e lido.
        raw=read_csv(pin(Path(src['train_csv']),src['train_sha256'])); check(len(raw)==29466 and not raw.duplicated(KEY).any() and set(raw.experiment)==dev and set(raw.split)=={'train'} and raw.anomaly.isin([0,1]).all() and raw.anomaly.eq(0).sum()==19163,'Desenvolvimento bruto confirmado')
        raw['historico_completo_60']=raw.groupby(['experiment','segmento']).cumcount().ge(W-1)
        check(all(g.datetime.is_monotonic_increasing and g.datetime.is_unique and np.array_equal(g.datetime.diff().dt.total_seconds().gt(2).cumsum().to_numpy(),g.segmento.to_numpy()) for _,g in raw.groupby('experiment')),'Segmentacao de desenvolvimento exclusivamente temporal')
        sources={'etapa_2_05_A':str(a),'etapa_2_04':str(c),'train_csv':src['train_csv'],'train_sha256':src['train_sha256'],'split_sha256':src['split_sha256'],'cv_sha256':src['cv_sha256'],'oof_sha256':src['oof_sha256'],'numpy':np.__version__,'pandas':pd.__version__}
        oofs=[]
        for f in (1,2,3):
            fc=cv[cv.fold==f]; te=set(fc[fc.cv_split=='train'].experiment); ve=set(fc[fc.cv_split=='validation'].experiment); check(len(te)==18 and len(ve)==9 and te|ve==dev and not te&ve and not (te|ve)&test,f'Fold {f}: experimentos separados')
            folder=f'dados_normalizados/fold_{f}/'; pa=indexed(a,inv,folder+'ajuste_normal_normalizado.csv'); pv=indexed(a,inv,folder+'validacao_integral_normalizado.csv'); indexed(a,inv,folder+'standard_scaler.joblib'); par=load(indexed(a,inv,folder+'parametros_scaler.json'))
            fit=read_csv(pa); val=read_csv(pv); sm=sums.loc[f]
            check(len(fit)==int(sm.observacoes_ajuste_normal) and len(val)==int(sm.observacoes_validacao) and not fit.duplicated(KEY).any() and not val.duplicated(KEY).any() and set(fit.experiment)==te and set(val.experiment)==ve,f'Fold {f}: contagens e chaves')
            for d,role,cols in [(fit,'ajuste',META+['segmento_normal_treino']),(val,'validacao',META)]:
                check(set(d.columns)==set(cols+SENSORS) and np.isfinite(d[SENSORS].to_numpy(float)).all(),f'Fold {f}: {role} oito sensores finitos, sem rotulos')
            rf=raw[raw.experiment.isin(te)&raw.anomaly.eq(0)].reset_index(drop=True); rv=raw[raw.experiment.isin(ve)].reset_index(drop=True)
            compare(fit,rf,META+['segmento_normal_treino'],f'Fold {f}: treino normal coincide com origem'); compare(val,rv,META,f'Fold {f}: validacao coincide com origem')
            check(par['sensores']==SENSORS and set(par['experimentos_ajuste'])==te and par['n_amostras_ajuste']==len(fit),f'Fold {f}: parametros do scaler corretos')
            mu=np.asarray(par['media']); sc=np.asarray(par['escala']); check(np.isfinite(mu).all() and np.isfinite(sc).all() and (sc>0).all(),f'Fold {f}: escalas validas')
            check(np.allclose((rf[SENSORS].to_numpy()-mu)/sc,fit[SENSORS].to_numpy(),atol=1e-10,rtol=1e-10) and np.allclose((rv[SENSORS].to_numpy()-mu)/sc,val[SENSORS].to_numpy(),atol=1e-10,rtol=1e-10),f'Fold {f}: transformacoes reproduzidas sem novo fit')
            fi=read_csv(indexed(c,ci,f'indices/fold_{f}_ajuste_normal.csv')); vi=read_csv(indexed(c,ci,f'indices/fold_{f}_validacao_integral.csv')); lab=read_csv(indexed(c,ci,f'indices/fold_{f}_rotulos_validacao.csv'))
            compare(fit,fi,META+['segmento_normal_treino'],f'Fold {f}: indice treino'); compare(val,vi,META,f'Fold {f}: indice validacao'); compare(lab,rv,KEY+['anomaly','changepoint'],f'Fold {f}: rotulos separados alinhados'); check(set(lab.fold)=={f},f'Fold {f}: identificacao rotulos')
            check_groups(fit,['experiment','segmento','segmento_normal_treino'],f'Fold {f} treino'); check_groups(val,['experiment','segmento'],f'Fold {f} validacao')
            xt,mt,it=build_train(fit); xv,mv,iv=build_val(val)
            check(xt.shape==(int(sm.janelas_normais_potenciais_60_stride10),W,8) and xv.shape==(len(val),W,8) and np.isfinite(xt).all() and np.isfinite(xv).all(),f'Fold {f}: dimensoes e finitude')
            compare(mv,val,KEY,f'Fold {f}: uma janela por observacao de validacao'); check(not mt.duplicated(KEY).any() and not mv.duplicated(KEY).any() and np.array_equal(mv.historico_completo_60,val.historico_completo_60) and int((~mv.historico_completo_60).sum())==int(sm.historico_incompleto_validacao),f'Fold {f}: cobertura e historico')
            for X,M,I,D,role in [(xt,mt,it,fit,'treino'),(xv,mv,iv,val,'validacao')]:
                lookup=D.set_index(KEY); good=True
                for e,idx in M.groupby('experiment',sort=False).groups.items():
                    pos=np.asarray(idx); ids=I[pos]; rr=lookup.loc[e]; flat=ids.ravel(); x=rr.loc[flat,SENSORS].to_numpy(np.float32).reshape(-1,W,8); seg=rr.loc[flat,'segmento'].to_numpy().reshape(-1,W)
                    good=good and np.array_equal(x,X[pos]) and np.all(seg==seg[:,-1:]) and np.array_equal(ids[:,-1],M.iloc[pos].row_id.to_numpy()) and np.all(ids<=ids[:,-1:])
                    if role=='treino':
                        ns=rr.loc[flat,'segmento_normal_treino'].to_numpy().reshape(-1,W); good=good and np.all(ns==ns[:,-1:]) and np.all(np.diff(ids,axis=1)==1) and np.all(M.iloc[pos].linhas_preenchidas==0)
                    else:
                        pad=M.iloc[pos].linhas_preenchidas.to_numpy(); expected=np.maximum(np.arange(W)[None,:]-pad[:,None],0)+M.iloc[pos].row_id_inicio.to_numpy()[:,None]; good=good and np.array_equal(ids,expected)
                check(good,f'Fold {f}: todas as janelas {role} conferidas contra a origem, sem futuro ou cruzamento de segmentos')
            check(np.array_equal(xv[:,-1,:],val[SENSORS].to_numpy(np.float32)),f'Fold {f}: ultima medicao igual a observacao avaliada')
            fo=data/f'fold_{f}'; fo.mkdir()
            for role,X,M,I in [('treino',xt,mt,it),('validacao_integral',xv,mv,iv)]:
                p=fo/f'janelas_{role}.npz'; np.savez_compressed(p,X=X,sensores=np.array(SENSORS,dtype=str),experimentos=M.experiment.to_numpy(dtype=str),row_id=M.row_id.to_numpy(np.int64),inicio=M.row_id_inicio.to_numpy(np.int64),fim=M.row_id.to_numpy(np.int64),row_ids_origem=I,historico_completo=M.historico_completo_60.to_numpy(bool),linhas_preenchidas=M.linhas_preenchidas.to_numpy(np.int64)); record(p,len(M),X.shape)
                with np.load(p,allow_pickle=False) as z: check(np.array_equal(z['X'],X) and np.array_equal(z['row_ids_origem'],I) and np.array_equal(z['row_id'],M.row_id),f'Fold {f}: NPZ {role} reproduzivel')
                p=fo/f'indice_janelas_{role}.csv'; M.assign(fold=f).to_csv(p,index=False); record(p,len(M))
                for e,g in M.groupby('experiment'):
                    diagnostics.append({'fold':f,'role':role,'experiment':e,'family':g.family.iloc[0],'janelas':len(g),'historico_completo':int(g.historico_completo_60.sum()),'historico_incompleto':int((~g.historico_completo_60).sum()),'duracao_min_s':float(g.duracao_historico_s.min()),'duracao_max_s':float(g.duracao_historico_s.max())})
            p=fo/'rotulos_validacao.csv'; lab.to_csv(p,index=False); record(p,len(lab)); oofs.append(mv[KEY].assign(fold=f))
            summary.append({'fold':f,'janelas_treino':len(mt),'janelas_validacao':len(mv),'validacao_historico_completo':int(mv.historico_completo_60.sum()),'validacao_historico_incompleto':int((~mv.historico_completo_60).sum()),'normais_validacao':int(lab.anomaly.eq(0).sum()),'anomalias_validacao':int(lab.anomaly.eq(1).sum()),'cobertura_validacao_pct':100.0,'tamanho_janela':W,'sensores':8,'stride_treino':STRIDE,'stride_validacao':1})
        oo=sorted_df(pd.concat(oofs,ignore_index=True)); oi=read_csv(indexed(c,ci,'indices/oof_rotulos_2_04.csv')); check(len(oo)==29466 and not oo.duplicated(KEY).any(),'OOF 100% sem duplicacao'); compare(oo,oi,KEY+['fold'],'OOF coincide com indices compartilhados'); check(all(sha(p)==h for p,h in pins.items()),'Todos os arquivos de entrada preservados'); status='JANELAS_FOLDS_OK'
    except Exception as e:
        err=str(e); status='JANELAS_FOLDS_COM_FALHAS'; print('FALHA:',err,flush=True)
        if not checks or checks[-1]['resultado']!='FALHA': checks.append({'verificacao':err,'resultado':'FALHA'})
    for name,rows in [('auditoria',checks),('resumo_folds',summary),('diagnostico_experimentos',diagnostics),('inventario_janelas',inventory)]: pd.DataFrame(rows).to_csv(out/f'{name}_2_05_B.csv',index=False)
    dump(out/'fontes_2_05_B.json',sources); dump(out/'politica_2_05_B.json',{'janela':W,'stride_treino':STRIDE,'stride_validacao':1,'atributos':SENSORS,'dtype':'float32','treino':'somente segmentos normais completos','validacao':'segmentos exclusivamente temporais; janela termina na observacao avaliada','padding':'repetir primeira medicao do segmento a esquerda; somente validacao','rotulos':'CSV separado, nao usados para formar janelas de validacao','teste':'nao lido nesta etapa','scaler_final':'adiado','aprovacao_professor':'PENDENTE_CONFORME_2_01'})
    dump(out/'status_2_05_B.json',{'etapa':'2.05.B','status':status,'erro':err,'verificacoes_ok':sum(c['resultado']=='OK' for c in checks),'verificacoes_falha':sum(c['resultado']=='FALHA' for c in checks),'folds_concluidos':len(summary),'teste_usado_para_ajuste':False,'modelos_treinados':False,'diretorio_janelas':str(data),'proxima_etapa':'2.06 - Isolation Forest' if not err else 'Revisar falhas'})
    with zipfile.ZipFile(out/ZIP,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file() and p.suffix in {'.csv','.json'}: z.write(p,p.name)
    print('RESULTADO:',status,flush=True); print('Pacote:',out/ZIP,flush=True)
    if err: raise SystemExit(1)
if __name__=='__main__': main()

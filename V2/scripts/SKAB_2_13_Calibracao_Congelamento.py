"""SKAB V2 C2: calibracao de limiares de treino e congelamento, sem leitura do teste."""
import argparse, datetime, hashlib, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

ZIP='Resultados_SKAB_2_13_Calibracao_Congelamento.zip'
SOURCES={
 '10':('05_otimizacao_hiperparametros/2_10_20261210T190321_407793Z/Resultados_SKAB_2_10_Consolidacao_CV.zip','91960e24455ac8101117bc9ed33a365754dafddb58b51149889bd327fcb3b89f','CONSOLIDACAO_CV_OK',139),
 '11':('06_modelos_finais/2_11_20261210T192127_284555Z/Resultados_SKAB_2_11_Ajuste_Final_Classicos.zip','30e23951f89a48df2eeb6177108c28822d3d74f9aa48bc30708e637188bc1414','CLASSICOS_FINAIS_OK',94),
 '12':('06_modelos_finais/2_12_final_v1/Resultados_SKAB_2_12_LSTM_Final.zip','e1d47b02776247e8f2d57046777a8827633218fc88cd3c068c29e99cafbc1340','LSTM_FINAL_OK',151)}
HASH_SPLIT='b7d124b8a042ff7ba6bc6bf16ffea5010f10ec722a5a8a376ce8f02aa5e7ebd6'
HASH_CV='ea440bad96b842b809c5d9dd88d4336899d9c81030fd1b464c4f5a5f6c45257c'
SENSORS=['Accelerometer1RMS','Accelerometer2RMS','Current','Pressure','Temperature','Thermocouple','Voltage','Volume Flow RateRMS']
MODELS={'IF':('IF_08',dict(n_estimators=200,max_samples=128,max_features=1.0),.97,19163),'T2':('PCA_T2_k2',{'k':2},.95,19163),'SPE':('PCA_SPE_k1',{'k':1},.97,19163),'OCSVM':('OCSVM_11',dict(nu=.1,gamma=.005),.995,1625),'LSTM':('LSTM_02',dict(units=32,latent=16,learning_rate=.0005,epochs=40,batch_size=64),.995,1625)}
QS=(.90,.95,.97,.99,.995)
KEY=['experiment','row_id','datetime','family']

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def dump(p,data):p.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
def keys(d):
    k=d[KEY].copy(); k['datetime']=pd.to_datetime(k.datetime,errors='raise'); return k.reset_index(drop=True)
def calibrate(name,s):
    s=np.asarray(s,dtype=float)
    if s.ndim!=1 or len(s)!=MODELS[name][3] or not np.isfinite(s).all():raise ValueError('Escores invalidos: '+name)
    if name!='OCSVM' and (s<0).any():raise ValueError('Escore negativo inesperado: '+name)
    qvals=np.quantile(s,QS,method='linear'); rows=[]
    for q,l in zip(QS,qvals):
        n=int((s>l).sum()); eq=int((s==l).sum()); rows.append(dict(modelo=name,config=MODELS[name][0],quantil=q,limiar=float(l),n_calibracao=len(s),n_acima=n,n_igual=eq,taxa_acima=n/len(s),taxa_nominal=1-q,referencia=q==.95,complementar=q==MODELS[name][2]))
    if np.any(np.diff(qvals)<0):raise ValueError('Limiares nao monotonicos')
    return rows

def main(root):
    v=(root/'SKAB_V2_C2').resolve(); base=v/'07_calibracao_limiares'
    if not v.is_dir() or not base.is_dir():raise ValueError('Estrutura V2 nao encontrada; monte o Drive')
    checks=[]; inputs={}; dirs={}; policies={}; summaries={}; invs={}
    def check(ok,msg):
        checks.append(dict(verificacao=msg,resultado='OK' if bool(ok) else 'FALHA'))
        if not ok:raise ValueError(msg)
    def pin(p,h):
        p=p.resolve(); check(p.is_relative_to(v) and p.is_file(),'Entrada: '+str(p));check(sha(p)==h,'SHA256: '+str(p.relative_to(v)));inputs[p]=h;return p
    for stage,(rel,h,status,n) in SOURCES.items():
        zp=pin(v/rel,h); dirs[stage]=zp.parent
        with zipfile.ZipFile(zp) as z:
            check(z.testzip() is None,'CRC '+stage)
            invname=f'inventario_2_{stage}.csv'; inv=pd.read_csv(z.open(invname));invs[stage]=inv
            check(inv.arquivo.is_unique,'Inventario unico '+stage)
            check(set(z.namelist())==({invname}|(set(inv.arquivo)&set(z.namelist()))),'Conteudo listado '+stage)
            if stage=='10':check(set(inv.arquivo)==set(z.namelist())-{invname},'Inventario integral ZIP 2.10')
            pin(zp.parent/invname,hashlib.sha256(z.read(invname)).hexdigest())
            for r in inv.itertuples(index=False):
                p=pin(zp.parent/r.arquivo,r.sha256)
                if hasattr(r,'bytes'):check(p.stat().st_size==r.bytes,'Tamanho '+stage+'/'+r.arquivo)
                if r.arquivo in z.namelist():check(hashlib.sha256(z.read(r.arquivo)).hexdigest()==r.sha256,'Hash ZIP '+stage+'/'+r.arquivo)
            st=json.loads(z.read(f'status_2_{stage}.json'));au=pd.read_csv(z.open(f'auditoria_2_{stage}.csv'))
            check(st['status']==status and st['verificacoes_ok']==n and st['verificacoes_falha']==0 and len(au)==n and au.resultado.eq('OK').all() and st['teste_lido'] is False,'Status '+stage)
            pn='protocolo_consolidado_2_10.json' if stage=='10' else f'politica_2_{stage}.json';policies[stage]=json.loads(z.read(pn))
            if stage!='10':summaries[stage]=pd.read_csv(z.open('resumo_modelos_2_11.csv' if stage=='11' else 'resumo_modelo_2_12.csv'))
        print('Pacote auditado: 2.'+stage,flush=True)
    p10,p11,p12=(policies[s] for s in ('10','11','12'))
    check(p11['origem_2_10_sha256']==SOURCES['10'][1] and p12['origem_2_10_sha256']==SOURCES['10'][1] and p12['origem_2_11_sha256']==SOURCES['11'][1],'Cadeia de origem')
    for p in [p10['origem'],p11,p12]:check(p['split_sha256']==HASH_SPLIT and p['cv_sha256']==HASH_CV,'Manifestos consistentes')
    check(p11['detectores']==p10['detectores'] and p11['sensores']==SENSORS and p12['sensores']==SENSORS,'Configuracoes e sensores preservados')
    check(p11['janela']==p12['janela']==60 and p11['stride_treino']==p12['stride_treino']==10 and p11['gap_maximo_s']==2,'Politica temporal')
    check(not p10['teste_lido'] and not p11['teste_lido'] and not p12['teste_lido'] and not p11['teste_usado_para_ajuste'] and not p12['teste_usado_para_ajuste'],'Teste reservado nos ajustes')
    for name,(cid,par,q,n) in MODELS.items():
        d=p10['detectores'][name];check(d['config']==cid and d['parametros']==par and d['quantil_referencia']==.95 and d['quantil_operacional_candidato']==q,'Politica '+name)
    check(p12['config']==MODELS['LSTM'][0] and p12['parametros']==MODELS['LSTM'][1] and p12['quantil_referencia']==.95 and p12['quantil_operacional_candidato']==.995,'Politica LSTM final')
    proto=v/'00_protocolo_compartilhado_C1_C2'; mp=pin(proto/'SKAB_V2_B_split_manifest.csv',HASH_SPLIT);pin(proto/'SKAB_V2_internal_cv_manifest.csv',HASH_CV)
    manifest=pd.read_csv(mp); tr=manifest[manifest.split=='train'];te=manifest[manifest.split=='test'];check(manifest.experiment.is_unique and len(tr)==27 and len(te)==7 and tr.n_normal.sum()==19163 and te.n_samples.sum()==7935,'Particionamento confirmado (somente manifesto)')
    normal=pd.read_csv(dirs['11']/'dados_ajuste/normais_normalizados.csv');idx=pd.read_csv(dirs['11']/'dados_ajuste/indice_janelas_treino.csv')
    check(len(normal)==19163 and len(idx)==1625 and idx.historico_completo_60.eq(True).all() and idx.linhas_preenchidas.eq(0).all(),'Dados de ajuste normal e janelas completas')
    for d in [normal,idx]:check(not d.duplicated(['experiment','row_id']).any() and set(d.experiment)<=set(tr.experiment) and not set(d.experiment)&set(te.experiment),'IDs somente desenvolvimento')
    for r in tr.itertuples(index=False):check(len(normal[normal.experiment==r.experiment])==r.n_normal,'Normais '+r.experiment)
    j=keys(idx).merge(keys(normal),on=KEY,how='left',indicator=True,validate='one_to_one');check(j._merge.eq('both').all(),'Terminais das janelas pertencem aos normais')
    rows=[]; frozen={}; frozenfiles={}
    for name,(cid,par,q,n) in MODELS.items():
        stage='12' if name=='LSTM' else '11';folder=dirs[stage]; scorep=folder/'scores_treino'/f'{name}_scores_normais.csv';modelp=folder/'modelos'/(name+('.keras' if name=='LSTM' else '.joblib'))
        check(scorep.resolve() in inputs and modelp.resolve() in inputs,'Modelo e escores auditados '+name)
        d=pd.read_csv(scorep,float_precision='round_trip'); s=d.y_score.to_numpy(float)
        check(len(d)==n and not d.duplicated(['experiment','row_id']).any() and keys(d).equals(keys(normal if n==19163 else idx)),'Alinhamento integral '+name)
        r=summaries[stage].loc[lambda a:a.modelo==name];check(len(r)==1 and r.iloc[0].config==cid and r.iloc[0].n_ajuste==n,'Resumo '+name);r=r.iloc[0]
        check(np.allclose([s.min(),s.mean(),np.median(s),s.max()],[r.score_min,r.score_medio,r.score_mediano,r.score_max],rtol=1e-12,atol=1e-12),'Estatisticas reproduzidas '+name)
        rr=calibrate(name,s);rows.extend(rr)
        frozen[name]=dict(config=cid,parametros=par,n_calibracao=n,modelo=str(modelp.relative_to(v)),modelo_sha256=inputs[modelp.resolve()],scores_normais=str(scorep.relative_to(v)),scores_sha256=inputs[scorep.resolve()],quantil_referencia=.95,quantil_complementar=q,limiares={str(a['quantil']):a['limiar'] for a in rr},limiar_referencia=next(a['limiar'] for a in rr if a['referencia']),limiar_complementar=next(a['limiar'] for a in rr if a['complementar']))
        print(name,'P95:',frozen[name]['limiar_referencia'],'Complementar:',frozen[name]['limiar_complementar'],flush=True)
    check(len(rows)==25,'25 limiares')
    for name in ['standard_scaler_final','scaler_atributos_OCSVM']:
        p=dirs['11']/'modelos'/f'{name}.joblib';check(p.resolve() in inputs,'Normalizador '+name);frozenfiles[name]=dict(arquivo=str(p.relative_to(v)),sha256=inputs[p.resolve()])
    for p,h in inputs.items():check(sha(p)==h,'Entrada preservada: '+str(p.relative_to(v)))
    out=base/('2_13_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'));out.mkdir()
    df=pd.DataFrame(rows);df.to_csv(out/'limiares_2_13.csv',index=False,float_format='%.17g');df[df.referencia|df.complementar].to_csv(out/'politicas_limiares_2_13.csv',index=False,float_format='%.17g')
    dump(out/'protocolo_congelado_2_13.json',dict(etapa='2.13',detectores=frozen,normalizadores=frozenfiles,sensores=SENSORS,atributos_OCSVM=p11['atributos_OCSVM'],seed=42,janela=60,stride_treino=10,stride_avaliacao=1,dtype_janelas='float32',gap_maximo_s=2,padding='repeticao causal da primeira observacao do segmento; nao cruzar gaps',cobertura='uma previsao por observacao de teste, inclusive historico incompleto',score={'IF':'-score_samples','T2':'soma t^2/lambda','SPE':'soma residual^2','OCSVM':'-score_samples','LSTM':'MSE da janela inteira'},regra='y_pred = 1 se score > limiar; 0 caso contrario',metodo_quantil='numpy.quantile method=linear',calibracao='escores do proprio conjunto normal usado no ajuste; nao independente',politica_principal='P95 comum',politica_complementar='quantis selecionados em 2.10, sem nova selecao',split_sha256=HASH_SPLIT,cv_sha256=HASH_CV,origens={s:dict(arquivo=x[0],sha256=x[1]) for s,x in SOURCES.items()},ambiente_classicos=p11['ambiente'],ambiente_lstm=p12['ambiente'],ambiente_calibracao=dict(numpy=np.__version__,pandas=pd.__version__),teste_lido=False,teste_usado_para_ajuste=False,ajuste_realizado=False,aprovacao_professor='pendente',limitacoes=['Calibracao in-sample e janelas sobrepostas; taxa nominal nao garante FPR em novos experimentos.','Janelas incompletas preservadas e estratificadas.','OOF utilizado para selecao; teste V2 ja avaliado em protocolo anterior, nao completamente cego.','Meta de FPR 5% proposta metodologica; nao equivale a falsos alarmes por dia.']))
    pd.DataFrame([dict(arquivo=str(p.relative_to(v)),sha256=h,bytes=p.stat().st_size) for p,h in sorted(inputs.items())]).to_csv(out/'inventario_entradas_2_13.csv',index=False)
    pd.DataFrame(checks).to_csv(out/'auditoria_2_13.csv',index=False)
    dump(out/'status_2_13.json',dict(status='CALIBRACAO_CONGELAMENTO_OK',verificacoes_ok=len(checks),verificacoes_falha=0,modelos=5,limiares=25,teste_lido=False,ajuste_realizado=False,aprovacao_professor='pendente',script_sha256=sha(Path(__file__))))
    files=sorted(out.iterdir());pd.DataFrame([dict(arquivo=p.name,sha256=sha(p),bytes=p.stat().st_size) for p in files]).to_csv(out/'inventario_2_13.csv',index=False)
    with zipfile.ZipFile(out/(ZIP+'.tmp'),'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.glob('*')):
            if p.suffix in ('.csv','.json'):z.write(p,p.name)
    (out/(ZIP+'.tmp')).replace(out/ZIP)
    print('Verificacoes aprovadas:',len(checks));print('Pacote:',out/ZIP);print('RESULTADO: CALIBRACAO_CONGELAMENTO_OK')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True,type=Path);a=ap.parse_args();main(a.root)

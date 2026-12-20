"""SKAB V2 C2: exact interventional SHAP of frozen IF score; LSTM error attribution.
No fitting, threshold changes or test-driven selection. English figures, 600 DPI default.
"""
import argparse, datetime, hashlib, json, math, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import joblib, sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KEY=['experiment','row_id']
HASHES={
'13':('07_calibracao_limiares','Resultados_SKAB_2_13_Calibracao_Congelamento.zip','38edd603c3903eacd53fec78bd01f830be2f44fb177e916193f24de2b34d1e30'),
'14':('08_avaliacao_teste','Resultados_SKAB_2_14_Avaliacao_Final_Teste.zip','b3260336174d1041b821e9cb280c006381e7f81115cf057e4f82cd0529aed5da'),
'16':('08_avaliacao_teste','Resultados_SKAB_2_16_Sensibilidade_Limiares.zip','814ad6091520312b3ca4ec7ec61edad050196d246425bd41d3e5e89b150a4ca1')}
TEST='02_preparacao_temporal/2_03_20261210T024827_046418Z/dados_preparados/dados_temporais_test_2_03.csv'
TEST_HASH='14afb6d4918a6fc983ae04dddc9846b1c82aa6a5aca4a2aff7602df995f30529'
NORMAL='06_modelos_finais/2_11_20261210T192127_284555Z/dados_ajuste/normais_normalizados.csv'
NORMAL_HASH='45982569d35b5075dd343ba5c89eb386123df6c77d74a39d150614c5cd50351d'
ZIP='Resultados_SKAB_2_17_Interpretabilidade_XAI.zip'
NAMES=['Accelerometer 1','Accelerometer 2','Current','Pressure','Temperature','Thermocouple','Voltage','Flow rate']
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def dump(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
def exact_shap(fn,x,bg,batch=4,progress=False):
    """Enumerate all coalitions, empirical interventional background.
    v(S)=mean_b f(x_S,b_notS); exact Shapley for this finite background.
    """
    x=np.asarray(x,float);bg=np.asarray(bg,float);d=x.shape[1]
    masks=((np.arange(2**d)[:,None]>>np.arange(d))&1).astype(bool)
    weights=np.zeros((2**d,d))
    for m in range(2**d):
        k=int(masks[m].sum())
        for j in range(d):
            if not masks[m,j]:
                w=1/(d*math.comb(d-1,k))
                weights[m,j]-=w;weights[m|(1<<j),j]+=w
    out=[];base=[];full=[]
    for i in range(0,len(x),batch):
        a=x[i:i+batch]
        hybrid=np.where(masks[None,:,None,:],a[:,None,None,:],bg[None,None,:,:])
        v=np.asarray(fn(hybrid.reshape(-1,d))).reshape(len(a),2**d,len(bg)).mean(2)
        out.append(v@weights);base.extend(v[:,0]);full.extend(v[:,-1])
        if progress and (i//batch%5==0 or i+batch>=len(x)):
            print(f'SHAP: {min(i+batch,len(x))}/{len(x)}',flush=True)
    return np.concatenate(out),np.asarray(base),np.asarray(full)
def select_sample(d,seed=42):
    # Equal cap by experiment and confusion class; inverse sampling probability for global means.
    rng=np.random.default_rng(seed);parts=[]
    for (e,c),g in d.groupby(['experiment','confusion'],sort=True):
        n=min(6,len(g));idx=rng.choice(g.index.to_numpy(),n,replace=False)
        p=g.loc[idx].copy();p['stratum_size']=len(g);p['sample_size']=n;p['weight']=len(g)/n;parts.append(p)
    return pd.concat(parts).sort_values(KEY).reset_index(drop=True)
def lstm_summary(e,sensors):
    cols=['mse_'+s for s in sensors];rows=[]
    for typ in ['overall','family','experiment','historico_completo_60','confusion']:
        groups=[('all',e)] if typ=='overall' else e.groupby(typ,sort=True)
        for group,g in groups:
            for y,h in g.groupby('y_true'):
                a=h[cols].to_numpy(float);avg=a.mean(0);total=avg.sum()
                for j,s in enumerate(sensors):
                    rows.append(dict(stratum=typ,group=str(group),y_true=int(y),n=len(h),sensor=s,mean_mse=avg[j],median_mse=float(np.median(a[:,j])),mean_score_contribution=avg[j]/8,share_total_error=avg[j]/total if total else 0))
    return pd.DataFrame(rows)
def figures(out,sv,sample,imp,ls,sensors,dpi):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    png=out/'en/graficos_png';pdf=out/'en/graficos_pdf';png.mkdir(parents=True);pdf.mkdir(parents=True)
    def save(fig,name):
        fig.tight_layout();fig.savefig(png/(name+'.png'),dpi=dpi,bbox_inches='tight',facecolor='white');fig.savefig(pdf/(name+'.pdf'),bbox_inches='tight',facecolor='white');plt.close(fig);print('Figure:',name,flush=True)
    a=imp.set_index('sensor').loc[sensors,'weighted_mean_abs_shap'].to_numpy();ix=np.argsort(a)
    fig,ax=plt.subplots(figsize=(7.4,4.8));ax.barh(np.array(NAMES)[ix],a[ix],color='#35618D');ax.set_xlabel('Weighted mean |SHAP value|');ax.set_title('Isolation Forest: global score attribution');save(fig,'01_IF_global_SHAP')
    fig,ax=plt.subplots(figsize=(7.8,5.2));rng=np.random.default_rng(42)
    for k,j in enumerate(ix):
        ax.scatter(sv[:,j],k+rng.uniform(-.15,.15,len(sv)),c=sample[sensors[j]],cmap='coolwarm',vmin=-2,vmax=2,s=12,alpha=.72)
    ax.axvline(0,color='0.4',lw=.8);ax.set_yticks(range(8),np.array(NAMES)[ix]);ax.set_xlabel('SHAP value (anomaly score units)');ax.set_title('Isolation Forest: SHAP distribution (stratified sample)')
    sm=plt.cm.ScalarMappable(norm=plt.Normalize(-2,2),cmap='coolwarm');fig.colorbar(sm,ax=ax,label='Standardized sensor value (clipped color scale)');save(fig,'02_IF_SHAP_distribution')
    for c in ['TP','FP','FN','TN']:
        g=sample[sample.confusion==c]
        if g.empty:continue
        i=int((g.y_score-g.y_score.median()).abs().idxmin());v=sv[i];o=np.argsort(abs(v))
        fig,ax=plt.subplots(figsize=(7.4,4.8));ax.barh(np.array(NAMES)[o],v[o],color=np.where(v[o]>=0,'#B95263','#35618D'));ax.axvline(0,color='0.4',lw=.8);ax.set_xlabel('SHAP value (anomaly score units)')
        ax.set_title(f'Isolation Forest: {c} example\n{sample.loc[i,"experiment"]}, row {sample.loc[i,"row_id"]}; score={sample.loc[i,"y_score"]:.4f}')
        save(fig,'03_IF_local_'+c)
    g=ls[ls.stratum=='overall'].pivot(index='sensor',columns='y_true',values='mean_mse').loc[sensors]
    pos=np.arange(8);fig,ax=plt.subplots(figsize=(8.8,4.8));ax.bar(pos-.19,g[0],.38,label='Normal',color='#35618D');ax.bar(pos+.19,g[1],.38,label='Anomalous',color='#B95263');ax.set_xticks(pos,NAMES,rotation=32,ha='right');ax.set_ylabel('Mean squared reconstruction error');ax.set_title('LSTM: reconstruction error by sensor');ax.legend();save(fig,'04_LSTM_sensor_MSE')
    fig,ax=plt.subplots(figsize=(7.4,4.8));delta=(g[1]-g[0]).to_numpy();ix=np.argsort(delta);ax.barh(np.array(NAMES)[ix],delta[ix],color=np.where(delta[ix]>=0,'#B95263','#35618D'));ax.axvline(0,color='.4',lw=.8);ax.set_xlabel('Anomalous minus normal mean MSE');ax.set_title('LSTM: change in reconstruction error');save(fig,'05_LSTM_MSE_difference')
    fam=ls[(ls.stratum=='family')&(ls.y_true==1)].pivot(index='group',columns='sensor',values='mean_mse').reindex(columns=sensors)
    fig,ax=plt.subplots(figsize=(8.6,3.6));im=ax.imshow(fam.to_numpy(),aspect='auto',cmap='viridis');ax.set_xticks(pos,NAMES,rotation=35,ha='right');ax.set_yticks(range(len(fam)),fam.index);ax.set_title('LSTM: anomalous reconstruction error by family');fig.colorbar(im,ax=ax,label='Mean MSE');save(fig,'06_LSTM_family_MSE')
    g=ls[ls.stratum=='overall'].pivot(index='sensor',columns='y_true',values='share_total_error').loc[sensors]
    fig,ax=plt.subplots(figsize=(8.8,4.8));ax.bar(pos-.19,100*g[0],.38,label='Normal',color='#35618D');ax.bar(pos+.19,100*g[1],.38,label='Anomalous',color='#B95263');ax.set_xticks(pos,NAMES,rotation=32,ha='right');ax.set_ylabel('Share of total reconstruction error (%)');ax.set_title('LSTM: sensor contribution to reconstruction error');ax.legend();save(fig,'07_LSTM_error_share')
def main(root,dpi):
    v=(root/'SKAB_V2_C2').resolve();assert v.is_dir(),'Mount Drive and verify V2'
    audit=[];pins={}
    def check(ok,msg):
        audit.append(dict(verificacao=msg,resultado='OK' if bool(ok) else 'FALHA'))
        if not ok:raise ValueError(msg)
    def pin(rel,h):
        p=(v/rel).resolve();check(p.is_relative_to(v) and p.is_file(),'Input: '+str(rel));check(sha(p)==h,'SHA256: '+str(rel));pins[p]=h;return p
    zz={}
    for k,(folder,name,h) in HASHES.items():
        found=[p for p in (v/folder).rglob(name) if sha(p)==h]
        check(bool(found),'Original ZIP '+k+' located');p=pin(found[0].relative_to(v),h);z=zipfile.ZipFile(p);zz[k]=z
        check(z.testzip() is None,'CRC '+k)
        inv=pd.read_csv(z.open(f'inventario_2_{k}.csv'))
        check(inv.arquivo.is_unique and set(inv.arquivo)==set(z.namelist())-{f'inventario_2_{k}.csv'},'Inventory '+k)
        for r in inv.itertuples():check(hashlib.sha256(z.read(r.arquivo)).hexdigest()==r.sha256 and len(z.read(r.arquivo))==r.bytes,'Internal hash '+k+' '+r.arquivo)
        st=json.loads(z.read(f'status_2_{k}.json'))
        check(st['status']=={'13':'CALIBRACAO_CONGELAMENTO_OK','14':'AVALIACAO_TESTE_OK','16':'SENSIBILIDADE_OK'}[k] and st['verificacoes_falha']==0,'Stage status '+k)
    pol=json.loads(zz['13'].read('protocolo_congelado_2_13.json'));sensors=pol['sensores'];cfg=pol['detectores']['IF']
    env=dict(sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,joblib=joblib.__version__)
    check(env==pol['ambiente_classicos'],'Original classical environment; do not upgrade dependencies')
    m=joblib.load(pin(cfg['modelo'],cfg['modelo_sha256']));sc=pol['normalizadores']['standard_scaler_final'];sc=joblib.load(pin(sc['arquivo'],sc['sha256']))
    d=pd.read_csv(pin(TEST,TEST_HASH)).sort_values(KEY).reset_index(drop=True)
    tr=pd.read_csv(pin(NORMAL,NORMAL_HASH));manifest=pd.read_csv(pin('00_protocolo_compartilhado_C1_C2/SKAB_V2_B_split_manifest.csv',pol['split_sha256']))
    check(len(d)==7935 and len(tr)==19163 and set(d.experiment)==set(manifest.query("split=='test'").experiment) and set(tr.experiment)==set(manifest.query("split=='train'").experiment) and not set(d.experiment)&set(tr.experiment) and not d.duplicated(KEY).any() and not tr.duplicated(KEY).any(),'Test and normal training identities')
    pred=pd.read_csv(zz['14'].open('previsoes_teste_2_14.csv'))
    g=pred[pred.modelo=='IF'].sort_values(KEY).reset_index(drop=True);l=pred[pred.modelo=='LSTM'].sort_values(KEY).reset_index(drop=True)
    check(len(g)==len(l)==7935 and d[KEY].equals(g[KEY]) and g[KEY].equals(l[KEY]) and np.array_equal(d.anomaly,g.y_true),'Prediction alignment')
    x=sc.transform(d[sensors].to_numpy(float));fn=lambda a:-m.score_samples(a)
    check(np.isfinite(x).all() and np.allclose(fn(x),g.y_score,rtol=1e-9,atol=1e-10),'Reproduce frozen IF score on all test rows')
    check(np.array_equal(g.y_score>cfg['limiar_referencia'],g.y_pred_P95),'Frozen IF classifications')
    g[sensors]=x
    for df in [g,l]:
        df['confusion']=np.select([(df.y_true==1)&(df.y_pred_P95==1),(df.y_true==0)&(df.y_pred_P95==1),(df.y_true==1)&(df.y_pred_P95==0)],['TP','FP','FN'],default='TN')
    bg=tr.sample(n=16,random_state=42).sort_values(KEY);b=bg[sensors].to_numpy(float);check(np.isfinite(b).all(),'16 normal reference rows')
    sample=select_sample(g);check(abs(sample.weight.sum()-7935)<1e-8 and sample[KEY].duplicated().sum()==0,'Stratified sample weights')
    print('Exact SHAP: 256 coalitions, 16 normal reference rows,',len(sample),'test rows',flush=True)
    sv,baseline,full=exact_shap(fn,sample[sensors].to_numpy(float),b,progress=True)
    resid=sample.y_score.to_numpy()-baseline-sv.sum(1)
    check(np.isfinite(sv).all() and np.allclose(full,sample.y_score,rtol=1e-9,atol=1e-10) and np.allclose(baseline,fn(b).mean(),atol=1e-10) and np.max(abs(resid))<1e-9,'SHAP local accuracy and baseline')
    svdf=sample[KEY+['datetime','family','y_true','y_pred_P95','confusion','y_score','stratum_size','sample_size','weight']+sensors].copy();svdf['base_value']=baseline;svdf['additivity_residual']=resid
    for j,s in enumerate(sensors):svdf['shap_'+s]=sv[:,j]
    imp=pd.DataFrame({'sensor':sensors,'weighted_mean_abs_shap':np.average(abs(sv),axis=0,weights=sample.weight),'weighted_mean_shap':np.average(sv,axis=0,weights=sample.weight)}).sort_values('weighted_mean_abs_shap',ascending=False)
    strata=[]
    for col in ['family','experiment','confusion']:
        for name,h in sample.groupby(col):
            i=h.index.to_numpy()
            for j,s in enumerate(sensors):strata.append(dict(stratum=col,group=name,sensor=s,n_sample=len(i),population_weight=h.weight.sum(),weighted_mean_abs_shap=np.average(abs(sv[i,j]),weights=h.weight),weighted_mean_shap=np.average(sv[i,j],weights=h.weight)))
    e=pd.read_csv(zz['14'].open('erros_sensores_LSTM_2_14.csv')).sort_values(KEY).reset_index(drop=True)
    cols=['mse_'+s for s in sensors];a=e[cols].to_numpy(float)
    check(e[KEY].equals(l[KEY]) and np.array_equal(e.y_true,l.y_true) and np.isfinite(a).all() and (a>=0).all() and np.allclose(a.mean(1),l.y_score,rtol=1e-9,atol=1e-10) and np.allclose(e.y_score,l.y_score,rtol=1e-9,atol=1e-10),'LSTM per-sensor error reconciled with frozen global score')
    e['confusion']=l.confusion;ls=lstm_summary(e,sensors)
    out=v/'09_interpretabilidade_XAI'/('2_17_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'));out.mkdir(parents=True)
    for name,df in [('SHAP_amostra',svdf),('SHAP_referencia_normal',bg[KEY+sensors]),('SHAP_importancia_global',imp),('SHAP_estratos',pd.DataFrame(strata)),('LSTM_contribuicoes',ls)]:df.to_csv(out/(name+'_2_17.csv'),index=False)
    figures(out,sv,sample,imp,ls,sensors,dpi)
    for p,h in pins.items():check(sha(p)==h,'Input preserved: '+str(p.relative_to(v)))
    pd.DataFrame([dict(arquivo=str(p.relative_to(v)),sha256=h) for p,h in pins.items()]).to_csv(out/'fontes_2_17.csv',index=False)
    pd.DataFrame(audit).to_csv(out/'auditoria_2_17.csv',index=False)
    dump(out/'politica_2_17.json',dict(score='-IF.score_samples',SHAP='Exact interventional Shapley values, all 256 coalitions, 16 empirical normal background rows, no SHAP package required',seed=42,sample='up to 6 uniformly sampled test rows per experiment and confusion class; inverse inclusion-probability weights for global and stratum summaries',limits=['Finite background and sampled explanations; interventional hybrids may be physically implausible when sensors correlate. Attribution is not causation.','Labels used only for descriptive stratification, not fitting or model selection.','LSTM MSE/8 is additive score decomposition, not SHAP or causal attribution.'],ambiente=env,training=False,threshold_changes=False))
    nfig=len(list(out.rglob('*.png')))
    dump(out/'status_2_17.json',dict(status='XAI_OK',verificacoes_ok=len(audit),verificacoes_falha=0,n_shap=len(sample),n_background=16,n_lstm=len(e),max_residuo_shap=float(np.max(abs(resid))),figuras=nfig,dpi_png=dpi,idioma='en',treinamento_realizado=False,limiares_alterados=False))
    pd.DataFrame([dict(arquivo=str(p.relative_to(out)),sha256=sha(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file()]).to_csv(out/'inventario_2_17.csv',index=False)
    with zipfile.ZipFile(out/ZIP,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p.name!=ZIP:z.write(p,str(p.relative_to(out)))
    print('Pacote:',out/ZIP);print('RESULTADO: XAI_OK')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--dpi',type=int,default=600);a=p.parse_args();main(a.root,a.dpi)

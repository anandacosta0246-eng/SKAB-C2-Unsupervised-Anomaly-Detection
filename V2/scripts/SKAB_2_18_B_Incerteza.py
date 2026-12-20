"""Frozen SKAB test uncertainty: cluster bootstrap and descriptive decision maps."""
import argparse, hashlib, json, zipfile, datetime
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, precision_recall_curve, auc
M=['IF','T2','SPE','OCSVM','LSTM']; L=['Isolation Forest','PCA T²','PCA SPE','One-Class SVM','LSTM AE']; C=['#35618D','#238C83','#8A65A8','#D28A2F','#B95263']; K=['experiment','row_id']; P={'P95':'y_pred_P95','complementary':'y_pred_complementar'}
MET=['recall','FPR','precision','F1','AP','AUC_PR','event_recall','false_alarm_episodes_per_day','median_delay_s']
SRC=[('14','Resultados_SKAB_2_14_Avaliacao_Final_Teste.zip','b3260336174d1041b821e9cb280c006381e7f81115cf057e4f82cd0529aed5da'),('18_A','Resultados_SKAB_2_18_A_Robustez_Sensores.zip','23cd48844c3f5c73a003f5721ac5da17f6ef09e0e52a62fe74491bc3a9acd55f')]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def div(a,b): return np.divide(a,b,out=np.full(np.broadcast(a,b).shape,np.nan),where=b!=0)
def main():
 a=argparse.ArgumentParser(); a.add_argument('--root',required=True); a.add_argument('--dpi',type=int,default=600); a.add_argument('--bootstrap',type=int,default=2000); a.add_argument('--local-input',action='store_true'); a.add_argument('--out'); args=a.parse_args(); assert args.bootstrap>=100
 base=Path(args.root) if args.local_input else Path(args.root)/'SKAB_V2_C2'; assert base.is_dir(),base
 out=Path(args.out) if args.out else base/'10_robustez_e_incerteza'/('2_18_B_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')); out.mkdir(parents=True,exist_ok=False); png=out/'en/graficos_png'; pdf=out/'en/graficos_pdf'; png.mkdir(parents=True); pdf.mkdir(parents=True)
 checks=[]; sources=[]
 def ck(ok,msg):
  checks.append({'verificacao':msg,'resultado':'OK' if ok else 'FAIL'})
  if not ok: pd.DataFrame(checks).to_csv(out/'auditoria_2_18_B.csv',index=False); raise RuntimeError(msg)
 def load(stage,name,h):
  paths=[p for p in base.rglob(name) if sha(p)==h]; ck(bool(paths),'Source hash '+stage); p=sorted(paths)[0]; sources.append({'arquivo':str(p.relative_to(base)),'sha256':h}); z=zipfile.ZipFile(p); ck(z.testzip() is None,'ZIP CRC '+stage)
  for x in pd.read_csv(z.open('inventario_2_'+stage+'.csv')).itertuples(): ck(hashlib.sha256(z.read(x.arquivo)).hexdigest()==x.sha256,'Internal hash '+stage+' '+x.arquivo)
  return z
 tzip,rzip=[load(*x) for x in SRC]; t=pd.read_csv(tzip.open('previsoes_teste_2_14.csv')); r=pd.read_csv(rzip.open('previsoes_robustez_2_18_A.csv')); e=pd.read_csv(rzip.open('robustez_experimentos_2_18_A.csv')); s=pd.read_csv(rzip.open('resumo_robustez_2_18_A.csv'))
 ck(len(t)==39675 and not t.duplicated(K+['modelo']).any(),'Test keys'); ck(len(r)==674475 and not r.duplicated(K+['modelo','modo','sensor']).any(),'Robustness keys'); ref=t[t.modelo=='IF'].sort_values(K).reset_index(drop=True); exps=sorted(ref.experiment.unique()); n=len(ref); ck(n==7935 and len(exps)==7 and ref.y_true.value_counts().to_dict()=={0:5171,1:2764},'Test coverage and labels'); meta=ref[K+['datetime','family','segmento','historico_completo_60','y_true','changepoint']].copy(); y=meta.y_true.to_numpy(); code=pd.Categorical(meta.experiment,categories=exps).codes; counts=np.random.default_rng(42).multinomial(7,np.full(7,1/7),size=args.bootstrap); pd.DataFrame(counts,columns=exps).rename_axis('replicate').to_csv(out/'bootstrap_experiment_counts_2_18_B.csv')
 maps=meta.copy(); summary=[]; boot=[]; stress=[]; votes={p:[] for p in P}; arrays={}; points={}
 for m in M:
  print('Analyzing',m,flush=True); d=t[t.modelo==m].sort_values(K).reset_index(drop=True); ck(d[K+['y_true','datetime','segmento']].equals(ref[K+['y_true','datetime','segmento']]),'Aligned metadata '+m); rr=r[r.modelo==m]; b=rr[rr.modo=='baseline'].sort_values(K).reset_index(drop=True); ck(b[K].equals(d[K]) and np.allclose(b.y_score,d.y_score,rtol=0,atol=1e-12),'Baseline scores '+m); fault=rr[rr.modo!='baseline']; ck(fault.groupby(['modo','sensor']).ngroups==16 and fault.groupby(['modo','sensor']).size().eq(n).all(),'16 scenarios '+m)
  q=d[['y_pred_P90','y_pred_P95','y_pred_P97','y_pred_P99','y_pred_P995']].to_numpy(); ck(np.isin(q,[0,1]).all() and (np.diff(q,axis=1)<=0).all(),'Nested quantiles '+m); maps[m+'_quantile_sensitive']=((q.sum(1)>0)&(q.sum(1)<5))
  # AP and PR-AUC on weighted observations; equal-score groups stay together.
  order=np.argsort(-d.y_score.to_numpy(),kind='stable'); ys=y[order]; cs=code[order]; sc=d.y_score.to_numpy()[order]; ends=np.r_[np.flatnonzero(sc[:-1]!=sc[1:]),n-1]; rank=np.empty((len(counts),2))
  for start in range(0,len(counts),64):
   w=counts[start:start+64][:,cs]; tp=np.cumsum(w*ys,axis=1)[:,ends]; total=np.cumsum(w,axis=1)[:,ends]; pre=np.divide(tp,total,out=np.ones_like(tp,dtype=float),where=total>0); rec=tp/tp[:,-1:]; dr=np.diff(np.c_[np.zeros(len(w)),rec],axis=1); rank[start:start+len(w),0]=(dr*pre).sum(1)
   for j in range(len(w)):
    active=np.diff(np.r_[0,total[j]])>0; p=pre[j,active]; re=rec[j,active]; rank[start+j,1]=np.sum(np.diff(np.r_[0,re])*(np.r_[1,p[:-1]]+p)/2)
  # Independently verify weighted PR implementation on several replicates.
  for k in range(3):
   w=counts[k][code]; p,re,_=precision_recall_curve(y,d.y_score,sample_weight=w); ck(np.allclose(rank[k],[average_precision_score(y,d.y_score,sample_weight=w),auc(re,p)],atol=1e-10),'Weighted rank metrics '+m+' '+str(k))
  for pol,col in P.items():
   pred=d[col].to_numpy(); ck(np.array_equal(pred,b[col]),'Baseline decisions '+m+' '+pol); votes[pol].append(pred); maps[m+'_'+pol+'_alarm']=pred; pp=fault.pivot(index=K,columns=['modo','sensor'],values=col).reindex(pd.MultiIndex.from_frame(meta[K])); ck(pp.shape==(n,16) and not pp.isna().any().any(),'Fault key alignment '+m+' '+pol); flip=(pp.to_numpy()!=pred[:,None]).mean(1); maps[m+'_'+pol+'_stress_flip_fraction']=flip
   for cl,mask in [('all',np.ones(n,dtype=bool)),('normal',y==0),('anomaly',y==1)]: stress.append({'model':m,'policy':pol,'class':cl,'n':mask.sum(),'mean_stress_flip_fraction':flip[mask].mean(),'fraction_affected_by_any_failure':(flip[mask]>0).mean(),'quantile_sensitive_fraction':maps.loc[mask,m+'_quantile_sensitive'].mean()})
   orig='P95' if pol=='P95' else 'complementar'; ep=e[(e.modo=='baseline')&(e.modelo==m)&(e.politica==orig)].set_index('experiment').reindex(exps); cm=np.array([[np.sum((code==i)&(y==0)&(pred==0)),np.sum((code==i)&(y==0)&(pred==1)),np.sum((code==i)&(y==1)&(pred==0)),np.sum((code==i)&(y==1)&(pred==1))] for i in range(7)]); ck(np.array_equal(cm,ep[['TN','FP','FN','TP']].to_numpy()),'Experiment confusion counts '+m+' '+pol)
   def calc(c):
    tn,fp,fn,tp=(c@cm).T; delay=ep.atraso_s.to_numpy(); valid=np.isfinite(delay); med=[np.median(np.repeat(delay[valid],row[valid])) if row[valid].sum()>0 else np.nan for row in c]; return np.c_[div(tp,tp+fn),div(fp,fp+tn),div(tp,tp+fp),div(2*tp,2*tp+fp+fn),c@ep.detectado.to_numpy()/c.sum(1),86400*div(c@ep.episodios_FP.to_numpy(),c@ep.exposicao_normal_s.to_numpy()),med]
   arr=calc(counts); arr=np.c_[arr[:,:4],rank,arr[:,4:]]; point=calc(np.ones((1,7),dtype=int))[0]; p,re,_=precision_recall_curve(y,d.y_score); point=np.r_[point[:4],average_precision_score(y,d.y_score),auc(re,p),point[4:]]; target=s[(s.modo=='baseline')&(s.modelo==m)&(s.politica==orig)].iloc[0][['recall','FPR','precision','F1','AP','AUC_PR_trapezoidal','recall_eventos','episodios_FP_por_dia','atraso_mediano_s']].to_numpy(float); ck(np.allclose(point,target,atol=1e-10,equal_nan=True),'Frozen point estimates '+m+' '+pol)
   for j,metric in enumerate(MET):
    v=arr[:,j]; ok=v[np.isfinite(v)]; lo,hi=np.percentile(ok,[2.5,97.5]) if len(ok) else [np.nan,np.nan]; summary.append({'model':m,'policy':pol,'metric':metric,'estimate':point[j],'lower_95':lo,'upper_95':hi,'valid_replicates':len(ok),'undefined_replicates':len(v)-len(ok),'total_replicates':len(v)}); arrays[m,pol,metric]=v; points[m,pol,metric]=point[j]
   f=pd.DataFrame(arr,columns=MET); f.insert(0,'replicate',np.arange(len(f))); f.insert(0,'policy',pol); f.insert(0,'model',m); boot.append(f)
 for pol in P:
  k=np.stack(votes[pol],axis=1).sum(1); v=k/5; h=np.zeros(n); mask=(k>0)&(k<5); h[mask]=-v[mask]*np.log2(v[mask])-(1-v[mask])*np.log2(1-v[mask]); maps[pol+'_alarm_votes']=k; maps[pol+'_vote_entropy']=h; maps[pol+'_discordant']=mask; maps[pol+'_mean_stress_flip_fraction']=maps[[m+'_'+pol+'_stress_flip_fraction' for m in M]].mean(axis=1)
 sm=pd.DataFrame(summary); sm.to_csv(out/'bootstrap_intervals_2_18_B.csv',index=False); pd.concat(boot).to_csv(out/'bootstrap_metrics_2_18_B.csv',index=False); maps.to_csv(out/'uncertainty_map_2_18_B.csv',index=False); st=pd.DataFrame(stress); st.to_csv(out/'stress_sensitivity_2_18_B.csv',index=False)
 rows=[]; dif=[]
 for pol in P:
  for (exp,lab),g in maps.groupby(['experiment','y_true']): rows.append({'policy':pol,'experiment':exp,'y_true':lab,'n':len(g),'discordance_fraction':g[pol+'_discordant'].mean(),'mean_vote_entropy':g[pol+'_vote_entropy'].mean(),'mean_stress_flip_fraction':g[pol+'_mean_stress_flip_fraction'].mean()})
  for m in M[1:]:
   for metric in ['AP','recall','FPR','event_recall','false_alarm_episodes_per_day']:
    v=arrays[m,pol,metric]-arrays['IF',pol,metric]; v=v[np.isfinite(v)]; lo,hi=np.percentile(v,[2.5,97.5]); dif.append({'model':m,'reference':'IF','policy':pol,'metric':metric,'difference':points[m,pol,metric]-points['IF',pol,metric],'lower_95':lo,'upper_95':hi,'valid_replicates':len(v)})
 pd.DataFrame(rows).to_csv(out/'uncertainty_by_experiment_2_18_B.csv',index=False); pd.DataFrame(dif).to_csv(out/'paired_differences_2_18_B.csv',index=False)
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'figure.facecolor':'white','savefig.facecolor':'white'}); figs=[]
 def save(fig,name):
  fig.savefig(png/(name+'.png'),dpi=args.dpi,bbox_inches='tight'); fig.savefig(pdf/(name+'.pdf'),bbox_inches='tight'); plt.close(fig); figs.append(name); print('Figure:',name,flush=True)
 for pol in P:
  fig,axs=plt.subplots(2,3,figsize=(12,7.4))
  for ax,metric,title in zip(axs.flat,['AP','recall','FPR','event_recall','false_alarm_episodes_per_day','median_delay_s'],['Average precision','Pointwise recall (%)','False positive rate (%)','Event recall (%)','False alarm episodes/day','Median detection delay (s)']):
   dd=sm[(sm.policy==pol)&(sm.metric==metric)].set_index('model').loc[M]; scale=100 if metric in ['recall','FPR','event_recall'] else 1
   for i,(_,x) in enumerate(dd.iterrows()): ax.hlines(i,x.lower_95*scale,x.upper_95*scale,color=C[i],lw=2); ax.scatter(x.estimate*scale,i,color=C[i],s=34,zorder=3)
   ax.set_yticks(range(5),L); ax.invert_yaxis(); ax.grid(axis='x',alpha=.2); ax.set_xlabel(title)
   if scale==100: ax.set_xlim(-2,102)
   if metric=='AP': ax.set_xlim(-.02,1.02)
  fig.suptitle('Experiment-cluster bootstrap: '+pol+' (95% percentile intervals)',fontsize=14); fig.text(.5,.015,'Seven experiments; delay conditional on detection; daily rates extrapolated.',ha='center',fontsize=9); fig.tight_layout(rect=(0,.04,1,.94)); save(fig,'01_bootstrap_intervals_'+pol)
  fig,axs=plt.subplots(7,2,figsize=(12,13),sharey='col')
  for i,exp in enumerate(exps):
   g=maps[maps.experiment==exp]; dt=pd.to_datetime(g.datetime); x=(dt-dt.iloc[0]).dt.total_seconds()
   for j,(col,ylim) in enumerate([(pol+'_alarm_votes',(-.2,5.2)),(pol+'_mean_stress_flip_fraction',(-.02,1.02))]):
    ax=axs[i,j]
    for lab,cl,color in [(0,'Normal','#35618D'),(1,'Anomalous','#B95263')]: ax.scatter(x[g.y_true==lab],g.loc[g.y_true==lab,col],s=3,color=color,alpha=.65,label=cl)
    ax.set_ylim(*ylim); ax.grid(alpha=.15); ax.set_ylabel(exp.replace('.csv','') if j==0 else '')
   axs[i,0].set_yticks([0,2,5]); axs[i,1].set_yticks([0,.5,1])
  axs[0,0].set_title('Alarm votes (out of five detectors)'); axs[0,1].set_title('Mean decision flip fraction under sensor failures'); axs[-1,0].set_xlabel('Elapsed time (s)'); axs[-1,1].set_xlabel('Elapsed time (s)'); handles,labels=axs[0,0].get_legend_handles_labels(); fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.965),ncol=2); fig.suptitle('Temporal uncertainty proxies — '+pol,fontsize=15,y=.995); fig.tight_layout(rect=(0,0,1,.94)); save(fig,'02_temporal_uncertainty_'+pol)
  fig,axs=plt.subplots(1,2,figsize=(11,4.6)); dd=st[(st.policy==pol)&(st['class'].isin(['normal','anomaly']))]
  for j,(metric,title) in enumerate([('mean_stress_flip_fraction','Mean stress-induced decision flip fraction'),('quantile_sensitive_fraction','Fraction sensitive to threshold quantile')]):
   for k,cl in enumerate(['normal','anomaly']): axs[j].bar(np.arange(5)+(k-.5)*.35,100*dd[dd['class']==cl].set_index('model').loc[M,metric],width=.35,color=['#35618D','#B95263'][k],label=cl.capitalize())
   axs[j].set_xticks(range(5),['IF','PCA T²','PCA SPE','OCSVM','LSTM']); axs[j].set_ylabel('Percentage (%)'); axs[j].set_title(title,fontsize=11); axs[j].set_ylim(0,100); axs[j].grid(axis='y',alpha=.2); axs[j].legend(frameon=False)
  fig.suptitle('Decision sensitivity — '+pol); fig.tight_layout(); save(fig,'03_decision_sensitivity_'+pol)
 ck(len(sm)==90 and len(maps)==7935 and len(figs)==6,'Expected outputs'); pd.DataFrame(checks).to_csv(out/'auditoria_2_18_B.csv',index=False); pd.DataFrame(sources).to_csv(out/'fontes_2_18_B.csv',index=False)
 policy={'method':'Paired nonparametric cluster bootstrap: seven experiments resampled with replacement, unstratified; all observations retained','replicates':args.bootstrap,'seed':42,'interval':'2.5 and 97.5 percentiles of defined replicates; conditional on fixed models and empirical test experiments; coverage uncertain with seven clusters','undefined':'Precision undefined when no positive predictions; delay undefined when no detected events; omitted from intervals with counts reported','map':'Vote entropy and scenario decision flip fraction are descriptive uncertainty proxies, not calibrated probabilities; equally weighted stress scenarios are not failure probabilities','quantile_sensitivity':'Fraction of observations with inconsistent decisions across five frozen quantiles','no_training':True,'no_threshold_changes':True,'daily_rates':'Normal exposure resampled with experiments; daily rate extrapolated','paired_differences':'Exploratory comparisons to IF, paired resamples, no multiplicity adjustment, not model selection'}; (out/'politica_2_18_B.json').write_text(json.dumps(policy,indent=2)); status={'status':'INCERTEZA_OK','verificacoes_ok':len(checks),'verificacoes_falha':0,'bootstrap_replicates':args.bootstrap,'experiments':7,'map_rows':n,'figures':len(figs),'dpi_png':args.dpi,'language':'en','training':False,'threshold_changes':False}; (out/'status_2_18_B.json').write_text(json.dumps(status,indent=2)); pd.DataFrame([{'arquivo':str(p.relative_to(out)),'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(out.rglob('*')) if p.is_file()]).to_csv(out/'inventario_2_18_B.csv',index=False)
 paths=sorted(p for p in out.rglob('*') if p.is_file());
 with zipfile.ZipFile(out/'Resultados_SKAB_2_18_B_Incerteza.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
  for p in paths: z.write(p,p.relative_to(out))
 print(json.dumps(status,indent=2)); print('PASTA:',out); print('RESULTADO: INCERTEZA_OK')
if __name__=='__main__': main()

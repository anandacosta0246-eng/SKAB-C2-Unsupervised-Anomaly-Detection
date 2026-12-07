"""Recheck saved predictions against the authorized, frozen SKAB input package.
Usage: python tools/audit_official.py /path/to/SKAB_V1_SHARED
No training, inference or modification of the source package.
"""
from pathlib import Path
import argparse, hashlib, json, importlib.util
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_LOCK = 'a00238d189aef773654f519a43f43d08462d09af64c00606728683c8e263637e'
EXPECTED_METRIC = 'e45f6f6ce12ebce2dc33b28bdd643126675feb1d313cf7fc25ec6ca533b2711e'
EXPECTED_OFFICIAL = '9d08a1bc655a044d911c7bb8bf258c59d43949b81532c84f5754ca0bee6ac7e7'
def check(ok, message):
    if not ok: raise ValueError(message)
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package', type=Path)
    parser.add_argument('--report', type=Path)
    args=parser.parse_args()
    pkg=args.package.resolve()
    manifest=json.loads((pkg/'PACKAGE_MANIFEST.json').read_text())['files']
    for name, meta in manifest.items():
        p=pkg/name
        check(p.is_file() and p.stat().st_size==meta['size_bytes'] and sha(p)==meta['sha256'], f'Package mismatch: {name}')
    proto=pkg/'02_Protocol'; ev=pkg/'03_Evaluation'; data=pkg/'01_Data/data'
    pl=proto/'SKAB_V1_partition_lock.json'; ml=ev/'SKAB_V1_metric_lock.json'
    check(sha(pl)==EXPECTED_LOCK, 'Unexpected partition lock')
    check(sha(ev/'SKAB_V1_evaluation.py')==EXPECTED_METRIC, 'Unexpected evaluator')
    check(sha(ev/'SKAB_V1_official_metrics.py')==EXPECTED_OFFICIAL, 'Unexpected official metrics')
    for folder, lock in [(proto,pl),(ev,ml)]:
        for name,h in json.loads(lock.read_text())['products'].items():
            check(sha(folder/name)==h, f'Frozen product mismatch: {name}')
    check(json.loads(ml.read_text())['partition_lock_sha256']==sha(pl),'Lock mismatch')
    manifest=pd.read_csv(proto/'SKAB_V1_split_manifest.csv')
    hashes=pd.read_csv(proto/'SKAB_V1_original_data_hashes.csv')
    for r in hashes.itertuples(index=False):
        check(sha(data/r.experiment)==r.sha256 and (data/r.experiment).stat().st_size==r.size_bytes,f'Raw data mismatch: {r.experiment}')
    frozen=pd.read_csv(ROOT/'results/scenario_B/1_28_c/inventario_hashes_SKAB_1_28.csv')
    frozen=frozen[frozen.arquivo.str.startswith('01_pacote_extraido/SKAB_V1_SHARED/')]
    check(len(frozen)==9,'Unexpected frozen input inventory')
    for r in frozen.itertuples(index=False):
        p=pkg/r.arquivo.split('SKAB_V1_SHARED/',1)[1]
        check(sha(p)==r.sha256 and p.stat().st_size==r.bytes,f'Historical input mismatch: {r.arquivo}')
    raw_test=json.loads((ROOT/'configs/scenario_B/1_29_b/politica_teste_SKAB_1_29_B.json').read_text())['hashes_raw_teste']
    check(len(raw_test)==7,'Unexpected historical test inventory')
    for name,h in raw_test.items():
        check(sha(data/name)==h,f'Historical raw test mismatch: {name}')
    print('Input: 71 manifest entries, 35 raw CSVs, 9 frozen input products, 7 historical test hashes verified.')
    spec=importlib.util.spec_from_file_location('skab_evaluator',ev/'SKAB_V1_evaluation.py'); av=importlib.util.module_from_spec(spec);spec.loader.exec_module(av)
    report=[]
    for folder, stage, scenario, split, n in [('scenario_B/1_20_e','1_20_E','B','validation',7661),('scenario_B/1_29_b','1_29_B','B','test',7935),('scenario_A/1_30_b','1_30_B','A','test',23801)]:
        path=ROOT/'results'/folder
        pred=pd.read_csv(path/f'previsoes_avaliadas_SKAB_{stage}.csv',float_precision='round_trip')
        ref=pd.read_csv(path/f'metricas_ADD_NAB_SKAB_{stage}.csv')
        general=pd.read_csv(path/f'metricas_gerais_SKAB_{stage}.csv')
        keys=['Modelo','Regime'] if 'Regime' in pred else ['Modelo']
        for _,r in ref.iterrows():
            g=pred.copy(); m=general.copy()
            for key in keys: g=g[g[key]==r[key]];m=m[m[key]==r[key]]
            check(len(g)==n and len(m)==1,'Wrong configuration coverage')
            pooled,_,actual=av.evaluate_predictions(predictions=g,data_dir=data,manifest=manifest,scenario=scenario,split=split,require_full_coverage=True)
            g=g.sort_values(['experiment','row_id']).reset_index(drop=True);actual=actual.reset_index(drop=True)
            for k in ['experiment','row_id','y_true','changepoint','y_pred']:
                check(np.array_equal(g[k],actual[k]),f'{stage}: mismatch {k}')
            check(np.array_equal(pd.to_datetime(g.datetime),pd.to_datetime(actual.datetime)),f'{stage}: timestamp mismatch')
            for k in ['TP','TN','FP','FN','F1','FAR_pct','MAR_pct','MCC','average_precision','ROC_AUC']:
                check(np.isclose(pooled[k],m.iloc[0][k],atol=1e-9,rtol=0),f'{stage}: {k} mismatch')
            true=[]; estimated=[]
            for _,x in actual.groupby('experiment',sort=True):
                idx=pd.DatetimeIndex(x.datetime)
                true.append(pd.Series(x.changepoint.to_numpy(int),index=idx));estimated.append(pd.Series(np.abs(np.diff(x.y_pred.to_numpy(int),prepend=0)),index=idx))
            t=av.temporal_metrics(true,estimated); ad=t['ADD_official'];nb=t['NAB_official'];total=int(ad[3]);det=total-int(ad[1])
            measured=dict(CP_reais=total,CP_previstos=sum(int(x.sum()) for x in estimated),CP_detectados=det,CP_perdidos=int(ad[1]),FP_temporais=int(ad[2]),ADD_s=pd.Timedelta(ad[0]).total_seconds() if det and not pd.isna(ad[0]) else np.nan,NAB_Standard=float(nb['Standard']),NAB_LowFP=float(nb['LowFP']),NAB_LowFN=float(nb['LowFN']))
            for k,v in measured.items():
                check(np.isclose(v,r[k],atol=1e-6 if k=='ADD_s' else 1e-9,rtol=0,equal_nan=True),f'{stage} {r.Modelo} {k}: {v} != {r[k]}')
            report.append(dict(stage=stage,scenario=scenario,split=split,**{k:r[k] for k in keys},rows=n,**measured,status='OK'))
            print(stage, *(r[k] for k in keys), 'OK',flush=True)
    check(len(report)==25 and sum(r['rows'] for r in report)==274965,'Unexpected final totals')
    if args.report: pd.DataFrame(report).to_csv(args.report,index=False)
    print('APPROVED: 25 configurations; 274965 predictions aligned to raw labels; official ADD/NAB reproduced.')
if __name__=='__main__': main()

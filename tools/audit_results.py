"""Audit exported results, without accessing raw signals or training models."""
from pathlib import Path
import csv
import hashlib
import math

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, precision_recall_curve, auc, roc_auc_score,
    matthews_corrcoef, f1_score, confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[1]

def check(condition, message):
    if not condition:
        raise ValueError(message)

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

with (ROOT/'docs/result_provenance.csv').open(encoding='utf-8', newline='') as handle:
    provenance = list(csv.DictReader(handle))
check(len({r['path'] for r in provenance}) == len(provenance), 'Duplicate provenance paths')
for r in provenance:
    path = ROOT/r['path']
    check(path.is_file() and path.stat().st_size == int(r['bytes']), f'Missing/incorrect size: {path}')
    check(digest(path) == r['sha256'], f'Hash mismatch: {path}')
print(f'Exported products: {len(provenance)} hashes verified')

with (ROOT/'docs/sha256_scripts.csv').open(encoding='utf-8', newline='') as handle:
    scripts = list(csv.DictReader(handle))
for r in scripts:
    path = ROOT/'scripts_C2'/r['arquivo']
    check(digest(path) == r['sha256'], f'Historical script hash mismatch: {path}')
print(f'Historical scripts: {len(scripts)} hashes verified')

cases = [
    ('scenario_B/1_20_e','1_20_E',7661,10,7),
    ('scenario_B/1_29_b','1_29_B',7935,10,7),
    ('scenario_A/1_30_b','1_30_B',23801,5,34),
]
rows = configs = 0
for directory, stage, expected, n_configs, experiments in cases:
    path = ROOT/'results'/directory
    p = pd.read_csv(path/f'previsoes_avaliadas_SKAB_{stage}.csv', float_precision='round_trip')
    m = pd.read_csv(path/f'metricas_gerais_SKAB_{stage}.csv', float_precision='round_trip')
    keys = ['Modelo','Regime'] if 'Regime' in p.columns else ['Modelo']
    check(len(p) == expected*n_configs and len(m) == n_configs, f'{stage}: unexpected totals')
    check(not p.duplicated(keys+['experiment','row_id']).any(), f'{stage}: duplicated IDs')
    check(not m.duplicated(keys).any(), f'{stage}: duplicate metrics')
    base = None
    maxerr = 0.0
    for _, ref in m.iterrows():
        mask = np.ones(len(p),dtype=bool)
        for key in keys:
            mask &= p[key].eq(ref[key]).to_numpy()
        g = p.loc[mask].sort_values(['experiment','row_id']).reset_index(drop=True)
        check(len(g) == expected and g.experiment.nunique() == experiments, f'{stage}: coverage mismatch')
        identity = g[['experiment','row_id','datetime','y_true','changepoint']]
        if base is None:
            base = identity.copy()
        else:
            check(base.equals(identity), f'{stage}: identifiers/labels differ across models')
        y, pred, score = (g[c].to_numpy() for c in ['y_true','y_pred','y_score'])
        check(np.isin(y,[0,1]).all() and np.isin(pred,[0,1]).all() and np.isfinite(score).all(), f'{stage}: invalid data')
        if 'Limiar' in g:
            limit = g.Limiar.to_numpy()
            check(np.isfinite(limit).all() and np.allclose(limit, ref.Limiar, rtol=0, atol=1e-12), f'{stage}: threshold mismatch')
            check(np.array_equal(pred, (score>limit).astype(int)), f'{stage}: alarm mismatch')
        tn, fp, fn, tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
        pr, rc, _ = precision_recall_curve(y,score)
        measured = dict(TP=tp,TN=tn,FP=fp,FN=fn,F1=f1_score(y,pred),
                        FAR_pct=100*fp/(fp+tn),MAR_pct=100*fn/(fn+tp),
                        MCC=matthews_corrcoef(y,pred),average_precision=average_precision_score(y,score),
                        AUC_PR_trapezoidal=auc(rc,pr),ROC_AUC=roc_auc_score(y,score))
        for key, value in measured.items():
            err = abs(float(value)-float(ref[key]))
            maxerr = max(err,maxerr)
            check(math.isclose(value,ref[key],rel_tol=0,abs_tol=1e-9), f'{stage}: {ref.Modelo} / {key}: {value} != {ref[key]}')
    rows += len(p); configs += len(m)
    print(f'{stage}: {len(m)} configurations, {len(p)} predictions; max metric difference {maxerr:.3g}')
print(f'APPROVED: {configs} configurations, {rows} predictions. No model training.')
print('Scope: exported pointwise metrics and integrity. ADD/NAB and full pipeline execution are not independently reproduced.')

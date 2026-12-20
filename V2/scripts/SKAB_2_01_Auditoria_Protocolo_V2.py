"""SKAB C2 - Etapa 2.01. Audita o pacote comum sem ajustar modelos.
Uso: python SKAB_2_01_Auditoria_Protocolo_V2.py --package ZIP --root PASTA
"""
from pathlib import Path
import argparse, hashlib, json, zipfile, io, datetime
import pandas as pd

PREFIX = 'SKAB_V2_'
SPLIT = PREFIX+'B_split_manifest.csv'
CV = PREFIX+'internal_cv_manifest.csv'
OOF = PREFIX+'oof_experiment_manifest.csv'
LOCK = PREFIX+'protocol_lock.json'
NAMES = {'README.md', SPLIT, CV, OOF, LOCK, PREFIX+'B_split_summary.csv', PREFIX+'B_family_summary.csv', PREFIX+'internal_cv_summary.csv', PREFIX+'internal_cv_family_summary.csv'}
FOLDERS = ['00_protocolo_compartilhado_C1_C2','01_auditoria','02_preparacao_temporal','03_validacao_cruzada','04_normalizacao_e_janelas','05_otimizacao_hiperparametros','06_modelos_finais','07_calibracao_limiares','08_avaliacao_teste','09_interpretabilidade_XAI','10_robustez_e_incerteza','11_comparacao_C1_C2','12_resultados_consolidados','13_github_reprodutibilidade']

def sha(b): return hashlib.sha256(b).hexdigest()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--package', required=True, type=Path)
    p.add_argument('--root', type=Path, default=Path('/content/drive/MyDrive/Processamento_IA_Trabalho_C2'))
    a=p.parse_args()
    checks=[]
    def check(desc, ok):
        ok=bool(ok); checks.append({'verificacao':desc,'resultado':'OK' if ok else 'FALHA'})
        print(('OK    ' if ok else 'FALHA ')+desc)
        if not ok: raise ValueError('Auditoria interrompida: '+desc)
    root=a.root.resolve(); v1=root/'SKAB_V1_C2'; v2=root/'SKAB_V2_C2'
    check('Pasta V1 existente (nenhuma escrita nela)',v1.is_dir())
    check('V2 independente do V1',v2.resolve()==v2 and v1.resolve()!=v2.resolve())
    raw=a.package.read_bytes()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        check('ZIP com nove arquivos esperados, sem duplicatas',set(z.namelist())==NAMES and len(z.namelist())==len(NAMES))
        check('Integridade CRC do ZIP',z.testzip() is None)
        data={n:z.read(n) for n in sorted(NAMES)}
    lock=json.loads(data[LOCK])
    check('Identidade do protocolo e cenário',lock['protocol_version']=='SKAB_V2' and lock['scenario']=='B_V2' and lock['candidate_id']=='P01_00001')
    check('SHA-256 do manifesto de partições',sha(data[SPLIT])==lock['split_manifest_sha256'])
    check('SHA-256 do manifesto de CV',sha(data[CV])==lock['cv_manifest_sha256'])
    check('Unidade experimental e restrições do protocolo',lock['partition_unit']=='complete_experiment' and lock['cross_validation']['grouping_unit']=='experiment' and lock['cross_validation']['stratification']=='experimental_family' and lock['partition_changes_allowed'] is False and lock['test_based_optimization_allowed'] is False)
    def csv(n): return pd.read_csv(io.BytesIO(data[n]))
    s,c,o=csv(SPLIT),csv(CV),csv(OOF)
    check('Manifesto principal: 34 experimentos únicos',len(s)==34 and s.experiment.is_unique and s.notna().all().all())
    check('Identidade e famílias dos experimentos',s.protocol_version.eq('SKAB_V2').all() and s.scenario.eq('B_V2').all() and s.candidate_id.eq(lock['candidate_id']).all() and s.experiment.str.split('/').str[0].eq(s.family).all() and set(s.family)=={'other','valve1','valve2'})
    counts=['start_row','end_row_exclusive','n_samples','n_normal','n_anomaly','changepoints','anomaly_episodes']
    check('Contagens inteiras e não negativas',all(pd.api.types.is_integer_dtype(s[x]) for x in counts) and s[counts].ge(0).all().all())
    check('Intervalos completos e contagens de rótulos coerentes',s.start_row.eq(0).all() and s.end_row_exclusive.eq(s.n_samples).all() and s.n_samples.gt(0).all() and (s.n_normal+s.n_anomaly).eq(s.n_samples).all())
    check('Apenas treino e teste, com contagens esperadas',set(s.split)=={'train','test'} and len(s[s.split=='train'])==27 and len(s[s.split=='test'])==7)
    tr=s[s.split=='train']; te=s[s.split=='test']; tids=set(tr.experiment); eids=set(te.experiment)
    check('Treino e teste disjuntos',not tids & eids)
    check('Identidades dos experimentos iguais ao lock',tids==set(lock['training']['experiment_ids']) and eids==set(lock['test']['experiment_ids']))
    check('Totais por partição: observações, normais e anomalias',tuple(tr[['n_samples','n_normal','n_anomaly']].sum())==(29466,19163,10303) and tuple(te[['n_samples','n_normal','n_anomaly']].sum())==(7935,5171,2764) and lock['training']['observations']==29466 and lock['test']['observations']==7935 and lock['training']['normal']==19163 and lock['training']['anomaly']==10303 and lock['training']['experiments']==27 and lock['test']['experiments']==7)
    check('CV: três folds, 81 registros, somente treino',lock['cross_validation']['folds']==3 and set(c.fold)=={1,2,3} and len(c)==81 and set(c.experiment)==tids and set(c.cv_split)=={'train','validation'} and c.notna().all().all())
    base=s.set_index('experiment').sort_index(); seen=[]; cv_rows=[]
    for fold in [1,2,3]:
        f=c[c.fold==fold]; ft=f[f.cv_split=='train']; fv=f[f.cv_split=='validation']; ftids=set(ft.experiment); fvids=set(fv.experiment)
        check(f'Fold {fold}: 18 treino e 9 validação, sem sobreposição',len(ft)==18 and len(fv)==9 and not ftids & fvids and ftids|fvids==tids and not (ftids|fvids)&eids)
        check(f'Fold {fold}: metadados iguais ao manifesto principal',f.set_index('experiment')[base.columns].sort_index().equals(base.loc[sorted(tids)]))
        check(f'Fold {fold}: validação igual ao lock',fvids==set(lock['cross_validation']['validation_experiment_ids'][str(fold)]))
        check(f'Fold {fold}: três famílias em ambas as partes',set(ft.family)==set(fv.family)==set(s.family))
        seen.extend(fv.experiment)
        for role,g in [('train',ft),('validation',fv)]:
            cv_rows.append(dict(fold=fold,cv_split=role,experiments=len(g),observations=int(g.n_samples.sum()),normal=int(g.n_normal.sum()),anomaly=int(g.n_anomaly.sum())))
    check('Cada experimento de treino validado exatamente uma vez',len(seen)==27 and len(set(seen))==27 and set(seen)==tids)
    order=['fold','experiment']; expected_o=c[c.cv_split=='validation'].sort_values(order).reset_index(drop=True)
    check('Manifesto OOF corresponde exatamente às validações',set(o.columns)==set(c.columns) and o[c.columns].sort_values(order).reset_index(drop=True).equals(expected_o))
    def agg(df,groups,episodes=False):
        cols=dict(experiments=('experiment','size'),observations=('n_samples','sum'),normal=('n_normal','sum'),anomaly=('n_anomaly','sum'))
        if episodes: cols.update(changepoints=('changepoints','sum'),episodes=('anomaly_episodes','sum'))
        return df.groupby(groups,as_index=False).agg(**cols)
    def compare(name, actual, keys):
        given=csv(name); actual=actual.copy()
        if 'observations_pct' in given: actual['observations_pct']=100*actual.observations/actual.observations.sum()
        if 'anomaly_pct' in given: actual['anomaly_pct']=100*actual.anomaly/actual.observations
        ok=set(given.columns).issubset(actual.columns) and len(given)==len(actual)
        if ok:
            try:
                pd.testing.assert_frame_equal(actual[given.columns].sort_values(keys).reset_index(drop=True),given.sort_values(keys).reset_index(drop=True),check_dtype=False,check_exact=False,rtol=1e-9,atol=1e-9)
            except AssertionError: ok=False
        check('Resumo recalculado: '+name,ok)
    summary=agg(s,['split'],True)
    compare(PREFIX+'B_split_summary.csv',summary,['split'])
    compare(PREFIX+'B_family_summary.csv',agg(s,['split','family']),['split','family'])
    compare(PREFIX+'internal_cv_summary.csv',pd.DataFrame(cv_rows),['fold','cv_split'])
    compare(PREFIX+'internal_cv_family_summary.csv',agg(c,['fold','cv_split','family']),['fold','cv_split','family'])
    check('Histórico do teste registrado corretamente',lock['test']['previously_evaluated_in_V1'] is True and lock['test']['external_blind_test'] is False)
    # Só agora cria a nova estrutura; não sobrescreve protocolo diferente.
    protocol=v2/FOLDERS[0]
    frozen=dict(data); frozen['SKAB_V2_Particionamento_C1_C2.zip']=raw
    check('Destinos V2 sem links simbólicos',all(not (v2/f).is_symlink() for f in FOLDERS) and all(not (protocol/n).is_symlink() for n in frozen))
    check('Nenhum conflito com protocolo previamente armazenado',all(not (protocol/n).exists() or ((protocol/n).is_file() and (protocol/n).read_bytes()==b) for n,b in frozen.items()))
    for f in FOLDERS: (v2/f).mkdir(parents=True,exist_ok=True)
    for n,b in frozen.items():
        dest=protocol/n
        if not dest.exists():
            with dest.open('xb') as h: h.write(b)
    check('Cópias preservadas byte a byte',all((protocol/n).read_bytes()==b for n,b in frozen.items()))
    ts=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out=v2/FOLDERS[1]/('2_01_'+ts); out.mkdir()
    status={'etapa':'2.01','status':'AUDITORIA_ESTRUTURAL_OK','package_sha256':sha(raw),'protocolo_original_status':lock['status'],'C1_approval':lock['C1_approval'],'C2_approval':lock['C2_approval'],'professor_specific_approval':lock['professor_specific_approval'],'validacao_final_independente':False,'teste_previamente_avaliado_V1':True,'dados_brutos_auditados':False,'modelos_treinados':False,'proxima_etapa':'2.02 - Conferencia dos dados brutos contra manifestos','notas':['Aprovação do C2 e do professor permanece conforme lock original.','A auditoria de manifestos não substitui a auditoria dos dados brutos.','A divisão é retrospectiva e não constitui teste externo cego.']}
    rules={'status':'PROPOSTA_C2_A_CONFIRMAR','scenario':'B_V2','fit':'somente observações normais do treino de cada fold','janelas_treino':'somente janelas inteiramente normais, causais, sem cruzar experimentos ou gaps','preprocessamento':'ajustar transformações apenas no treino normal de cada fold','validacao':'usar experimentos completos do manifesto, preservar ordem temporal e rótulos para avaliação','selecao':'documentar qualquer uso de rótulos para selecionar hiperparâmetros ou limiares; distinguir de ajuste não supervisionado','teste':'não utilizar no ajuste, calibração ou seleção','cenario_A':'preservar V1, sem alteração nesta etapa','pendencia':'confirmar se validação cruzada interna atende à solicitação de validação final do professor'}
    def dump(n,obj): (out/n).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    dump('status_2_01.json',status); dump('regras_metodologicas_C2_V2.json',rules)
    pd.DataFrame(checks).to_csv(out/'auditoria_2_01.csv',index=False)
    summary.to_csv(out/'resumo_particoes_2_01.csv',index=False)
    pd.DataFrame(cv_rows).to_csv(out/'resumo_folds_2_01.csv',index=False)
    s[['experiment','family','split','original_split','n_samples','n_normal','n_anomaly']].to_csv(out/'experimentos_2_01.csv',index=False)
    o[['experiment','family','fold','cv_split']].to_csv(out/'folds_validacao_2_01.csv',index=False)
    pd.DataFrame([{'arquivo':n,'sha256':sha(b),'bytes':len(b)} for n,b in frozen.items()]).to_csv(out/'inventario_sha256_2_01.csv',index=False)
    archive=out/'Resultados_SKAB_2_01_Auditoria_Protocolo_V2.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f!=archive: z.write(f,f.name)
    print('\nRESUMO DAS PARTICOES\n'+summary.to_string(index=False))
    print('\nRESUMO DOS FOLDS\n'+pd.DataFrame(cv_rows).to_string(index=False))
    print('\nVerificacoes aprovadas:',len(checks))
    print('ATENCAO: dados brutos ainda nao auditados; aprovacoes pendentes conforme lock.')
    print('RESULTADOS:',archive)
    return archive

if __name__=='__main__': main()

"""Read-only reporting audit. No training, integration, imports of study drivers, or progress loop."""
import ast
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
LOCAL=ROOT/'section4-local-calibration-20261023-v1'
OLD=ROOT/'current-direct-coset-20261022-v1'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(name,v):(HERE/name).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def constant(tree,name):
    node=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
    return ast.literal_eval(node.value)
def xy(z):return [z.real,z.imag]

def main():
    # Hash every original retained file, including ignored outputs, before/after.
    original={p:sha(p) for base in (LOCAL,OLD) for p in base.rglob('*') if p.is_file()}
    protocol=read(OLD/'protocol.json');local_protocol=read(LOCAL/'PROTOCOL.json')
    summary=read(LOCAL/'calibration_summary.json');verified=read(LOCAL/'DELIVERY_VERIFICATION.json')
    tree=ast.parse((OLD/'run_study.py').read_text())
    patterns=constant(tree,'PATTERNS');positions=constant(tree,'POSITIONS');fresh=constant(tree,'FRESH')
    assert protocol['patterns']==local_protocol['patterns']==[list(p) for p in patterns]
    assert protocol['positions']==local_protocol['positions']==[[xy(z) for z in c] for c in positions]
    assert protocol['fresh_positions']==local_protocol['validation_positions']==[[xy(z) for z in c] for c in fresh]
    fit=[4*p+c for p in range(13) if p not in (1,6,8) for c in (0,1)]
    held=[i for i in range(52) if i not in fit]
    assert fit==protocol['train_complex'] and held==protocol['held_complex']
    assert fit+[i+52 for i in fit]==protocol['train_real']==local_protocol['train_real']
    assert held+[i+52 for i in held]==protocol['held_real']==local_protocol['held_real']
    assert len(fit)==20 and len(held)==32 and not set(fit)&set(held)
    # Execute only the existing pure prefactor function, not its module.
    node=next(n for n in ast.parse((OLD/'ensemble_adapter.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='engineering_factor')
    ns={};exec(compile(ast.Module(body=[node],type_ignores=[]),'<audited engineering_factor>','exec'),ns)
    factor=ns['engineering_factor']
    def entry(k,configs):
        p,c=divmod(k,4);pos=configs[c][:len(patterns[p])]
        return dict(k=k,pattern=p,configuration=c,operators=list(patterns[p]),positions=[xy(z) for z in pos],factor=xy(factor(patterns[p],configs[c])))
    def signature(k,configs):
        p,c=divmod(k,4);return tuple(zip(patterns[p],configs[c][:len(patterns[p])]))
    def point_set(indices,configs):
        return {z for k in indices for z in configs[k%4][:len(patterns[k//4])]}
    index_sets=dict(fit=fit,held=held,validation=list(range(52)))
    configs=dict(fit=positions,held=positions,validation=fresh)
    overlaps={}
    for a,b in [('fit','held'),('fit','validation'),('held','validation')]:
        aa={signature(k,configs[a]) for k in index_sets[a]};bb={signature(k,configs[b]) for k in index_sets[b]}
        shared=point_set(index_sets[a],configs[a])&point_set(index_sets[b],configs[b])
        overlaps[a+'__'+b]=dict(identical_ordered_operator_position_entries=len(aa&bb),
            shared_individual_positions=[xy(z) for z in sorted(shared,key=lambda z:(z.real,z.imag))],
            shared_position_count=len(shared))
    assert overlaps['fit__held']['shared_position_count']==8
    assert all(x['identical_ordered_operator_position_entries']==0 for x in overlaps.values())
    assert overlaps['fit__validation']['shared_position_count']==overlaps['held__validation']['shared_position_count']==0
    membership=dict(patterns=[list(p) for p in patterns],historical_configurations=[[xy(z) for z in c] for c in positions],
        fresh_configurations=[[xy(z) for z in c] for c in fresh],complex_index='k=4*p+c, zero based',
        real_order='Re entries k=0..51, then Im entries k+52',
        fit_complex=fit,held_complex=held,fit_real=protocol['train_real'],held_real=protocol['held_real'],
        validation_real=list(range(104)),counts=dict(fit_complex=20,held_complex=32,validation_complex=52,fit_real=40,held_real=64,validation_real=104),
        prefactors_historical=[[xy(factor(p,c)) for c in positions] for p in patterns],
        prefactors_fresh=[[xy(factor(p,c)) for c in fresh] for p in patterns],
        entries={name:[entry(k,configs[name]) for k in indices] for name,indices in index_sets.items()},
        overlaps=overlaps,independence='Disjoint complete entries and disjoint validation positions; no statistical independence follows for deterministic correlator probes. Original validation bank has already been inspected.')
    dump('MEMBERSHIP.json',membership)
    rows=[]
    for x in summary:
        rows_for_key=[v for v in verified['calibration'] if v['name']==x['name'] and v['L']==x['L']]
        assert len(rows_for_key)==1
        v=rows_for_key[0];r=dict(name=x['name'],L=x['L'],initial_theta='canonical zero vector',
            final_theta_source='section4-local-calibration-20261023-v1/calibration_summary.json: matching (name,L).theta',
            final_theta_sha256=hashlib.sha256(json.dumps(x['theta'],separators=(',',':')).encode()).hexdigest(),
            RMS_status='unrounded retained scalar findings, not newly recomputed from residual vectors')
        for family,before,after in [('fit40','initial_fit_RMS','fit_RMS'),('held64','initial_held_RMS','held_RMS'),('fresh104','initial_validation_RMS','validation_RMS')]:
            r[family]=dict(before=x[before],after=x[after],ratio_recomputed=x[after]/x[before])
        assert r['fit40']['ratio_recomputed']==x['fit_ratio']
        assert r['fresh104']['ratio_recomputed']==x['validation_ratio']==v['validation_ratio']
        # The original verifier re-evaluated the endpoint and norm: preserve
        # last-bit differences instead of claiming bitwise identity.
        difference=x['validation_RMS']-v['validation_RMS']
        assert math.isclose(x['validation_RMS'],v['validation_RMS'],rel_tol=1e-14)
        r['precleanup_verification_difference']=difference
        r['precleanup_verification_relative_difference']=difference/x['validation_RMS']
        aggregate_checks={}
        for stage,prefix,family_key,full_key,fresh_family_key,val_key in [
            ('before','initial_','initial_families','initial_full_RMS','initial_validation_families','initial_validation_RMS'),
            ('after','','final_families','full_RMS','validation_families','validation_RMS')]:
            fit_value=x[prefix+'fit_RMS'];held_value=x[prefix+'held_RMS']
            partition=math.sqrt((40*fit_value**2+64*held_value**2)/104)
            historical_families=math.sqrt(math.fsum(y['full_metric_squared_contribution'] for y in x[family_key].values()))
            fresh_families=math.sqrt(math.fsum(y['full_metric_squared_contribution'] for y in x[fresh_family_key].values()))
            assert math.isclose(partition,x[full_key],rel_tol=1e-14)
            assert math.isclose(historical_families,x[full_key],rel_tol=1e-14)
            assert math.isclose(fresh_families,x[val_key],rel_tol=1e-14)
            aggregate_checks[stage]=dict(full_historical_RMS_recorded=x[full_key],full_historical_RMS_from_partition=partition,
                full_historical_RMS_from_family_contributions=historical_families,fresh_RMS_from_family_contributions=fresh_families,
                scope='Internal scalar-aggregation consistency; not independent residual-level re-evaluation')
        r['aggregate_checks']=aggregate_checks;rows.append(r)
    dump('RECONCILED_SUMMARIES.json',rows)
    lines=['| X, L | Probe set (real coordinates) | Before RMS | After RMS | After / before |',
           '|---|---|---:|---:|---:|']
    latex=[]
    for r in rows:
        for key,label,symbol in [('fit40','Fitted on original positions (40)','F'),
                                 ('held64','Held on original positions (64)','H'),
                                 ('fresh104','Full fresh-position bank (104)','V')]:
            t=r[key]
            lines.append(f"| {r['name']}, {r['L']} | {label} | {t['before']:.9g} | {t['after']:.9g} | {t['ratio_recomputed']:.9f} |")
            latex.append('$'+r'\mathrm '+r['name']+','+str(r['L'])+'$ & $'+symbol+'$ & '+
                f"{t['before']:.8g} & {t['after']:.8g} & {t['ratio_recomputed']:.8f}"+r'\\')
    (HERE/'RECONCILED_TABLE.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (HERE/'table_rows.tex').write_text('\n'.join(latex)+'\n',encoding='utf-8')
    replacement=HERE/'APPENDIX_REPLACEMENT.tex'
    if replacement.exists():
        text=replacement.read_text()
        assert all(row in text for row in latex),'Proposed LaTeX table differs from the retained unrounded summaries.'
    expected=[LOCAL/'raw'/f'{n}_L{L}_fit.npz' for n in ('W','C') for L in (256,4096)]
    expected += [LOCAL/'raw/response_arrays.npz',OLD/'results/calibration/fits.json',
        OLD/'results/calibration/trajectories.npz',OLD/'results/fresh_validation/arrays.npz',
        OLD/'results/fresh_validation/results.json']
    missing=[p.relative_to(ROOT).as_posix() for p in expected if not p.exists()]
    datasets=[p.relative_to(ROOT).as_posix() for p in original if p.suffix.lower() in ('.npz','.npy','.pkl','.h5','.hdf5','.parquet')]
    deletion=read(LOCAL/'RAW_DATA_DELETION.json')
    deleted_fits=[f for f in deletion['files'] if f['path'].replace('\\','/') in [f'raw/{n}_L{L}_fit.npz' for n in ('W','C') for L in (256,4096)]]
    assert len(deleted_fits)==4 and not datasets
    source_paths=['current-direct-coset-20261022-v1/'+n for n in ('run_study.py','population.py','ensemble_adapter.py','calibration_study.py','validate_fits.py','write_report.py')]
    source_paths+=['section4-local-calibration-20261023-v1/'+n for n in ('reproduce.py','render_figures.py','verify_delivery.py','PROTOCOL.json','calibration_summary.json','DELIVERY_VERIFICATION.json','RAW_DATA_DELETION.json')]
    dump('AUDIT.json',dict(training_rerun=False,numerical_integration_rerun=False,experimental_settings_changed=False,
        residual_level_recomputation_executed=False,missing_records=missing,numerical_archives_found_in_either_study=datasets,
        deleted_fit_archives=deleted_fits,ratios_recomputed_from_unrounded_summaries=True,internal_aggregation_checks_pass=True,
        prior_verification_scope='Saved pre-cleanup verify_delivery.py explicitly re-evaluated final historical output vectors and final fresh104 RMS. It is reused execution evidence, not a new check.',
        causal_resolution='Held64 uses the complement on historical positions; fresh104 uses all patterns on different positions and denominator104. The appendix table juxtaposed a fresh104 ratio with held64 endpoints without displaying fresh104 endpoints.',
        fitting_exclusion_scope='For these four canonical-start reproduction cells, held coordinates are computed in full-bank calls but masked from loss, gradient, local solve, acceptance and stopping. Fresh bank never enters bounded_fit. No best-start or validation-based selection.',
        campaign_caveat='Original calibration_study.py also has separate matched-error-start controls that choose a starting gain from full104 historical error, including held64. Do not extend the canonical-start exclusion claim to those auxiliary starts.',
        sources=[dict(path=p,sha256=sha(ROOT/p)) for p in source_paths],
        original_files_preserved=all(p.exists() and sha(p)==h for p,h in original.items()),
        original_files_hashed=len(original)))
    assert all(p.exists() and sha(p)==h for p,h in original.items())
    print(json.dumps(dict(audit_complete=True,residual_recomputation=False,original_files_preserved=True,
        fit_held_fresh_real_counts=[40,64,104],C4096_held_ratio=rows[-1]['held64']['ratio_recomputed'],
        C4096_fresh_ratio=rows[-1]['fresh104']['ratio_recomputed'])))

if __name__=='__main__':main()

"""Precision-aware quotient-range test for the separately added alpha column.

Appending a large column changes a relative SVD threshold. Report the gain
rank at that SAME joint threshold, and separately test whether alpha leaves
the already resolved gain range. No parameter metric or observable whitening
is changed by the normalized column used only for this range diagnostic.
"""
import os
for _k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[_k]="1"
import json
import time
import sys
import numpy as np
from ensemble_adapter import sha
from run_study import DATA,freeze,jwrite
from population import PopulationBank
from direct_wzw_progress import progress_run


def finalize_joint(rows,arrays,task):
    for row in rows:
        if row['case']=='continuum':continue
        for n in ('W','C'):
            key=row['case']+'_'+n;answer=row['models'][n]['alpha_response']
            a=arrays[key+'_D']/np.sqrt(104);da=arrays[key+'_D_alpha']/np.sqrt(104)
            delta=(arrays[key+'_D_alpha_small_step']-arrays[key+'_D_alpha_large_step'])/np.sqrt(104)
            error=max(row['models'][n]['derivative_error_indicator'],float(np.linalg.norm(delta)),answer['full_column_order_change_norm'])
            singular=np.linalg.svd(np.column_stack([a,da]),compute_uv=False)
            threshold=max(1e-9,1e-9*singular[0],10*error)
            answer['Richardson_joint_SVD']=dict(singular_values=singular.tolist(),metric_alpha=1.,
                threshold=threshold,base_rank_at_same_threshold=int(np.sum(np.linalg.svd(a,compute_uv=False)>threshold)),
                augmented_rank_at_same_threshold=int(np.sum(singular>threshold)),
                uncertainty='conservative full-column two-step change; quotient test separately preserves independently resolved gain directions')
            task.advance()


def finalize_only():
    root=DATA/'geometry';rows=json.loads((root/'results.json').read_text())
    with np.load(root/'arrays.npz') as source:arrays=dict(source)
    with progress_run('Current W/C: joint alpha rank scale audit',
        'Use the same absolute threshold for base and appended SVD; no new physical integration',close_timeout=5) as reporter:
        connected=reporter.wait_connected(timeout=10)
        with reporter.task('Consistent joint-threshold rank comparisons',total=78,unit='columns') as task:finalize_joint(rows,arrays,task)
    jwrite(root/'results.json',rows)
    jwrite(root/'alpha_joint_audit.json',dict(source_sha256=sha(__file__),relay_connected=connected,relay_flush_ok=reporter.flush_ok))


def main():
    p=freeze();root=DATA/'geometry';rows=json.loads((root/'results.json').read_text())
    with np.load(root/'arrays.npz') as source:arrays=dict(source)
    start=time.perf_counter();records=[]
    jwrite(root/'alpha_refinement_protocol.json',dict(protocol_sha256=p['protocol_sha256'],source_sha256=sha(__file__),
        alpha_metric=1.,finite_differences=[.002,.001],column='Richardson (4*D_.001-D_.002)/3',
        gain_range='original resolved U; unchanged M=I, Omega=I/104',
        range_test='project normalized alpha column outside resolved U; threshold=max(1e-9,10 projected FD step change,10 projected order24/40 change)',
        normalization='range diagnostic only; does not rescale alpha in A or change optimizer metric',
        caution='two-step Richardson and observed integration changes are numerical diagnostics, not rigorous derivative error bounds'))
    with progress_run('Current W/C: alpha range precision control',
        'Separate joint-scale SVD rank from an actual added accessible direction',close_timeout=5) as reporter:
        connected=reporter.wait_connected(timeout=10)
        with reporter.task('Alpha columns and quotient-range precision',total=78,unit='columns') as task:
            for row in rows:
                if row['case']=='continuum':continue
                r=row['regulator'];L=np.inf if row['L']=='infinity' else row['L'];alpha=row['alpha']
                for n in ('W','C'):
                    key=row['case']+'_'+n;d=arrays[key+'_D'];u=arrays[key+'_U']
                    dlo=arrays[key+'_D_order24'];ul=np.linalg.svd(dlo/np.sqrt(104),full_matrices=False)[0][:,:u.shape[1]]
                    steps={}
                    for order in (24,40):
                        cols=[]
                        for h in (.002,.001):
                            plus=PopulationBank(n,r,alpha+h,L,order=order).evaluate()
                            minus=PopulationBank(n,r,alpha-h,L,order=order).evaluate()
                            cols.append((plus-minus)/(2*h*np.sqrt(104)))
                        steps[order]=cols
                    da=(4*steps[40][1]-steps[40][0])/3;dalow=(4*steps[24][1]-steps[24][0])/3
                    norm=float(np.linalg.norm(da));project=lambda x:x-u@(u.T@x)
                    residual=project(da);residual_low=dalow-ul@(ul.T@dalow)
                    denominator=max(norm,1e-300)
                    outside=float(np.linalg.norm(residual)/denominator) if norm else 0.
                    fd=float(np.linalg.norm(project(steps[40][1]-steps[40][0]))/denominator) if norm else 0.
                    qi=float(np.linalg.norm(residual-residual_low)/denominator) if norm else 0.
                    threshold=max(1e-9,10*fd,10*qi)
                    if np.isinf(L):added=False
                    else:added=bool(outside>threshold)
                    old=dict(row['models'][n]['alpha_response'].get('joint_scale_SVD_diagnostic',row['models'][n]['alpha_response']))
                    old['base_rank_at_same_joint_threshold']=int(np.sum(np.linalg.svd(d/np.sqrt(104),compute_uv=False)>old['augmented_threshold']))
                    old['interpretation']='joint relative-scale threshold; compare its base rank at the same threshold, not with the original gain rank'
                    answer=dict(alpha_metric=1.,column='two-step Richardson finite derivative of the unchanged finite-law mean',
                        derivative_norm=norm,gaussian_expected_zero=bool(np.isinf(L)),
                        quotient_outside_gain_range_fraction_of_column_norm=outside,
                        quotient_FD_step_change_fraction=fd,quotient_order_change_fraction=qi,
                        quotient_rank_threshold=threshold,adds_resolved_direction=added,
                        resolved_range_rank_after_alpha=int(u.shape[1]+added),
                        normalized_column_scope='range test only; alpha metric remains 1',
                        joint_scale_SVD_diagnostic=old,
                        full_column_FD_step_change_norm=float(np.linalg.norm(steps[40][1]-steps[40][0])),
                        full_column_order_change_norm=float(np.linalg.norm(da-dalow)))
                    row['models'][n]['alpha_response']=answer;records.append(dict(case=row['case'],name=n,**answer))
                    arrays[key+'_D_alpha_small_step']=steps[40][1]*np.sqrt(104)
                    arrays[key+'_D_alpha_large_step']=steps[40][0]*np.sqrt(104)
                    arrays[key+'_D_alpha']=da*np.sqrt(104)
                    arrays[key+'_D_alpha_order24']=dalow*np.sqrt(104)
                    arrays[key+'_alpha_quotient_displacement']=residual
                    task.advance()
            with reporter.task('Consistent joint-threshold rank comparisons',total=78,unit='columns') as joint_task:
                finalize_joint(rows,arrays,joint_task)
            jwrite(root/'alpha_response_refined.json',records);jwrite(root/'results.json',rows)
            np.savez_compressed(root/'arrays.npz',**arrays)
    jwrite(root/'alpha_refinement_lifecycle.json',dict(seconds=time.perf_counter()-start,relay_connected=connected,relay_flush_ok=reporter.flush_ok))


if __name__=='__main__':
    if '--finalize-only' in sys.argv:finalize_only()
    else:main()

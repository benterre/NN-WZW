"""Convergence refinements and TT width structure from this freshly run study."""
import os
for _k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[_k]="1"
import json
import numpy as np
from fractions import Fraction as F
from ensemble_adapter import sha,HERE,CURRENT,models
from run_study import DATA,freeze,jwrite
from population import PopulationBank
from direct_wzw_progress import progress_run


def main():
    p=freeze();rows=json.loads((DATA/'geometry/results.json').read_text())
    with np.load(DATA/'geometry/arrays.npz') as d:arrays=dict(d)
    extra=[];tt=[]
    with progress_run('Current W/C: final scientific convergence audits',
        'Frozen direction at smaller steps; exact TT inverse-width coefficient vectors',close_timeout=5) as reporter:
        connected=reporter.wait_connected(timeout=10)
        with reporter.task('Refine the frozen extra C direction',total=3,unit='cases') as task:
            for label in ('continuum','symmetric_L256_a0','symmetric_L4096_a0'):
                row=next(x for x in rows if x['case']==label);r=row['regulator'];L=np.inf if row['L']=='infinity' else row['L']
                b=PopulationBank('C',r,row['alpha'],L,order='continuum' if label=='continuum' else 40)
                eta=arrays[label+'_extra_C_parameter_direction'];v=arrays[label+'_extra_C_observable_direction'];uw=arrays[label+'_W_U']
                scale=np.linalg.norm(eta);canonical=b.evaluate();tests=[]
                for h in (1e-3,1e-4,1e-5,1e-6,1e-7,1e-8):
                    plus=b.evaluate(h*eta/scale);minus=b.evaluate(-h*eta/scale)
                    actual=(plus-canonical)/np.sqrt(104);central=(plus-minus)/(2*np.sqrt(104));linear=h/scale*v
                    tests.append(dict(theta_norm=h,
                        relative_forward_linearization_error=float(np.linalg.norm(actual-linear)/np.linalg.norm(linear)),
                        relative_centered_derivative_error=float(np.linalg.norm(central-linear)/np.linalg.norm(linear)),
                        actual_fraction_outside_W=float(np.linalg.norm(actual-uw@(uw.T@actual))**2/(actual@actual)),
                        actual_RMS_displacement_norm=float(np.linalg.norm(actual))))
                row['extra_C_direction']['refined_shrinking_tests']=tests;extra.append(dict(case=label,tests=tests));task.advance()
        with reporter.task('TT coefficient-vector and width structure',total=36,unit='cells') as task:
            for r in p['regulators']:
                source=DATA/'tt_diagnostic'/f'{r}_normalized_coefficients.npz'
                with np.load(source) as high:
                    pairs=high['positions'];factor=(10/9)*(pairs[:,0]-pairs[:,1])**4
                    for n in ('W','C'):
                        coefficients=high[n+'_Q_coefficients'];low=[]
                        for i in range(80):
                            with np.load(DATA/'tt_diagnostic'/f'{r}_pair{i:02d}.npz') as saved:low.append(saved[n+'_q24'])
                        low=np.stack(low,axis=-1)*factor[None,None,:]
                        for ai,a in enumerate(p['alpha_centres']):
                            c=coefficients[:,ai];clow=low[:,ai]
                            rms=lambda x:float(np.sqrt(np.mean(abs(x)**2)))
                            norms=np.array([rms(v[:64]) for v in c]);error=np.array([rms(v[:64]) for v in c-clow])
                            threshold=np.maximum(1e-9,10*error);active=np.where(norms>threshold)[0]
                            lead=next((int(k) for k in active if k>0),None)
                            corrections=[np.polynomial.polynomial.polyval(1/L,c)-c[0] for L in (256,4096)]
                            effective=float(np.log(rms(corrections[0][:64])/rms(corrections[1][:64]))/np.log(16))
                            tt.append(dict(name=n,regulator=r,alpha=a,coefficient_primary_RMS=norms,
                                coefficient_validation_RMS=[rms(v[64:]) for v in c],coefficient_order_change_RMS=error,
                                coefficient_thresholds=threshold,resolved_leading_width_power=lead,
                                exact_source_degree_upper_bound=len(c)-1,resolved_max_degree=int(active[-1]),
                                effective_256_to_4096_width_power=effective,
                                coefficient_status='source-derived current finite-neuron polynomial; radial values numerical, not a fit or archived-array replay'))
                            task.advance()
        finish_post(p,rows,extra,tt,reporter)
    jwrite(DATA/'final_scientific_audit_lifecycle.json',dict(source_sha256=sha(__file__),relay_connected=connected,relay_flush_ok=reporter.flush_ok))


def finish_post(p,rows,extra,tt,reporter):
    jwrite(DATA/'geometry/results.json',rows)
    jwrite(DATA/'geometry/extra_direction_refinement.json',dict(source_sha256=sha(__file__),cases=extra,
        scope='same frozen directions; smaller perturbations check curvature and rounding floor; no direction or target reoptimization'))
    jwrite(DATA/'bias/TT_width_structure.json',tt)
    from conditional_noise import coefficients as cartan_coefficients
    model=models();co={n:cartan_coefficients(m) for n,m in model.items()};ratio=co['C'][1]/co['W'][1]
    from shared_coefficients import compile_observable
    from dag_engine import compile_dag,evaluate_dag
    from radial_cache import CachedRadialEvaluator
    m=model['W'];sid=next(s for k,s in m['fields'] if k=='s');gid=next(s for k,s in m['fields'] if k=='g')
    phi={(('s',sid,0),):(F(1),F(0))};beta={(('p',gid,0),):(F(1),F(0))};gamma={(('q',gid,0),):(F(1),F(0))}
    ops=[([phi,phi,beta,gamma],(1.33-.14j,.79+.24j,.36+.08j,-.11-.05j)),
         ([phi,phi],(1.33-.14j,.79+.24j)),([beta,gamma],(.36+.08j,-.11-.05j))]
    graphs=[compile_dag(compile_observable(o,m['lambdas'],sharing='shared',ghost_convention='draft',scalar_phases='shared')) for o,z in ops]
    evaluated={}
    with reporter.task('Current shared-feature mixed moment',total=6,unit='integrals') as task:
        for order in (24,40):
            for i,(o,z) in enumerate(ops):
                ev=CachedRadialEvaluator([0.,.5,1.],z,ir=.01,uv=1000.,epsilon=p['epsilons']['symmetric'],regulator='symmetric',order=order,max_cache_bytes=16*1024**2)
                evaluated[order,i]=np.asarray(evaluate_dag(graphs[i],ev)[0],complex);task.advance()
    mechanism=[]
    for ai,alpha in enumerate((0.,.5,1.)):
        gaussian_product=evaluated[40,1][0,ai]*evaluated[40,2][0,ai]
        values=[]
        for L in (256,4096):
            connected=np.polynomial.polynomial.polyval(1/L,evaluated[40,0][:,ai])-gaussian_product
            values.append(dict(L=L,connected=connected,L_times_connected=L*connected))
        mechanism.append(dict(alpha=alpha,Gaussian_factorization_error=abs(evaluated[40,0][0,ai]-gaussian_product),
            finite_values=values,source_inverse_L_coefficient=evaluated[40,0][1,ai],
            coefficient_order_change=abs(evaluated[40,0][1,ai]-evaluated[24,0][1,ai])))
    jwrite(DATA/'mixed_feature_mechanism.json',dict(source_sha256=sha(__file__),regulator='symmetric',positions=ops[0][1],
        fields=dict(scalar_xi=sid,p_equals_minus_beta=gid,q_equals_minus_gamma=gid,scalar_lambda=float(m['lambdas'][sid])),
        definition='E[xi1 xi2 p3 q4]-E[xi1 xi2]E[p3 q4]; current shared-frequency law; full finite-neuron expectation',
        scope='one existing direct scalar/ghost example of shared-neuron corrections; not full-bank covariance or a new presentation',results=mechanism))
    paired=[]
    for L in (256,4096):
        for alpha in (0.,.5,1.):
            path=DATA/'radial_sampling'/f'R3_L{L}_a{alpha:g}.npz'
            with np.load(path) as values:
                for rep in range(4):
                    w=values[f'W_residual radial_repeat{rep}'];c=values[f'C_residual radial_repeat{rep}']
                    error=(c-c.mean())-ratio*(w-w.mean())
                    paired.append(dict(L=L,alpha=alpha,replicate=rep,
                        maximum_centered_scaling_residual=float(np.max(abs(error))),
                        relative_residual_norm=float(np.linalg.norm(error)/max(np.linalg.norm(c-c.mean()),1e-300))))
    jwrite(DATA/'radial_sampling/coefficient_audit.json',dict(source_sha256=sha(__file__),
        actual_readout_coefficients={n:dict(a=v[0],b=v[1]) for n,v in co.items()},
        current_b_C_over_b_W=ratio,predicted_residual_variance_ratio=abs(ratio)**2,
        paired_checks=paired,scope='specified canonical Cartan residual-radial estimator; common radii; not raw-network or whole-bank variance'))
    # One-off comparison/data-generation overhead is separate from controlled
    # per-task timings. Concurrent integration wall times are not additive.
    seen={}
    for name in ('integrate_historical.log','integrate_historical_resume.log'):
        raw=(HERE/name).read_bytes()
        log=raw.decode('utf-16' if raw[:2] in (b'\xff\xfe',b'\xfe\xff') else 'utf-8-sig',errors='replace')
        for line in log.splitlines():
            start=line.find('{"bank":')
            if start<0:continue
            try:record=json.JSONDecoder().raw_decode(line[start:])[0]
            except json.JSONDecodeError:continue
            if 'pattern' in record:
                key=(record['bank'],record['regulator'],tuple(record['pattern']),record['g'])
                seen[key]=record['seconds']
    lifecycle={}
    for name in ('last_integrate_fresh.json','tt_diagnostic/lifecycle.json','geometry/lifecycle.json',
                 'geometry/alpha_refinement_lifecycle.json','bias/lifecycle.json','calibration/lifecycle.json'):
        value=json.loads((DATA/name).read_text());lifecycle[name]=value.get('seconds')
    archived={}
    for directory in ('tt_gaussian_relative_optimum_20261020','tt_manuscript_heatmaps_20261021_v1'):
        path=CURRENT/directory/'status.json'
        archived[directory]=dict(source_sha256=sha(path),source=str(path),status=json.loads(path.read_text()),
            classification='imported current phase record, not newly executed production timing')
    jwrite(DATA/'study_overhead.json',dict(source_sha256=sha(__file__),
        historical_position_completed_configurations=len(seen),
        historical_position_sum_recorded_integration_seconds=sum(seen.values()),
        stage_elapsed_seconds=lifecycle,archived_current_search_render_records=archived,
        scope='shared alpha comparison, derivative and validation data/analysis overhead; not a new epsilon or exhaustive alpha search',
        caveat='several data-generation/analysis workers ran concurrently; these elapsed worker costs cannot be summed into wall time or used as controlled W/C ratios; prototype failures excluded'))


if __name__=='__main__':main()

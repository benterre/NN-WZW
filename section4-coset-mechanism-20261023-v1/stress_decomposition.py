"""Reconstruct the Section 4 diagnostic from the unchanged current evaluators.

No original collaborator script/results were supplied. This is a new audit,
not a reproduction of unavailable software. CPU only. Raw outputs are disposable;
the summary and source hashes retain the findings and regeneration provenance.
"""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_key]='1'
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction as F
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
CURRENT=ROOT/'width-alpha-analysis/reciprocal-coset-analysis'
sys.path[:0]=[str(ROOT),str(CURRENT)]
from models import build_models, common_parent, complex_poly, content_hash, ExactWick, add, scale
from shared_coefficients import compile_observable
from gaussian_paths import GaussianReadoutEvaluator
from figure_studio.tt_biphase import configuration
from direct_wzw_progress import progress_run

PROTOCOL=json.loads((ROOT/'current-direct-coset-20261022-v1/protocol.json').read_text())
REGULATORS=tuple(PROTOCOL['epsilons'])
CHANNELS=('WW','PP','PD','DP','DD','CC','RR','CR','RC')
REFERENCE={k:F(9,10) if k in ('WW','CC','RR','CR','RC') else F(5,2) if k=='PP' else F(8,5) for k in CHANNELS}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rms(x,axis=None):
    x=np.asarray(x);s=np.max(abs(x),axis=axis,keepdims=True)
    a=np.sqrt(np.mean(abs(x/np.where(s>0,s,1))**2,axis=axis,keepdims=True))*s
    return np.squeeze(a,axis=axis) if axis is not None else float(a.item())
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    def convert(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        if isinstance(v,complex):return [v.real,v.imag]
        if isinstance(v,F):return str(v)
        raise TypeError(type(v).__name__)
    path.write_text(json.dumps(value,default=convert,indent=2,allow_nan=False)+'\n')

@lru_cache(None)
def readouts():
    p=common_parent();w=build_models()['A23']
    real={'W':{m:c[0] for m,c in w['stress'].items()},'P':p['stress_real'],
          'D':p['sector3_stress_real'],'R':p['sector2_stress_real']}
    real['C']=add(real['P'],scale(real['D'],F(-1)))
    real['Delta']=add(real['C'],scale(real['R'],F(-1)))
    assert not add(real['C'],scale(real['P'],F(-1)),real['D'])
    assert complex_poly(real['C'])==build_models()['B23']['stress']
    compiled={k:compile_observable([complex_poly(real[k[0]]),complex_poly(real[k[1]])],
              w['lambdas'] if k=='WW' else p['lambdas'],sharing='shared',
              ghost_convention='draft',scalar_phases='shared') for k in CHANNELS}
    check=defaultdict(lambda:(F(0),F(0)))
    for k,s in (('CC',1),('PP',-1),('PD',1),('DP',1),('DD',-1)):
        for group,c in compiled[k].expression.items():
            old=check[group];check[group]=(old[0]+s*c[0],old[1]+s*c[1])
    assert not any(v!=(0,0) for v in check.values())
    return real,compiled

def pole_spectrum(left,right,lambdas):
    """Independent exact cross-Wick contractions, grouped by elementary pole orders."""
    wick=ExactWick(lambdas)
    @lru_cache(None)
    def rec(a,b):
        if not a:return {():F(1)} if not b else {}
        if len(a)!=len(b):return {}
        acc=defaultdict(F)
        for i,other in enumerate(b):
            c,n=wick.contraction(a[0],other)
            if c:
                for poles,v in rec(a[1:],b[:i]+b[i+1:]).items():
                    acc[tuple(sorted(poles+(n,)))]+=c*v
        return dict(acc)
    acc=defaultdict(F)
    for a,c in left.items():
        for b,d in right.items():
            for poles,v in rec(a,b).items():acc[poles]+=c*d*v
    return {k:v for k,v in acc.items() if v}

def uv_weights(n):
    return F(n*math.comb(2*n,n),4**n),F(2*math.comb(2*n-2,n-1),4**(n-1))

def exact_audit():
    real,compiled=readouts();p=common_parent();w=build_models()['A23'];spectra={};weights={}
    for k in CHANNELS:
        sp=pole_spectrum(real[k[0]],real[k[1]],w['lambdas'] if k=='WW' else p['lambdas'])
        assert all(sum(poles)==4 for poles in sp)
        n0=sum(sp.values());assert n0==REFERENCE[k],(k,sp,n0)
        U=sum(c*sum(uv_weights(n)[0] for n in poles) for poles,c in sp.items())/n0
        V=sum(c*sum(uv_weights(n)[1] for n in poles) for poles,c in sp.items())/n0
        spectra[k]={str(k):str(v) for k,v in sp.items()};weights[k]=dict(N0=n0,U=U,V=V)
    for k,(u,v) in {'WW':(F(85,48),F(35,12)),'PP':(F(63,16),F(41,4)),'CC':(F(863,144),F(1391,60))}.items():
        assert weights[k]['U']==u and weights[k]['V']==v,(k,weights[k])
    for coeff in ('U','V'):
        assert F(9,10)*weights['CC'][coeff]==F(5,2)*weights['PP'][coeff]-F(8,5)*(weights['PD'][coeff]+weights['DP'][coeff]-weights['DD'][coeff])
    components={}
    for name in ('W','P'):
        blocks={'scalar_quadratic':{m:c for m,c in real[name].items() if len(m)==2 and all(a[0]=='s' for a in m)},
                'ghost':{m:c for m,c in real[name].items() if any(a[0]!='s' for a in m)},
                'background':{m:c for m,c in real[name].items() if len(m)==1 and m[0][0]=='s'}}
        components[name]={k:sum(pole_spectrum(v,v,w['lambdas'] if name=='W' else p['lambdas']).values()) for k,v in blocks.items()}
    delta_checks={k:sum(pole_spectrum(real['Delta'],real[k],p['lambdas']).values()) for k in ('C','R','Delta','D','P')}
    assert all(x==0 for x in delta_checks.values())
    return dict(polynomial_C_equals_P_minus_D=True,compiled_CC_identity_exact=True,
        Delta_polynomial_nonzero=bool(real['Delta']),Delta_monomials=len(real['Delta']),
        continuum_Delta_contractions=delta_checks,pole_spectra=spectra,weights=weights,
        parent_components=components,readout_hashes={k:content_hash(v) for k,v in real.items()},
        compiled_hashes={k:content_hash(v.expression) for k,v in compiled.items()})

def gaussian_values(pairs,regulator,epsilon,uv=1000.,order=80):
    _,compiled=readouts();values=np.zeros((len(CHANNELS),len(pairs)),complex)
    for i,pair in enumerate(pairs):
        ev=GaussianReadoutEvaluator(pair,ir=.01,uv=uv,epsilon=epsilon,regulator=regulator,order=order)
        for j,k in enumerate(CHANNELS):values[j,i]=ev.evaluate(compiled[k])*(pair[0]-pair[1])**4
    return values

def gaussian_audit(out,count,progress):
    pairs=np.r_[configuration()[1]['disk_primary'],configuration()[1]['disk_validation']]
    if count:pairs=pairs[:count]
    result={};exact=exact_audit();radius=abs(pairs[:,0]-pairs[:,1]);cut=min(64,len(pairs))
    original=json.loads((CURRENT/'tt_gaussian_relative_optimum_20261020/protocol.json').read_text())
    origpairs=np.array([[complex(*z) for z in p] for p in original['primary_positions']])
    banks=dict(seed=configuration()[0]['seed'],primary=64,validation=16,
        primary_exact_equal=bool(np.array_equal(configuration()[1]['disk_primary'],origpairs)),
        maximum_coordinate_change=float(np.max(abs(configuration()[1]['disk_primary']-origpairs))))
    with progress.task('Gaussian stress decomposition',total=3,unit='regulators') as task:
        for regulator in REGULATORS:
            eps=PROTOCOL['epsilons'][regulator]
            low=gaussian_values(pairs,regulator,eps,order=56)
            prod=gaussian_values(pairs,regulator,eps,order=80)
            edge=gaussian_values(pairs,regulator,eps,uv=4000.,order=80)
            delta=prod-np.array([float(REFERENCE[k]) for k in CHANNELS])[:,None]
            edgedelta=edge-np.array([float(REFERENCE[k]) for k in CHANNELS])[:,None]
            first=np.zeros_like(delta)
            for j,k in enumerate(CHANNELS):
                w=exact['weights'][k]
                # Ordered infinite-endpoint expansion; R2 has an additional exact
                # smooth-IR kernel contribution, rather than the symmetric V term.
                first[j]=-float(w['N0'])*eps*(float(w['U'])/radius+(float(w['V'])*radius if regulator=='symmetric' else 0))
                if regulator=='smooth-ir':
                    # Its IR-notch first nonzero term is O(epsilon^2) for pole 1;
                    # the displayed linear approximation is the exponential one.
                    pass
            d={k:delta[j,:cut] for j,k in enumerate(CHANNELS)};dc=d['CC'];den=np.mean(abs(dc)**2)
            cs={'PP':d['PP'],'minus_PD':-d['PD'],'minus_DP':-d['DP'],'DD':d['DD']}
            shares={k:float(np.mean(np.real(np.conj(dc)*v))/den) for k,v in cs.items()}
            stats={}
            for j,k in enumerate(CHANNELS):
                r1=rms(delta[j,:cut]-first[j,:cut])/rms(delta[j,:cut])
                r2=rms(delta[j,:cut]-edgedelta[j,:cut])/rms(delta[j,:cut])
                r3=rms(edgedelta[j,:cut]-first[j,:cut])/rms(edgedelta[j,:cut])
                stats[k]=dict(absolute_RMS=rms(delta[j,:cut]),relative_RMS=rms(delta[j,:cut])/float(REFERENCE[k]),
                    validation_relative_RMS=rms(delta[j,64:])/float(REFERENCE[k]) if len(pairs)>64 else None,
                    complex_mean=prod[j,:cut].mean(),order_change_RMS=rms(prod[j,:cut]-low[j,:cut]),
                    first_order_RMS=rms(first[j,:cut]),edge_suppressed_RMS=rms(edgedelta[j,:cut]),
                    r1=r1,r2=r2,r3=r3,F1=1-r1*r1,F2=1-r2*r2,F3=1-r3*r3)
            Ddelta=prod[5]+prod[6]-prod[7]-prod[8]
            DeltaR=prod[7]-prod[6];RDelta=prod[8]-prod[6]
            reconstruction=prod[1]-prod[2]-prod[3]+prod[4]
            assert rms(reconstruction-prod[5])<1e-9
            assert rms(prod[2]-prod[3])<1e-9
            ec_ep=stats['CC']['relative_RMS']/stats['PP']['relative_RMS']
            result[regulator]=dict(epsilon_B=eps,statistics=stats,signed_projection_shares=shares,
                share_sum=sum(shares.values()),orthogonality_defect_RMS=rms(d['PD']-d['DD']),
                regrouping_residual_RMS=rms(dc-((d['PP']-d['DD'])-2*(d['PD']-d['DD']))),
                reconstruction_RMS=rms(reconstruction-prod[5]),PD_DP_RMS=rms(prod[2]-prod[3]),
                quotient_mixed_identity_RMS=rms(prod[5]-prod[6]-Ddelta-DeltaR-RDelta),
                DeltaDelta_RMS=rms(Ddelta[:cut]),DeltaR_RMS=rms(DeltaR[:cut]),RDelta_RMS=rms(RDelta[:cut]),
                relative_amplification_C_over_P=ec_ep,
                amplitude_ratio_C_over_P=stats['CC']['absolute_RMS']/stats['PP']['absolute_RMS'],
                factorization_residual=ec_ep-(2.5/.9)*stats['CC']['absolute_RMS']/stats['PP']['absolute_RMS'])
            np.savez_compressed(out/'raw'/f'gaussian_{regulator}.npz',positions=pairs,production=prod,
                low=low,edge_suppressed=edge,first_order_delta=first)
            task.advance()
    # Four bounded endpoint controls. No claim of a uniform limit; IR stays fixed.
    endpoints=[]
    with progress.task('Bounded endpoint controls',total=5,unit='settings') as task:
        for f in (1.,.5,.25,.125):
            e=PROTOCOL['epsilons']['exponential']*f
            v=gaussian_values(pairs,'exponential',e,uv=4000/f)
            endpoints.append(dict(f=f,epsilon_B=e,uv=4000/f,epsilon_times_uv=e*4000/f,
                relative_RMS={k:rms(v[j,:cut]-float(REFERENCE[k]))/float(REFERENCE[k]) for j,k in enumerate(CHANNELS)}))
            task.advance()
        zero=gaussian_values(pairs,'exponential',0.,uv=1000.)
        zero_stats={k:rms(zero[j,:cut]-float(REFERENCE[k]))/float(REFERENCE[k]) for j,k in enumerate(CHANNELS)}
        task.advance()
    return dict(exact=exact,bank=banks,regulators=result,endpoint_path=endpoints,epsilon_zero_fixed_annulus=zero_stats,
        edge_definition='same epsilon and IR=0.01, UV=4000; new supplementary definition, unavailable collaborator code not reproduced',
        norm='sqrt(mean(abs(complex normalized N residual)**2)); primary and validation kept separate',
        first_order_scope='ordered kernel/infinite-endpoint expansion, not finite-hard-annulus Taylor; R2 linear term equals R1, notch enters at higher order')

@lru_cache(None)
def graphs():
    from dag_engine import compile_dag
    _,c=readouts()
    return tuple(compile_dag(c[k]) for k in ('WW','CC'))

def integrate_pair(job):
    regulator,index,alphas,orders=job
    from dag_engine import evaluate_dag
    from radial_cache import CachedRadialEvaluator
    pair=configuration()[1]['disk_primary'][index];values=[];indicators=[]
    for order in orders:
        ev=CachedRadialEvaluator(alphas,pair,ir=.01,uv=1000.,epsilon=PROTOCOL['epsilons'][regulator],
            regulator=regulator,order=order,max_cache_bytes=48*1024**2)
        v=[];a=[]
        for graph in graphs():
            coef,detail=evaluate_dag(graph,ev)
            v.append(np.asarray(coef*(10/9)*(pair[0]-pair[1])**4,complex))
            a.append(np.asarray(detail['roundoff_indicator']*(10/9)*abs(pair[0]-pair[1])**4,float))
        values.append(v);indicators.append(a)
    return regulator,index,values,indicators

def grid_audit(out,smoke,workers,progress):
    protocol=json.loads((CURRENT/'tt_coset_pool_comparison_20261020/protocol.json').read_text())
    alpha=np.array([0.,7/15,1.]) if smoke else np.asarray(protocol['alpha'])
    widths=np.array([256,4096]) if smoke else np.asarray(protocol['widths'],dtype=np.int64)
    count=2 if smoke else 64
    jobs=[(r,i,alpha,(24,40)) for r in REGULATORS for i in range(count)]
    out_raw=out/'raw';out_raw.mkdir(exist_ok=True)
    with progress.task('Reconstruct missing TT coefficient cells',total=len(jobs),unit='pairs') as task:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for future in as_completed([pool.submit(integrate_pair,j) for j in jobs]):
                r,i,v,a=future.result()
                np.savez_compressed(out_raw/f'finite_{r}_{i:02}.npz',
                    **{f'{name}_{o}':v[oi][mi] for oi,o in enumerate((24,40)) for mi,name in enumerate(('W','C'))},
                    **{f'{name}_indicator_{o}':a[oi][mi] for oi,o in enumerate((24,40)) for mi,name in enumerate(('W','C'))})
                task.advance()
    from render_manuscript_tt_heatmaps import optimal_sets
    summary={};finite=[]
    for r in REGULATORS:
        bank={}
        for name in ('W','C'):
            high=[];low=[];indicator=[]
            for i in range(count):
                with np.load(out_raw/f'finite_{r}_{i:02}.npz') as d:
                    high.append(d[f'{name}_40']);low.append(d[f'{name}_24'])
                    indicator.append(d[f'{name}_indicator_24']+d[f'{name}_indicator_40'])
            high=np.stack(high,axis=-1);low=np.stack(low,axis=-1);indicator=np.stack(indicator,axis=-1)
            uncertainty=abs(high-low)+indicator
            E=np.empty((len(alpha),len(widths)));sens=np.empty_like(E)
            for j,L in enumerate(widths):
                q=np.polynomial.polynomial.polyval(1/L,high)
                u=np.polynomial.polynomial.polyval(1/L,uncertainty)
                E[:,j]=rms(q-1,axis=-1);sens[:,j]=rms(u,axis=-1)+128*np.finfo(float).eps*np.maximum(1.,E[:,j])
            opt=optimal_sets(E,sens,alpha);bank[name]=dict(E=E,sens=sens,**opt)
            order=np.sort(E,axis=0);runner=order[1]-order[0]
            # Explicitly export each set, not just interval endpoints.
            np.savez_compressed(out_raw/f'grid_{name}_{r}.npz',alpha=alpha,L=widths,E=E,sensitivity=sens,
                runner_up_gap=runner,Q_coefficients=high,**opt)
            stars=opt['alpha_star'];valid=stars[np.isfinite(stars)]
            summary[f'{r}_{name}']=dict(shape=list(E.shape),missing_or_nonfinite=int((~np.isfinite(E)).sum()),
                sampled_minimizer_range=[float(valid.min()),float(valid.max())] if len(valid) else None,
                unique_resolved_widths=int(opt['unique_resolved'].sum()),exact_tied_widths=int((opt['exact_minimizer_mask'].sum(axis=0)>1).sum()),
                minimum_runner_up_gap=float(runner.min()),minimum_runner_up_location_L=int(widths[np.argmin(runner)]),
                near_5percent_set_size_range=[int(opt['near_optimal_mask'].sum(axis=0).min()),int(opt['near_optimal_mask'].sum(axis=0).max())])
            for L in (256,4096):
                a=PROTOCOL['tt_optimal_imports'][r][name][str(L)]['alpha']
                ai=int(np.argmin(abs(alpha-a)))
                if not smoke:assert abs(alpha[ai]-a)<1e-12
                for ai in sorted(set([ai,int(np.argmin(abs(alpha)))])):
                    reg=high[0,ai]-1;total=np.polynomial.polynomial.polyval(1/L,high[:,ai])-1
                    width=total-reg
                    interference=float(2*np.mean(np.real(np.conj(reg)*width)))
                    finite.append(dict(regulator=r,presentation=name,L=L,alpha=float(alpha[ai]),
                        reg_RMS=rms(reg),width_RMS=rms(width),total_RMS=rms(total),interference=interference,
                        sum_of_squares_residual=rms(total)**2-rms(reg)**2-rms(width)**2-interference))
        w,c=bank['W'],bank['C'];gap=c['E']-w['E'];margin=gap-w['sens']-c['sens'];ij=np.unravel_index(np.argmin(gap),gap.shape)
        positive=margin>0;negative=gap+w['sens']+c['sens']<0;ties=gap==0
        optimized_gap=c['minimum_error']-w['minimum_error']
        summary[r]=dict(matched_positive=int(positive.sum()),matched_negative=int(negative.sum()),
            exact_ties=int(ties.sum()),unresolved=int((~positive&~negative&~ties).sum()),
            minimum_gap=float(gap[ij]),minimum_gap_alpha=float(alpha[ij[0]]),minimum_gap_L=int(widths[ij[1]]),
            sensitivity_at_minimum_gap=float(w['sens'][ij]+c['sens'][ij]),minimum_sensitivity_margin=float(margin.min()),
            optimized_positive=int((c['minimum_error_lower']>w['minimum_error_upper']).sum()),
            optimized_minimum_gap=float(optimized_gap.min()))
        np.savez_compressed(out_raw/f'gap_{r}.npz',alpha=alpha,L=widths,gap=gap,margin=margin,
            optimized_gap=optimized_gap)
    return dict(grid=dict(alpha_count=len(alpha),width_count=len(widths),alpha_range=[float(alpha.min()),float(alpha.max())],
        width_range=[int(widths.min()),int(widths.max())],integer_widths=True,primary_pairs=count,
        original_protocol_sha256=sha(CURRENT/'tt_coset_pool_comparison_20261020/protocol.json')),
        comparisons=summary,finite_bias=finite,sensitivity='order24/40 difference + both propagated roundoff indicators, RMS across positions +128eps max(1,E); empirical, not rigorous')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['gaussian','grid'],default='gaussian')
    p.add_argument('--output',type=Path,default=HERE)
    p.add_argument('--smoke',action='store_true');p.add_argument('--workers',type=int,default=2)
    args=p.parse_args();out=args.output.resolve();(out/'raw').mkdir(parents=True,exist_ok=True)
    sources=[Path(__file__),CURRENT/'models.py',CURRENT/'shared_coefficients.py',CURRENT/'dag_engine.py',
        CURRENT/'radial_cache.py',CURRENT/'gaussian_paths.py',CURRENT.parent/'spectral.py']
    start=time.perf_counter()
    with progress_run('Section 4 coset stress: '+args.stage,
        'Current readouts, fixed regulator parameters; reconstruct unavailable diagnostic',close_timeout=5) as progress:
        connected=progress.wait_connected(timeout=10)
        result=(gaussian_audit(out,2 if args.smoke else 0,progress) if args.stage=='gaussian' else grid_audit(out,args.smoke,args.workers,progress))
    result.update(dict(stage=args.stage,smoke=args.smoke,seconds=time.perf_counter()-start,
        environment=dict(python=sys.version,numpy=np.__version__,platform=platform.platform(),threads=1,CPU_only=True),
        source_sha256={str(s.relative_to(ROOT)):sha(s) for s in sources},
        progress=dict(connected=connected,flush_ok=progress.flush_ok,bounded_close_seconds=progress.shutdown_timeout_used)))
    write(out/f'{args.stage}_summary.json',result)
    print(json.dumps(dict(stage=args.stage,seconds=result['seconds'],output=str(out),relay=result['progress'])))

if __name__=='__main__':main()

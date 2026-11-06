"""Fresh rounded log-grid calibration at 255 widths; no old result anchors."""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from functools import lru_cache
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
PREVIOUS=ROOT/'section4-local-calibration-20261023-v1'
sys.path[:0]=[str(PREVIOUS),str(ROOT)]
import reproduce as legacy
from direct_wzw_progress import progress_run
RAW=HERE/'raw';legacy.RAW=RAW;legacy.population.DATA=RAW
P=legacy.P
def width_grid():
    """User-approved unique rounded geomspace; no duplicate-gap filling."""
    widths=tuple(int(v) for v in np.unique(np.rint(np.geomspace(1,1000000,301)).astype(np.int64)))
    assert len(widths)==len(set(widths))==255 and widths[0]==1 and widths[-1]==1000000
    return widths
WIDTHS=width_grid()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name,v):legacy.jwrite(HERE/name,v)

def freeze():
    sources={k:sha(ROOT/k) for k in P['current_numerical_source_hashes']}
    assert sources==P['current_numerical_source_hashes'],'Frozen numerical law changed.'
    selected=[PREVIOUS/'reproduce.py']+[ROOT/'current-direct-coset-20261022-v1'/n for n in (
        'population.py','ensemble_adapter.py','pair_gain_adapter.py','calibration_study.py','run_study.py')]
    protocol=dict(date='2026-11-06',widths=WIDTHS,presentations=['W','C'],regulator='symmetric',
        epsilon_B=P['epsilons']['symmetric'],alpha=0.,endpoints=[.01,1000.],
        initial_theta='independent zero vector at every presentation and width; no warm start',
        iterations=P['iterations'],theta_bound=P['theta_bound'],physical_step_cap=P['physical_step_cap'],
        penalty=P['penalty'],optimizer='existing calibration_study.bounded_fit byte-for-byte unchanged',
        stopping='24-iteration budget, original gradient tolerance and actual-loss backtracking',
        train_real=P['train_real'],held_real=P['held_real'],validation_real=list(range(104)),
        patterns=P['patterns'],positions=P['positions'],fresh_positions=P['fresh_positions'],
        engineering_factors=P['factors'],realification=P['coordinate_order'],
        displayed_RMS_denominators=dict(F=40,H=64,V=104),loss_residual_denominator=104,
        quadrature_orders=[24,40],precision='existing float64 finite-law evaluation',
        spectral_and_readout_law=P['law'],stress='unchanged same-parent affine P-D',
        original_protocol_sha256=sha(ROOT/'current-direct-coset-20261022-v1/protocol.json'),
        frozen_numerical_sources=sources,retained_driver_sources={str(p.relative_to(ROOT)):sha(p) for p in selected},
        response_spectrum_sha256=sha(PREVIOUS/'figures/response_spectrum.pdf'),
        validation_scope='Same previously inspected frozen fresh-position bank; no new independent validation or selection',
        production_scope='510 fresh independent canonical-start fits; no imported old values or extra anchors',
        width_grid_definition='unique(rint(geomspace(1,1000000,301)).astype(int64)); 255 unique integer widths; no duplicate-gap filling',
        nominal_log_nodes=301,unique_integer_widths=255,
        user_correction='Use the 255 rounded unique widths instead of filling to301; received before any fitting',
        width_grid_sha256=hashlib.sha256(np.asarray(WIDTHS,dtype='<i8').tobytes()).hexdigest(),
        old_results_imported=False,old_anchors_appended=False,
        coefficient_cache='PopulationBank coefficient arrays reused read-only; only its width attribute changes; gains always start at zero')
    frozen=HERE/'PROTOCOL.json'
    plain=json.loads(json.dumps(protocol,default=lambda z:[z.real,z.imag] if isinstance(z,complex) else z))
    if frozen.exists():assert json.loads(frozen.read_text())==plain
    else:write('PROTOCOL.json',protocol)
    (RAW/'compiled').mkdir(parents=True,exist_ok=True)

def smoke(run):
    rows=[]
    with run.task('Actual current-law small CPU check',total=2,unit='presentations') as task:
        for n in ('W','C'):
            pr=legacy.pair_program(legacy.compile_gains(legacy.models()[n],('J3','J3')))
            ev=legacy.CachedRadialEvaluator([0.],legacy.POSITIONS[0][:2],ir=.01,uv=1000.,
                epsilon=legacy.EPS,regulator=legacy.R,order=24,max_cache_bytes=16*1024**2)
            c,_,_=pr.integrate(ev)
            y,d=legacy.adapter.value_jacobian(pr,c[:,:,0],np.zeros(len(pr.fields)),10)
            assert np.all(np.isfinite(y)) and np.all(np.isfinite(d))
            rows.append(dict(name=n,L=10,value=y,jacobian_norm=np.linalg.norm(d)));task.advance()
    write('SMOKE.json',rows)

@lru_cache(None)
def template(name,where,order):
    return legacy.bank(name,1,where,order)

def cached_bank(name,L,where='historical',order=40):
    # A bank holds coefficients/reference, never optimizer state or theta.
    # Fits are sequential and independent; only the inverse-width argument
    # is updated. No theta or fitted output passes between widths.
    b=template(name,where,order);b.width=L
    return b

def check_cache(run):
    rows=[]
    with run.task('Cached versus fresh evaluator arithmetic',total=12,unit='checks') as task:
        for n in ('W','C'):
            for L in (1,1000,1000000):
                for where in ('historical','fresh'):
                    b=cached_bank(n,L,where);fresh=legacy.bank(n,L,where)
                    theta=.01*np.array(P['frozen_unit_directions'][n][0])
                    y,d=b.evaluate(theta,jacobian=True);yy,dd=fresh.evaluate(theta,jacobian=True)
                    assert np.array_equal(y,yy) and np.array_equal(d,dd)
                    rows.append(dict(name=n,L=L,bank=where,values_bitwise_equal=True,jacobians_bitwise_equal=True));task.advance()
    write('CACHE_VERIFICATION.json',rows)

def fit(run):
    rows=[]
    with run.task('Independent zero-start 255-width calibrations',total=2*len(WIDTHS),unit='fits') as task:
        for L in WIDTHS:
            for n in ('W','C'):
                b=cached_bank(n,L);v=cached_bank(n,L,'fresh')
                zero=np.zeros(b.n_parameters)
                theta,tr,ys,detail=legacy.bounded_fit(b,b.reference,zero.copy(),P['train_real'],P)
                before=b.evaluate(zero);after=b.evaluate(theta);vb=v.evaluate(zero);va=v.evaluate(theta)
                residuals=dict(historical_before=before-b.reference,historical_after=after-b.reference,
                    fresh_before=vb-v.reference,fresh_after=va-v.reference)
                row=dict(name=n,L=L,alpha=0.,regulator='R3',initial_theta=zero,theta=theta,**detail,
                    metrics={},
                    final_loss=tr[-1,1],initial_loss=tr[0,1],loss_monotone=bool(np.all(np.diff(tr[:,1])<=1e-12*np.maximum(1,tr[:-1,1]))),
                    active_bounds=int(np.sum(abs(theta)>.3-1e-10)),width_warm_start=False)
                assert row['loss_monotone'] and np.max(abs(theta))<=.3+1e-12
                for label,bank,y0,y1,mask in [('F',b,before,after,P['train_real']),
                    ('H',b,before,after,P['held_real']),('V',v,vb,va,list(range(104)))]:
                    e0=legacy.subset_error(bank,y0,mask);e1=legacy.subset_error(bank,y1,mask)
                    row['metrics'][label]=dict(before=e0,after=e1,ratio=e1/e0,real_coordinates=len(mask))
                blo=cached_bank(n,L,order=24);vlo=cached_bank(n,L,'fresh',24)
                row['radial_order_sensitivity']={}
                for label,bank,low,y0,y1,mask in [('F',b,blo,before,after,P['train_real']),
                    ('H',b,blo,before,after,P['held_real']),('V',v,vlo,vb,va,list(range(104)))]:
                    low0=legacy.subset_error(low,low.evaluate(zero),mask);low1=legacy.subset_error(low,low.evaluate(theta),mask)
                    row['radial_order_sensitivity'][label]=dict(before_RMS_change=abs(low0-row['metrics'][label]['before']),
                        after_RMS_change=abs(low1-row['metrics'][label]['after']),
                        ratio_change=abs(low1/low0-row['metrics'][label]['ratio']),
                        scope='fixed fitted gains at orders24/40, no low-order refit')
                # Keep the residuals until final audit; do not rely on scalar
                # summaries for later verification of the table or ratios.
                np.savez_compressed(RAW/f'{n}_L{L}_fit.npz',initial_theta=zero,theta=theta,
                    trajectory=tr,historical_outputs=ys,historical_reference=b.reference,fresh_reference=v.reference,
                    **residuals)
                rows.append(row)
                if len(rows)%10==0 or len(rows)==2*len(WIDTHS):write('RESULTS.json',rows)
                task.advance()
    return rows

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['smoke','integrals','check-cache','fit'])
    parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    freeze();start=time.perf_counter()
    with progress_run('Amplitude calibration widths: '+args.stage,
        'Frozen R3 law; 255 new integer widths; no old anchors',close_timeout=None) as run:
        connected=run.wait_connected(timeout=10)
        if args.stage=='smoke':smoke(run)
        elif args.stage=='integrals':legacy.integrals(run,args.workers)
        elif args.stage=='check-cache':check_cache(run)
        else:fit(run)
    write(args.stage+'_execution.json',dict(seconds=time.perf_counter()-start,relay_connected=connected,
        relay_flush_ok=run.flush_ok,shutdown_timeout=run.shutdown_timeout_used,source_sha256=sha(__file__),
        CPU_only=True,math_threads_per_worker=1,benchmark=False))
    print(json.dumps(dict(stage=args.stage,connected=connected,flush=run.flush_ok)))

if __name__=='__main__':main()

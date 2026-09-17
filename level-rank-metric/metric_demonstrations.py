"""CPU-only Phase 1 controls. These are not simulations of a level-rank pair."""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import kurtosis

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from direct_wzw_progress import progress_run


def savefig(fig, output, name):
    fig.tight_layout()
    fig.savefig(output / (name + '.png'), dpi=180)
    fig.savefig(output / (name + '.pdf'))
    plt.close(fig)


def spectrum_control(cfg, output):
    eigenvalues = np.array(cfg['kernel_spectrum'])
    a, b = np.diag(eigenvalues), np.diag(eigenvalues[::-1])
    y = np.array([1., 0.])
    ridge = cfg['ridge']
    grids = np.geomspace(1e-3, 100., 200)
    eff = np.array([(eigenvalues / (eigenvalues + r)).sum() for r in grids])
    times = np.linspace(0, 20, 250)
    errors = np.exp(-2 * eigenvalues[:, None] * times)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    axes[0].semilogx(grids, eff, label='A and B (identical)')
    axes[0].set(xlabel='Ridge parameter', ylabel='Effective dimension')
    axes[0].legend()
    axes[1].semilogy(times, errors[0], label='A: target in fast direction')
    axes[1].semilogy(times, errors[1], label='B: target in slow direction')
    axes[1].set(xlabel='Gradient-flow time', ylabel='Squared residual', ylim=(1e-5, 1.1))
    axes[1].legend(fontsize=8)
    savefig(fig, output, '01_equal_spectra')
    losses = [float(np.sum((y - k @ np.linalg.solve(k + ridge*np.eye(2), y))**2)) for k in (a,b)]
    np.savez(output/'spectrum_arrays.npz', a=a, b=b, y=y, ridge_grid=grids, effective_dimension=eff,
             times=times, residual_squared=errors)
    return {'effective_dimension_at_ridge':float((eigenvalues/(eigenvalues+ridge)).sum()),
            'ridge_squared_residual_A_B':losses,
            'time_to_squared_residual_0.01_A_B':(-np.log(.01)/(2*eigenvalues)).tolist(),
            'finite_sample_interpolation_norm_squared_A_B':[float(y @ np.linalg.solve(k,y)) for k in (a,b)],
            'scope':'Exact two-coordinate linear regression; no held-out generalization claim.'}


def cumulant_control(cfg, output, run):
    levels=cfg['bilinear_levels']; reps=cfg['bilinear_replicates']; n=cfg['bilinear_samples_per_replicate']
    moments=np.empty((len(levels), reps)); variances=np.empty_like(moments)
    examples=[]
    with run.task('Bilinear prior controls',total=len(levels)*reps,unit='replicates') as task:
        for i,k in enumerate(levels):
            for j in range(reps):
                rng=np.random.default_rng(np.random.SeedSequence([cfg['seed'],1,i,j]))
                x=np.sum(rng.normal(size=(n,k))*rng.normal(size=(n,k)),axis=1)/np.sqrt(k)
                moments[i,j]=kurtosis(x,fisher=True,bias=False)
                variances[i,j]=np.var(x,ddof=1)
                if j==0: examples.append(x)
                task.advance()
    t=np.linspace(0,4,401)
    cf=np.array([(1+t*t/k)**(-k/2) for k in levels])
    theory=6/np.array(levels)
    means=moments.mean(axis=1); sem=moments.std(axis=1,ddof=1)/np.sqrt(reps)
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    axes[0].errorbar(levels,means,yerr=2*sem,fmt='o',label='Sample mean ± 2 SE')
    axes[0].plot(levels,theory,label='Exact 6/k')
    axes[0].set(xlabel='Number of independent channels k',ylabel='Excess kurtosis')
    axes[0].legend(fontsize=8)
    for i,k in enumerate(levels):axes[1].plot(t,cf[i],label=f'k={k}')
    axes[1].plot(t,np.exp(-t*t/2),'k--',label='Gaussian')
    axes[1].set(xlabel='Characteristic-function argument',ylabel='Characteristic function')
    axes[1].legend(fontsize=8)
    savefig(fig,output,'02_higher_moments')
    np.savez(output/'cumulant_arrays.npz',levels=levels,kurtosis=moments,variances=variances,
             t=t,characteristic_functions=cf,examples=np.array(examples))
    return {'levels':levels,'mean_excess_kurtosis':means.tolist(),'standard_error':sem.tolist(),
            'exact_excess_kurtosis':theory.tolist(),'mean_variance':variances.mean(axis=1).tolist(),
            'scope':'Real scalar product-normal analogue; no Wakimoto or CK higher-correlator claim.'}


def compositions(total, length):
    if length==1:
        yield (total,)
    else:
        for first in range(total+1):
            for rest in compositions(total-first,length-1):yield (first,)+rest


def orbit_kernels(n,k,bandwidth):
    labels=list(compositions(k,n)); lookup={x:i for i,x in enumerate(labels)}
    orbits=[]; remaining=set(labels)
    while remaining:
        first=min(remaining)
        orbit=sorted({first[j:]+first[:j] for j in range(n)})
        orbits.append(orbit);remaining.difference_update(orbit)
    cartan=2*np.eye(n-1)-np.eye(n-1,k=1)-np.eye(n-1,k=-1)
    charge=np.array(labels,dtype=float)[:,1:] @ np.linalg.cholesky(np.linalg.inv(cartan))/np.sqrt(n+k)
    averaging=np.zeros((len(orbits),len(labels)))
    for i,orbit in enumerate(orbits):
        for label in orbit:averaging[i,lookup[label]]=1/len(orbit)
    gram=charge @ charge.T
    distance=np.maximum(np.diag(gram)[:,None]+np.diag(gram)[None,:]-2*gram,0)
    linear=averaging @ gram @ averaging.T
    nonlinear=averaging @ np.exp(-distance/(2*bandwidth**2)) @ averaging.T
    return labels,orbits,charge,averaging,linear,nonlinear


def orbit_control(cfg,output):
    rows=[];arrays={}
    for n,k in cfg['orbit_theories']:
        labels,orbits,q,p,linear,nonlinear=orbit_kernels(n,k,cfg['orbit_rbf_bandwidth'])
        ell=np.linalg.eigvalsh(linear); enl=np.linalg.eigvalsh(nonlinear)
        rows.append({'N':n,'k':k,'labels':len(labels),'orbits':len(orbits),
                     'linear_rank':int(np.linalg.matrix_rank(linear,tol=1e-10)),
                     'nonlinear_rank':int(np.linalg.matrix_rank(nonlinear,tol=1e-10)),
                     'linear_eigenvalues':ell.tolist(),'nonlinear_eigenvalues':enl.tolist(),
                     'orbit_mean_spread':float(np.max(np.abs(p@q-(p@q)[0]))),
                     'orbit_sizes':[len(o) for o in orbits]})
        arrays[f'linear_{n}_{k}']=linear;arrays[f'nonlinear_{n}_{k}']=nonlinear
    fig,ax=plt.subplots(figsize=(8,3.5));x=np.arange(len(rows))
    ax.bar(x-.2,[r['linear_rank'] for r in rows],width=.4,label='Linear, then orbit average')
    ax.bar(x+.2,[r['nonlinear_rank'] for r in rows],width=.4,label='Gaussian, then orbit average')
    ax.set_xticks(x,[f'SU({r["N"]}) at k={r["k"]}' for r in rows],rotation=15)
    ax.set(ylabel='Numerical rank',title='Retaining orbit information (fixed bandwidth 1)')
    ax.legend(fontsize=8);savefig(fig,output,'03_orbit_kernel_repair')
    np.savez(output/'orbit_arrays.npz',**arrays)
    return {'theories':rows,'scope':'Deterministic charge-label geometry, not neural conformal blocks or a trained dual pair.'}


def fit_readout(train,valid,test,y,yv,ridges):
    mean=train.mean(axis=0);ym=y.mean()
    x=train-mean;v=valid-mean;z=test-mean
    # A finite-feature neural readout with a free intercept; exact convex training.
    gram=x@x.T; eig,u=np.linalg.eigh(gram)
    eig=np.maximum(eig,0);uy=u.T@(y-ym)
    candidates=[]
    for ridge in ridges:
        weights=x.T@(u@(uy/(eig+len(y)*ridge)))
        candidates.append((float(np.mean((v@weights+ym-yv)**2)),ridge,weights))
    _,ridge,weights=min(candidates,key=lambda a:a[0])
    return z@weights+ym,ridge


def finite_width_control(cfg,output,run):
    sizes=cfg['rff_train_validation_test'];widths=cfg['rff_widths'];reps=cfg['rff_replicates']
    records=[]; raw={}
    def target(x):return np.cos(1.2*x[:,0])+.5*np.cos(2*x[:,1])
    with run.task('Finite-width readout training',total=len(widths)*reps,unit='fits') as task:
        for seed in range(reps):
            rng=np.random.default_rng(np.random.SeedSequence([cfg['seed'],3,seed]))
            points=rng.uniform(-1,1,size=(sum(sizes),2));truth=target(points)
            noisy=truth+cfg['noise_std']*rng.normal(size=len(points))
            low,high=cfg['rff_radial_cutoffs']
            radii=np.exp(rng.uniform(np.log(low),np.log(high),max(widths)))
            angles=rng.uniform(0,2*np.pi,max(widths));phases=rng.uniform(0,2*np.pi,max(widths))
            omega=radii[:,None]*np.stack([np.cos(angles),np.sin(angles)],axis=1)
            arguments=points@omega.T
            a,b=sizes[0],sum(sizes[:2])
            for width in widths:
                ordinary=np.sqrt(2/width)*np.cos(arguments[:,:width]+phases[:width])
                invariant=np.sqrt(2/width)*np.cos(arguments[:,:width])*np.cos(phases[:width])
                row={'seed':seed,'width':width}
                for name,design in [('ordinary',ordinary),('invariant',invariant)]:
                    pred,ridge=fit_readout(design[:a],design[a:b],design[b:],noisy[:a],noisy[a:b],cfg['rff_ridges'])
                    row[name+'_test_mse']=float(np.mean((pred-truth[b:])**2))
                    row[name+'_ridge']=ridge
                    if seed==0 and width==max(widths):raw[name+'_prediction']=pred
                records.append(row);task.advance()
            if seed==0:raw.update(test_points=points[b:],test_targets=truth[b:])
    fig,ax=plt.subplots(figsize=(6,3.5));summary=[]
    for name in ('ordinary','invariant'):
        means=[];se=[]
        for width in widths:
            values=np.array([r[name+'_test_mse'] for r in records if r['width']==width])
            means.append(values.mean());se.append(values.std(ddof=1)/np.sqrt(reps))
        ax.errorbar(widths,means,yerr=np.array(se)*2,marker='o',label=name+' features')
        summary.append({'model':name,'mean_test_mse':means,'standard_error':se})
    ax.set(xlabel='Features (trainable readout coefficients)',ylabel='Held-out MSE against noiseless target',
           title='Even synthetic target; annular Fourier features')
    ax.legend();savefig(fig,output,'04_finite_width_learning')
    np.savez(output/'finite_width_arrays.npz',**raw)
    return {'widths':widths,'records':records,'summary':summary,
            'scope':'Finite-width scalar Fourier networks with trained amplitudes. Sign symmetry only; no WZW data or duality.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',type=Path,default=ROOT/'phase1_protocol.json')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--require-connected',action='store_true',help='Only for live integration smoke checks')
    args=parser.parse_args()
    if args.output.exists():parser.error('Choose a new output directory; previous evidence is preserved.')
    cfg=json.loads(args.protocol.read_text())
    if args.smoke:
        cfg.update(bilinear_replicates=2,bilinear_samples_per_replicate=500,rff_replicates=2,rff_widths=[16,32])
    args.output.mkdir(parents=True)
    frozen=json.dumps(cfg,sort_keys=True,indent=2).encode()
    (args.output/'protocol.json').write_bytes(frozen)
    result={'protocol_sha256':hashlib.sha256(frozen).hexdigest(),
            'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                             (Path(__file__),ROOT.parent/'direct_wzw_progress.py')},
            'python':platform.python_version(),'device':'CPU',
            'versions':{p:version(p) for p in ('numpy','scipy','matplotlib','progressrelay','tqdm')},
            'smoke':args.smoke}
    (args.output/'metric_demonstrations.py').write_bytes(Path(__file__).read_bytes())
    run=progress_run('Level-rank metric demonstrations',description='Synthetic Phase 1 CPU controls',close_timeout=5)
    connected=None;started=time.monotonic()
    with run:
        if args.require_connected:
            connected=run.wait_connected(timeout=10)
            if not connected:raise RuntimeError('Live integration smoke could not connect within 10 seconds')
        with run.task('Exact matrix controls',total=2,unit='controls') as task:
            result['spectrum']=spectrum_control(cfg,args.output);task.advance()
            result['orbits']=orbit_control(cfg,args.output);task.advance()
        result['cumulants']=cumulant_control(cfg,args.output,run)
        result['finite_width']=finite_width_control(cfg,args.output,run)
        before_close=time.monotonic()
    result['progress']={'explicit_wait_connected':connected,'flush_confirmed':run.flush_ok,
                        'shutdown_seconds':time.monotonic()-before_close,'session_status':run.session_status,
                        'tasks':run.snapshot(),'viewer_display_confirmed':False}
    result['elapsed_seconds']=time.monotonic()-started
    (args.output/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'output':str(args.output),'protocol_sha256':result['protocol_sha256'],
                      'elapsed_seconds':result['elapsed_seconds'],'flush_confirmed':run.flush_ok}))


if __name__=='__main__':main()

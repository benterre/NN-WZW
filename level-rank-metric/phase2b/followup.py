"""Numerical repairs within the frozen polynomial space; no O9 training."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import numpy as np
import mpmath as mp
from numpy.polynomial.legendre import legder, legval
import matplotlib.pyplot as plt
from run_test_two import (HERE, design, digest, write_json, folds, integrate,
                          relative, transport, progress_run)


def differential_design(x, r0, r1, m=24):
    """Coefficient order (polynomial degree, channel), outputs are columns."""
    z=(x-.5)/.4
    l=design(x,m,'legendre')
    dl=np.stack([legval(z,legder(np.eye(m)[j]))/.4 for j in range(m)],axis=1)
    v=np.kron(l,np.eye(2))
    d=np.vstack([np.kron((t*(1-t)*der)[None,:],np.eye(2))-
                  np.kron(row[None,:],(1-t)*r0-t*r1)
                  for t,row,der in zip(x,l,dl)])
    return v,d


def constrained_fit(x,y,xnew,r0,r1,kind,collocation=None):
    v,d=differential_design(x,r0,r1)
    if collocation is not None:
        _,d=differential_design(collocation,r0,r1)
        d=d*np.sqrt(len(x)/len(collocation))
    labels=y.reshape(-1,2)
    if kind=='ordinary':
        mat=v; target=labels
    else:
        mat=np.vstack([v,d]); target=np.vstack([labels,np.zeros((len(d),2))])
    coef=np.linalg.lstsq(mat,target,rcond=1e-12)[0]
    pred=(np.kron(design(xnew,24,'legendre'),np.eye(2))@coef).reshape(-1,2,2)
    return pred,coef,float(np.linalg.cond(mat))


def high_precision(coeff,x):
    # Exact rational polynomial conversion at high precision, before evaluation.
    mp.mp.dps=80
    a=mp.mpf(5)/2; b=-mp.mpf(5)/4
    polys=[[mp.mpf(1)], [b,a]]
    for n in range(1,23):
        prev=polys[-1]; older=polys[-2]; new=[mp.mpf(0)]*(n+2)
        for j,v in enumerate(prev):
            new[j]+=(2*n+1)*b*v/(n+1); new[j+1]+=(2*n+1)*a*v/(n+1)
        for j,v in enumerate(older):new[j]-=n*v/(n+1)
        polys.append(new)
    mon=mp.matrix(24,4)
    for degree in range(24):
        for j in range(degree+1):
            for c in range(4):mon[j,c]+=polys[degree][j]*mp.mpf(float(coeff[degree,c]))
    pred=np.array([[float(mp.polyval(list(reversed([mon[j,c] for j in range(24)])),mp.mpf(float(t))))
                   for c in range(4)] for t in x])
    stable=design(x,24,'legendre')@coeff
    double=design(x,24)@np.array(mon.tolist(),float)
    basis=[]
    for c in range(4):
        v=mon[:,c]
        for u in basis:v-=u*(u.T*v)[0]
        v/=mp.norm(v);basis.append(v)
    carfeat=np.array([[float(mp.polyval(list(reversed(list(u))),mp.mpf(float(t))))
                       for u in basis] for t in x])
    u,s,vh=np.linalg.svd(carfeat,full_matrices=False)
    ev=s*s/np.sum(s*s);mass=np.sum((u.T@stable)**2,axis=1)/np.linalg.norm(stable)**2
    oracle_metrics={'kernel_eigenvalues_trace_one':ev.tolist(),'target_mass':mass.tolist(),
        'r_perp':float(np.linalg.norm(stable-u@(u.T@stable))**2/np.linalg.norm(stable)**2),
        'ridge_1e8_bias_squared':float(np.sum(mass*(1e-8/(ev+1e-8))**2)),
        'ridge_1e8_effective_dimension':float(np.sum(ev/(ev+1e-8))),
        'sample_whitened_eigenvalues':[.25]*4,
        'sample_whitened_ridge_1e8_bias_squared':float((1e-8/(.25+1e-8))**2),
        'scope':'Uncentered whole-grid oracle, trace-normalized; no free intercept or held-out fitting'}
    return {'digits':80,'CAR_kernel':oracle_metrics,'mp_evaluation_vs_stable':relative(stable,pred),
            'float64_evaluation_vs_stable':relative(stable,double)}, pred


def jacobian(p,b,x):
    """Real 4x4 derivative for row-major flattened real matrix B."""
    from run_test_two import tr
    m=tr.u1_factor(x)*p@b
    t=transport(p,b[None],np.array([x]))[0]
    cols=[]
    for j in range(4):
        h=np.eye(4)[j].reshape(2,2)
        delta=tr.u1_factor(x)*p@h
        cols.append((-(delta@np.linalg.inv(m)).T@t).ravel())
    return np.array(cols).T.real


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    if args.output.exists():ap.error('Output exists; preserve previous evidence')
    args.output.mkdir(parents=True)
    protocol=json.loads((HERE/'followup_protocol.json').read_text())
    assert digest(HERE/'results/main_v1/results.json')==protocol['main_results_sha256']
    data=np.load(HERE/'results/main_v1/arrays.npz')
    x=data['x']; p=data['P']; mid=.1025+.005*np.arange(160)
    hand=json.loads((HERE/'source/campaigns/phase2_test1_common_observable_v1/TEST2_HANDOFF.json').read_text())
    splits=list(folds(x,hand['contiguous_blocks']))
    if args.smoke:splits=splits[:1]
    records=[]; noise=[]; arrays={}; output=args.output
    result={'protocol_sha256':digest(HERE/'followup_protocol.json'),
            'source_sha256':digest(__file__),'smoke':args.smoke,
            'global_constraint_protocol_sha256':digest(HERE/'global_constraint_protocol.json')}
    start=time.monotonic()
    with progress_run('Phase 2b numerical repairs','CPU: stable evaluation and KZ-constrained readout') as progress:
        with progress.task('High precision polynomial evaluation',total=2,unit='sides') as task:
            for side in ['A','B']:
                val,pred=high_precision(data[f'{side}_legendre_coefficients'],x)
                result.setdefault('high_precision',{})[side]=val
                arrays[f'{side}_mp_prediction']=pred; task.advance()
        with progress.task('Blocked differential constraints',total=2*len(splits),unit='side-folds') as task:
            for side in ['A','B']:
                y=data[side].real; r0=data[f'{side}_R0'].real;r1=data[f'{side}_R1'].real
                system={'residue_0':r0,'residue_1':r1}
                ym=integrate(system,mid).real
                for fi,(train,test) in enumerate(splits):
                    lo,hi=hand['contiguous_blocks'][fi]; mi=np.flatnonzero((mid>=lo)&(mid<hi))
                    newx=np.concatenate([x[test],mid[mi]])
                    truth=np.concatenate([y[test],ym[mi]])
                    for kind in ['ordinary','KZ','wrong_KZ','global_KZ','global_wrong_KZ']:
                        pred,coef,cond=constrained_fit(x[train],y[train],newx,
                                                    -r0 if 'wrong_KZ' in kind else r0,r1,kind,
                                                    collocation=x if kind.startswith('global_') else None)
                        _,d=differential_design(newx,r0,r1)
                        residual=(d@coef).reshape(-1,2,2)
                        vr,dr=differential_design(x[train],-r0 if 'wrong_KZ' in kind else r0,r1)
                        if kind.startswith('global_'):
                            _,dr=differential_design(x,-r0 if 'wrong_KZ' in kind else r0,r1)
                            dr*=np.sqrt(len(train)/len(x))
                        matrix=vr if kind=='ordinary' else np.vstack([vr,dr])
                        learning=np.kron(design(newx,24,'legendre'),np.eye(2))@np.linalg.pinv(matrix,rcond=1e-12)[:,:len(vr)]
                        noise_sigma=np.sqrt(np.mean(y[train]**2))*1e-7
                        expected_noise_squared=2*noise_sigma**2*np.linalg.norm(learning)**2/np.linalg.norm(truth)**2
                        records.append({'side':side,'fold':fi,'model':kind,
                            'original_test_error':relative(y[test],pred[:len(test)]),
                            'midpoint_test_error':relative(ym[mi],pred[len(test):]),
                            'weighted_equation_residual':float(np.linalg.norm(residual)/np.linalg.norm(truth)),
                            'design_condition':cond,'coefficient_norm':float(np.linalg.norm(coef)),
                            'label_to_prediction_operator_norm':float(np.linalg.norm(learning,2)),
                            'expected_relative_noise_squared':float(expected_noise_squared),
                            'expected_relative_total_RMSE':float(np.sqrt(relative(truth,pred)**2+expected_noise_squared))})
                        arrays[f'{side}_fold{fi}_{kind}_pred']=pred
                    reps=1 if args.smoke else 8
                    rng=np.random.default_rng(np.random.SeedSequence([20260915,fi,side=='B']))
                    for rep in range(reps):
                        perturbed=y[train]+rng.normal(size=y[train].shape)*np.sqrt(np.mean(y[train]**2))*1e-7
                        for kind in ['ordinary','KZ','global_KZ']:
                            pred,_,_=constrained_fit(x[train],perturbed,newx,r0,r1,kind,
                                                       collocation=x if kind=='global_KZ' else None)
                            noise.append({'side':side,'fold':fi,'rep':rep,'model':kind,
                                          'test_error':relative(truth,pred)})
                    task.advance()
        # Readout-kernel transport at true B is an oracle differential measurement.
        with progress.task('Transport Jacobian verification',total=len(x),unit='points') as task:
            js=[]; diff=[]; remainder=[]; rng=np.random.default_rng(20260916)
            for i,t in enumerate(x):
                b=data['B'][i].real; j=jacobian(p,b,t); js.append(j)
                h=rng.normal(size=(2,2)); eps=1e-6
                plus=transport(p,(b+eps*h)[None],np.array([t]))[0]
                minus=transport(p,(b-eps*h)[None],np.array([t]))[0]
                diff.append(relative((j@h.ravel()).reshape(2,2),(plus-minus)/(2*eps)))
                from run_test_two import tr
                m=tr.u1_factor(t)*p@b; delta=tr.u1_factor(t)*p@(eps*h)
                q=float(np.linalg.norm(delta@np.linalg.inv(m),2))
                exact=transport(p,b[None],np.array([t]))[0]
                lin=exact+eps*(j@h.ravel()).reshape(2,2)
                rem=relative(exact,plus-lin+exact)
                remainder.append({'q':q,'relative_remainder':rem,'bound':q*q/(1-q)})
                task.advance()
        js=np.array(js)
        f=design(x,4); k=f@f.T/len(x)
        pushed=np.einsum('nm,nac,mbc->namb',k,js,js).reshape(4*len(x),4*len(x))
        base=np.kron(k,np.eye(4))
        result['oracle_transport_jacobian']={
            'max_finite_difference_error':max(diff),
            'max_relative_remainder_bound_violation':max(v['relative_remainder']-v['bound'] for v in remainder),
            'readout_kernel_relative_Frobenius_change':relative(base,pushed),
            'max_jacobian_norm':float(max(np.linalg.norm(j,2) for j in js)),
            'min_jacobian_singular_value':float(min(np.linalg.svd(j,compute_uv=False)[-1] for j in js)),
            'scope':'Jacobian at true benchmark blocks; not trained O9 NTK or independent generalization evidence'}
        arrays['transport_jacobians']=js
        result['constrained_fits']=records;result['noise_checks']=noise
        connected=progress.connected
    result['run']={'seconds':time.monotonic()-start,'flush_confirmed':progress.flush_ok,
                   'connected_during_run':connected,'viewer_display_confirmed':False}
    write_json(output/'results.json',result);np.savez_compressed(output/'arrays.npz',**arrays)
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    for ai,side in enumerate(['A','B']):
        for model in ['ordinary','KZ','wrong_KZ','global_KZ','global_wrong_KZ']:
            rows=[r for r in records if r['side']==side and r['model']==model]
            ax[ai].semilogy([v['fold']+1 for v in rows],[v['midpoint_test_error'] for v in rows],'o-',label=model)
        ax[ai].set(xlabel='Original held-out interval',ylabel='Fresh midpoint relative error',title=side)
        ax[ai].legend();ax[ai].grid(alpha=.2)
    fig.tight_layout();fig.savefig(output/'differential_repair.png',dpi=170);plt.close(fig)
    print(json.dumps({'precision':result['high_precision'],'jacobian':result['oracle_transport_jacobian'],
                       'fits':records},indent=2))


if __name__=='__main__':main()

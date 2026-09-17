"""Phase 2b: frozen conformal-block benchmark and target-direction geometry.

CPU NumPy/SciPy calculations. Exact KZ solutions are benchmark labels, not a
production CAR estimator. One Progress Relay session is created at CLI entry.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
import sys
import time

import numpy as np
from numpy.polynomial.legendre import legvander, leg2poly
from numpy.polynomial import Polynomial
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / 'source'), str(HERE.parent), str(HERE.parents[1])]
from nnwzw.blocks import kz, transport as tr
from metric_demonstrations import orbit_kernels
from direct_wzw_progress import progress_run


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def relative(y, pred):
    return float(np.linalg.norm(y-pred) / np.linalg.norm(y))


def systems():
    a = kz.kz_system([kz.su2_generators(1)]*2+[kz.su2_generators(2)]*2, [2,2,3,3], 5.)
    b = kz.kz_system([kz.su3_generators(False)]*2+[kz.su3_generators(True)]*2, [3]*4, 5.)
    return a, b


def align_channel_gauge(sa, sb, p):
    # The export omits residue matrices; SVD singlet bases are platform dependent.
    # Solve only simultaneous residue conjugacy, never a fit to target values.
    desired=[-np.linalg.solve(p,sa[f'residue_{j}'].T@p+alpha*p)
             for j,alpha in [(0,1/6),(1,1/3)]]
    equations=np.vstack([np.kron(np.eye(2),sb[f'residue_{j}'])-
                          np.kron(d.T,np.eye(2)) for j,d in enumerate(desired)])
    _,sing,vh=np.linalg.svd(equations)
    assert np.sum(sing<1e-10)==1
    change=vh[-1].conj().reshape(2,2,order='F')*np.sqrt(2)
    assert np.linalg.norm(change.conj().T@change-np.eye(2))<1e-10
    aligned=dict(sb)
    for j in [0,1]:
        aligned[f'residue_{j}']=change.conj().T@sb[f'residue_{j}']@change
    residual=max(np.linalg.norm(aligned[f'residue_{j}']-desired[j]) for j in [0,1])
    assert residual<1e-10
    return aligned, change, residual


def integrate(system, grid, rtol=2e-13, atol=2e-15):
    conn = kz.connection(system)
    sol = solve_ivp(lambda x,y: (conn(x)@y.reshape(2,2)).ravel(),
                    (.1,.9), np.eye(2,dtype=complex).ravel(),
                    method='DOP853', t_eval=grid, rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError('KZ benchmark integration failed')
    return sol.y.T.reshape(-1,2,2)


def transport(p, b, x):
    c = tr.u1_factor(.1)*p
    return np.array([tr.reconstruct_A_from_B(p, v, t, c) for v,t in zip(b,x)])


def folds(x, intervals):
    for i,(lo,hi) in enumerate(intervals):
        mask = (x>=lo) & ((x<hi) if i<len(intervals)-1 else (x<=hi))
        yield np.flatnonzero(~mask), np.flatnonzero(mask)


def design(x, m, kind='monomial'):
    return x[:,None]**np.arange(m) if kind=='monomial' else legvander((x-.5)/.4,m-1)


def reduced_fit(train, target, test, rank, cutoff=1e-12):
    u,s,vh = np.linalg.svd(train,full_matrices=False)
    keep = s > s[0]*cutoff
    u,s,vh = u[:,keep],s[keep],vh[keep]
    a,sv,b = np.linalg.svd(u.T@target,full_matrices=False)
    r=min(rank,len(sv))
    coefficients = vh.T @ ((a[:,:r]*sv[:r]) / s[:,None]) @ b[:r]
    return train@coefficients, test@coefficients, coefficients, sv


def feature_metrics(train, y, test, yt, ridges, cutoff):
    """SVD solves avoid squaring the condition number; free intercept."""
    mean=train.mean(0); ym=y.mean(0)
    xc=train-mean; tc=test-mean; yc=y-ym
    scale=np.linalg.norm(xc)/np.sqrt(len(train))
    if scale < 1e-14:
        scale=1.
    xc=xc/scale; tc=tc/scale
    u,s,vh=np.linalg.svd(xc,full_matrices=False)
    good=s>max(s[0],1e-300)*cutoff
    u,s,vh=u[:,good],s[good],vh[good]
    mass=np.sum(np.abs(u.T@yc)**2,axis=1)
    energy=float(np.linalg.norm(yc)**2)
    inaccessible=float(np.linalg.norm(yc-u@(u.T@yc))**2/energy)
    rows=[]; predictions=[]
    for alpha in ridges:
        lam=s*s/len(train)
        weights=vh.T@((s/(s*s+len(train)*alpha))[:,None]*(u.T@yc))
        pred=ym+tc@weights
        bias=inaccessible+float(np.sum(mass*(alpha/(lam+alpha))**2)/energy)
        rows.append({'alpha':alpha,'effective_dimension':float(np.sum(lam/(lam+alpha))),
                     'bias_squared_centered':bias,'test_relative_error':relative(yt,pred)})
        predictions.append(pred)
    return {'rank':int(len(s)), 'r_perp':inaccessible,
            'eigenvalues':(s*s/len(train)).tolist(),'target_mass':(mass/energy).tolist(),
            'ridges':rows}, predictions


def kernel_features(k, cross, cutoff=1e-12):
    """Factor a joint PSD kernel using training data only, before centering."""
    val,u=eigh((k+k.T)/2)
    keep=val>max(val[-1],1e-300)*cutoff
    return u[:,keep]*np.sqrt(val[keep]), cross@u[:,keep]/np.sqrt(val[keep])


def m6_bound(ka,kb,ca,cb,y,alpha):
    """All kernels normalized consistently by n; y can have several outputs."""
    n=len(ka); eye=np.eye(n)
    aa=ka+alpha*eye; bb=kb+alpha*eye
    vals,u=eigh(aa); invhalf=(u/np.sqrt(vals))@u.T
    e=float(np.linalg.norm(invhalf@(kb-ka)@invhalf,2))
    inva=np.linalg.solve(aa,y); invb=np.linalg.solve(bb,y)
    actual=float(np.linalg.norm(ca@inva-cb@invb))
    bound=None
    if e<1:
        factor=(np.linalg.norm((ca-cb)@invhalf,2)+
                np.linalg.norm(ca@invhalf,2)*e)/(1-e)
        bound=float(factor*np.linalg.norm(invhalf@y))
    # Resolvent identity bound remains valid without e<1.
    general=float(np.linalg.norm(ca-cb,2)*np.linalg.norm(invb)+
                  np.linalg.norm(ca@np.linalg.solve(aa,kb-ka),2)*np.linalg.norm(invb))
    return {'e_alpha':e,'actual_frobenius':actual,'absolute_bound':bound,
            'resolvent_bound':general}


def inverse_bound(p, exact, approx, x):
    """Pointwise bound using inverse perturbation, without refitting P."""
    c=tr.u1_factor(.1)*p
    rows=[]
    for bb,hat,t in zip(exact,approx,x):
        d=tr.u1_factor(t)*p@bb; dh=tr.u1_factor(t)*p@(hat-bb)
        inv=np.linalg.inv(d); rho=np.linalg.norm(inv@dh,2)
        bound=None
        if rho<1:
            bound=float(rho/(1-rho)*np.linalg.norm(inv,2)*np.linalg.norm(c))
        actual=float(np.linalg.norm(np.linalg.inv(d+dh).T@c.T-inv.T@c.T))
        rows.append({'rho':float(rho),'bound':bound,'actual':actual})
    return rows


def make_orbits():
    out={}
    for n,k in [(2,3),(3,2)]:
        labels,orbits,q,av,linear,gaussian=orbit_kernels(n,k,1.)
        second=np.einsum('ai,aj->aij',q,q).reshape(len(q),-1)
        z=av@second
        quadratic=np.ones((2,2))+z@z.T
        # s-channel order on A: j=0, j=1. On B: 6, bar3 via frozen branching.
        label_order=[(3,0),(1,2)] if n==2 else [(0,2,0),(1,0,1)]
        order=[next(i for i,o in enumerate(orbits) if lab in o) for lab in label_order]
        mats={}
        h=np.eye(2)-np.ones((2,2))/2
        for name,kmat in [('linear',linear),('quadratic',quadratic),('gaussian',gaussian)]:
            kmat=kmat[np.ix_(order,order)]
            centered=h@kmat@h
            trace=float(np.trace(centered))
            balanced=np.ones((2,2))+(2*centered/trace if trace>1e-12 else 0)
            mats[name]={'raw':kmat/(np.trace(kmat)/2), 'balanced':balanced,
                        'contrast_trace':trace}
        out[f'SU{n}_{k}']=mats
    return out


def run(cfg, output, progress, smoke):
    hand=json.loads((HERE/'source/campaigns/phase2_test1_common_observable_v1/TEST2_HANDOFF.json').read_text())
    manifest=json.loads((HERE/'SOURCE_MANIFEST.json').read_text())
    assert all(digest(HERE/'source'/p)==v for p,v in manifest['files'].items())
    assert digest(HERE/'source/campaigns/phase2_test1_common_observable_v1/TEST2_HANDOFF.json')==cfg['handoff_sha256']
    for mod,sha in hand['architecture_hashes'].items():
        assert digest(HERE/f'source/nnwzw/blocks/{mod}.py')==sha
    x=np.array(hand['cross_ratio_grid'])
    p=np.array([complex(*v) for v in hand['pairing_matrix']]).reshape(2,2)
    with progress.task('Independent block solutions',total=2,unit='systems') as task:
        sa,sb_original=systems(); sb,gauge,gauge_error=align_channel_gauge(sa,sb_original,p)
        a=integrate(sa,x); task.advance(); b=integrate(sb,x); task.advance()
    bt=transport(p,b,x); pw=p@np.array([[0,1],[1,0]])
    wrong=transport(pw,b,x)
    ah=integrate(sa,x,5e-14,5e-16); bh=integrate(sb,x,5e-14,5e-16)
    pa=np.array([np.linalg.norm(sa[f'residue_{j}'].T@p+p@sb[f'residue_{j}']+t*p)
                 for j,t in [(0,1/6),(1,1/3)]])
    assert pa.max()<1e-10, 'Frozen pairing and current numerical channel basis mismatch'
    result={'source_commit':manifest['commit'],'protocol_sha256':digest(HERE/'protocol.json'),
            'source_sha256':digest(__file__),'python':platform.python_version(),
            'smoke':smoke,'checks':{'handoff_hashes_verified':True,
                'pairing_residual':pa.tolist(),'residue_gauge_residual':gauge_error,
                'gauge_unitarity':float(np.linalg.norm(gauge.conj().T@gauge-np.eye(2))),'transport_error':relative(a,bt),
                'wrong_bridge_error':relative(a,wrong),
                'integration_refinement_A':relative(a,ah),'integration_refinement_B':relative(b,bh)}}
    targets={'A':a.real.reshape(len(x),4),'B':b.real.reshape(len(x),4),
             'B_transported':bt.real.reshape(len(x),4)}
    assert max(np.max(np.abs(v.imag)) for v in [a,b,bt])<1e-12
    arrays={'x':x,'A':a,'B':b,'B_transported':bt,'P':p,
            'B_gauge_change':gauge,'A_R0':sa['residue_0'],'A_R1':sa['residue_1'],
            'B_R0':sb['residue_0'],'B_R1':sb['residue_1']}
    f=design(x,24); l=design(x,24,'legendre')
    q,r=np.linalg.qr(f); ql,rl=np.linalg.qr(l)
    result['conditioning']={'monomial_singular_values':np.linalg.svd(f,compute_uv=False).tolist(),
                            'monomial_condition':float(np.linalg.cond(f)),
                            'legendre_condition':float(np.linalg.cond(l)),
                            'monomial_default_rank':int(np.linalg.matrix_rank(f))}
    global_rows=[]
    for name,y in targets.items():
        sv=np.linalg.svd(ql.T@y,compute_uv=False)
        result.setdefault('target_singular_values',{})[name]=sv.tolist()
        for m in cfg['ranks']:
            _,pred,coef,_=reduced_fit(l,y,l,m)
            fixed=f[:,:m]@np.linalg.lstsq(f[:,:m],y,rcond=None)[0]
            stable=l[:,:m]@np.linalg.lstsq(l[:,:m],y,rcond=None)[0]
            global_rows.append({'side':name,'m':m,'hardy_original':relative(y,fixed),
                'hardy_stable':relative(y,stable),'oracle_stable':relative(y,pred),
                'oracle_original_qr':relative(y,q@q.T@y) if m>=4 else None})
        # Real coefficient-space projector, not Q Q^T in sample space.
        coeff=np.linalg.lstsq(l,y,rcond=None)[0]
        change=np.zeros((24,24))
        for j in range(24):
            poly=Polynomial(leg2poly(np.eye(24)[j]))(Polynomial([-1.25,2.5]))
            change[:len(poly.coef),j]=poly.coef
        moncoef=change@coeff
        basis,_=np.linalg.qr(moncoef)
        projected=f@basis
        readout=basis.T@moncoef
        stablepred=l@coeff
        mono_pred=projected@readout
        result.setdefault('coefficient_projectors',{})[name]={
            'projector_rank':int(np.linalg.matrix_rank(basis@basis.T)),
            'projector_idempotence':float(np.linalg.norm(basis@basis.T@basis-basis)),
            'coefficient_norm':float(np.linalg.norm(moncoef)),
            'readout_norm':float(np.linalg.norm(readout)),
            'float64_relative_evaluation_discrepancy':relative(stablepred,mono_pred),
            'projected_feature_condition':float(np.linalg.cond(projected)),
            'minimum_principal_cosine_with_Hardy4':float(np.linalg.svd(basis[:4],compute_uv=False)[-1])}
        arrays[f'{name}_oracle_monomial_basis']=basis
        arrays[f'{name}_legendre_coefficients']=coeff
    result['whole_grid_representation']=global_rows
    splitlist=list(folds(x,hand['contiguous_blocks']))
    if smoke: splitlist=splitlist[:1]
    metrics=[]; fits=[]; inverses=[]; bounds=[]
    with progress.task('Blocked target geometry and readouts',total=len(splitlist),unit='folds') as task:
        for fi,(train,test) in enumerate(splitlist):
            arrays[f'fold{fi}_train']=train; arrays[f'fold{fi}_test']=test
            predictions={}
            for side,y in targets.items():
                for kind in ['monomial','legendre']:
                    for m in [4,16,24]:
                        feat=design(x,m,kind)
                        met,preds=feature_metrics(feat[train],y[train],feat[test],y[test],
                                                cfg['ridge_values'],cfg['feature_svd_relative_cutoff'])
                        metrics.append({'fold':fi,'side':side,'features':kind,'m':m,**met})
                        if side in ['A','B']: predictions[side,kind,m]=preds
                        for rank in ([2,3,4] if m==24 else [4]):
                            _,pred,coef,_=reduced_fit(feat[train],y[train],feat[test],rank)
                            fits.append({'fold':fi,'side':side,'features':kind,'m':m,'rank':rank,
                                         'test_error':relative(y[test],pred),
                                         'coefficient_norm':float(np.linalg.norm(coef))})
                rng=np.random.default_rng(cfg['seed']+fi)
                shuffled=y[train][rng.permutation(len(train))]
                met,_=feature_metrics(l[train],shuffled,l[test],y[test],[1e-8],1e-12)
                fits.append({'fold':fi,'side':side,'features':'random_train_labels_legendre',
                             'm':24,'rank':4,'test_error':met['ridges'][0]['test_relative_error']})
            for kind,m in [('monomial',4),('monomial',16),('legendre',24)]:
                for j,alpha in enumerate(cfg['ridge_values']):
                    bp=predictions['B',kind,m][j].reshape(-1,2,2)
                    ap=predictions['A',kind,m][j].reshape(-1,2,2)
                    trans=transport(p,bp,x[test])
                    ib=inverse_bound(p,b[test],bp,x[test])
                    inverses.append({'fold':fi,'features':kind,'m':m,'alpha':alpha,
                                     'direct_A_error':relative(a[test],ap),
                                     'transported_B_error':relative(a[test],trans),
                                     'predictor_discrepancy':relative(ap,trans),
                                     'max_rho':max(v['rho'] for v in ib),
                                     'bound_valid_points':sum(v['bound'] is not None for v in ib),
                                     'n_test':len(test),
                                     'max_bound_violation':max([v['actual']-v['bound'] for v in ib if v['bound'] is not None],default=0.)})
            # M6 example: same target, nearby spatial kernels, matched test cross-kernels.
            ka=np.exp(-(x[train,None]-x[None,train])**2/(2*.2**2))/len(train)
            kb=np.exp(-(x[train,None]-x[None,train])**2/(2*.202**2))/len(train)
            ca=np.exp(-(x[test,None]-x[None,train])**2/(2*.2**2))/len(train)
            cb=np.exp(-(x[test,None]-x[None,train])**2/(2*.202**2))/len(train)
            for alpha in cfg['ridge_values'][:4]:
                for reverse in [False,True]:
                    vals=(kb,ka,cb,ca) if reverse else (ka,kb,ca,cb)
                    bounds.append({'fold':fi,'alpha':alpha,'reverse':reverse,
                                   **m6_bound(*vals,targets['A'][train],alpha)})
            task.advance()
    result['target_metrics']=metrics; result['blocked_fits']=fits
    result['nonlinear_transport']=inverses; result['M6_bounds']=bounds
    # Channel-label features use the A solution in its residue-zero eigenbasis.
    _,channel_basis=np.linalg.eigh(sa['residue_0'])
    channel_target=np.einsum('ab,nbc->nac',channel_basis.T,a).real
    orbit=make_orbits(); orbit_rows=[]
    result['orbit_grams']={s:{n:{k:(v.tolist() if hasattr(v,'tolist') else v)
                           for k,v in d.items()} for n,d in mats.items()} for s,mats in orbit.items()}
    spatial=np.exp(-(x[:,None]-x[None,:])**2/(2*.2**2))
    with progress.task('Invariant channel kernels',total=len(splitlist),unit='folds') as task:
        for fi,(train,test) in enumerate(splitlist):
            ti=np.array([2*i+j for i in train for j in range(2)])
            vi=np.array([2*i+j for i in test for j in range(2)])
            y=channel_target.reshape(-1,2)
            for side,mats in orbit.items():
                for name,grams in mats.items():
                    for norm in ['raw','balanced']:
                        joint=np.kron(spatial,grams[norm])
                        ft,fv=kernel_features(joint[np.ix_(ti,ti)],joint[np.ix_(vi,ti)])
                        met,preds=feature_metrics(ft,y[ti],fv,y[vi],cfg['ridge_values'],1e-12)
                        orbit_rows.append({'fold':fi,'side':side,'features':name,'normalization':norm,**met})
            task.advance()
    result['orbit_metrics']=orbit_rows
    np.savez_compressed(output/'arrays.npz',**arrays)
    write_json(output/'results.json',result)
    figures(result,output)
    return result


def figures(result, output):
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    for side in ['A','B']:
        rows=[r for r in result['whole_grid_representation'] if r['side']==side]
        for key,style in [('hardy_stable','o-'),('oracle_stable','s--')]:
            ax[0].semilogy([r['m'] for r in rows],[r[key] for r in rows],style,label=side+' '+key.replace('_',' '))
    for kind in ['monomial','legendre']:
        rows=[r for r in result['target_metrics'] if r['fold']==0 and r['side']=='A' and r['features']==kind and r['m']==24]
        r=rows[0]; ax[1].semilogx(r['eigenvalues'],np.cumsum(r['target_mass']),'.-',label=kind)
    ax[0].set(xlabel='Allowed rank',ylabel='Whole-grid relative error')
    ax[1].set(xlabel='Kernel eigenvalue (largest first)',ylabel='Cumulative centered target mass')
    ax[1].invert_xaxis()
    for a in ax:a.legend(fontsize=8);a.grid(alpha=.2)
    fig.tight_layout();fig.savefig(output/'representation_spectrum.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    for kind,m in [('monomial',4),('monomial',16),('legendre',24)]:
        rows=[r for r in result['blocked_fits'] if r['side']=='A' and r['features']==kind and r['m']==m and r['rank']==4]
        ax[0].semilogy([r['fold']+1 for r in rows],[r['test_error'] for r in rows],'o-',label=f'{kind} {m}')
    for name in ['linear','quadratic','gaussian']:
        rows=[r for r in result['orbit_metrics'] if r['side']=='SU2_3' and r['features']==name and r['normalization']=='balanced']
        ax[1].semilogy([r['fold']+1 for r in rows],[r['ridges'][3]['test_relative_error'] for r in rows],'o-',label=name)
    ax[0].set(xlabel='Held-out interval',ylabel='Train-only fit: relative test error')
    ax[1].set(xlabel='Held-out interval',ylabel='Channel kernel: test error at ridge 1e-8')
    for a in ax:a.legend(fontsize=8);a.grid(alpha=.2)
    fig.tight_layout();fig.savefig(output/'blocked_predictions.png',dpi=170);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--require-connected',action='store_true')
    args=parser.parse_args()
    if args.output.exists(): parser.error('Choose a new output directory; previous results are preserved')
    args.output.mkdir(parents=True)
    cfg=json.loads((HERE/'protocol.json').read_text())
    start=time.monotonic()
    with progress_run('Phase 2b target geometry','Frozen block benchmark, CPU',
                      require_connected=args.require_connected) as progress:
        result=run(cfg,args.output,progress,args.smoke)
        connected=progress.connected
    write_json(args.output/'run.json',{'elapsed_seconds':time.monotonic()-start,
        'connected_during_run':connected,'flush_confirmed':progress.flush_ok,
        'session_status':progress.session_status,'viewer_display_confirmed':False,
        'protocol_sha256':digest(HERE/'protocol.json'),'source_sha256':digest(__file__)})
    print(json.dumps({'checks':result['checks'],'conditioning':result['conditioning'],
                      'coefficient_projectors':result['coefficient_projectors']},indent=2))


if __name__=='__main__':
    main()

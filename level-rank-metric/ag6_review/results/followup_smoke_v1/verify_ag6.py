"""Independent CPU checks of the finite AG6 Gaussian representation.

Run from the project root with its .venv interpreter. Exact benchmarks and
stochastic estimates are separate. Source archive is never modified.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time
import zipfile
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from progressrelay import Reporter

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'source' / 'NN-WZW-integration-pre-discovery-levelrank-verifiers'


def write_json(path, value):
    def convert(x):
        if isinstance(x, complex): return [x.real, x.imag]
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        raise TypeError(type(x).__name__)
    path.write_text(json.dumps(value, indent=2, default=convert, allow_nan=False)+'\n', encoding='utf-8')


def extract_source():
    archive = HERE.parent / 'NN-WZW-integration-pre-discovery-levelrank-verifiers.zip'
    manifest = json.loads((HERE/'archive_manifest.json').read_text())
    if hashlib.sha256(archive.read_bytes()).hexdigest() != manifest['archive_sha256']:
        raise ValueError('Archive hash differs from reviewed input')
    root = (HERE/'source').resolve()
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            target = (root/entry.filename).resolve()
            if not target.is_relative_to(root): raise ValueError('Unsafe archive member')
            if entry.is_dir(): target.mkdir(parents=True, exist_ok=True); continue
            data = z.read(entry)
            if target.exists() and target.read_bytes() != data:
                raise ValueError('Extracted input changed; preserving it')
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists(): target.write_bytes(data)
    sys.path.insert(0, str(SOURCE))
    from nnwzw.geometry import higher_moments as hm
    return hm


def su_generators(n):
    result = []
    for i in range(n):
        for j in range(i+1,n):
            t = np.zeros((n,n), complex); t[i,j]=t[j,i]=.5; result.append(t)
            t = np.zeros((n,n), complex); t[i,j]=-.5j; t[j,i]=.5j; result.append(t)
    for l in range(1,n):
        t=np.zeros((n,n), complex)
        for j in range(l): t[j,j]=1
        t[l,l]=-l
        result.append(t/np.sqrt(2*l*(l+1)))
    return np.array(result)


def cauchy(points):
    a=np.zeros((len(points),len(points)),complex)
    for m,z in enumerate(points):
        for n,w in enumerate(points):
            if m!=n: a[m,n]=1/(z-w)
    return a


def matrices(gens, points, indices=None, scales=None):
    a=cauchy(points); m=len(points)
    if indices is None: indices=range(m)
    s=np.ones(m) if scales is None else np.asarray(scales)
    a=a*s[None,:]/s[:,None]
    result=[]
    for t in gens:
        for j in indices:
            em=np.zeros((m,m)); em[j,j]=1
            result.append(np.kron(t,em@a))
    return np.array(result)


def realify(b):
    bd=b.conj().transpose(0,2,1)
    h=np.empty((2*len(b),b.shape[1],b.shape[2]),complex)
    h[0::2]=(b+bd)/2; h[1::2]=(b-bd)/(2j)
    return h


def gram(h):
    return np.einsum('aij,bji->ab',h,h).real


def whiten(h):
    c=gram(h); ev,v=np.linalg.eigh(c)
    if ev.min()<1e-12*ev.max(): raise ValueError('Projected covariance is singular')
    w=(v*ev**-.5)@v.T
    return np.einsum('ab,bij->aij',w,h),c,w


def cyclic_cumulant(mats, k=1):
    total=0j
    for order in itertools.permutations(range(1,len(mats))):
        p=mats[0]
        for j in order: p=p@mats[j]
        total+=np.trace(p)
    return total*k**(1-len(mats)/2)


def third_real(h,k):
    tr=np.einsum('aij,bjk,cki->abc',h,h,h,optimize=True)
    return ((tr+tr.transpose(0,2,1))/np.sqrt(k)).real


def characteristic(h,k,grid):
    out=[]
    for t in grid:
        eigen=np.linalg.eigvalsh(np.einsum('a,aij->ij',t,h))/np.sqrt(k)
        out.append(np.exp(-k*np.log(1-1j*eigen).sum()))
    return np.array(out)


def embedded_projection(n,points,scales=None):
    pauli=su_generators(2)
    mats=[]
    for t in pauli:
        full=np.zeros((n,n),complex);full[:2,:2]=t;mats.append(full)
    allb=matrices(mats,points,scales=scales)
    return allb[[0,len(points)+1,2*len(points)+2]]


def exact_checks(hm,protocol):
    pts=np.array([complex(*p) for p in protocol['points']]); rows=[]
    for n in range(2,7):
        # Archived basis is used ONLY to align indices for the independent trace check.
        g=hm.generators(n); a=cauchy(pts)
        traces=np.einsum('aij,bjk,cki->abc',g,g,g,optimize=True)
        direct=(traces-traces.transpose(0,2,1))*a[0,1]*a[1,2]*a[2,0]
        original=hm.third_tensor_exact(n,1,pts)['T3']
        f=(-2j*(traces-traces.transpose(0,2,1))).real
        q4=hm.fourth_cumulant_exact(n,1,pts)['Q4']
        p=a[0,1]*a[1,2]*a[2,3]*a[3,0]
        r=a[0,2]*a[2,1]*a[1,3]*a[3,0]
        ff=-.5*(p*np.einsum('abe,cde->abcd',f,f)+r*np.einsum('ace,bde->abcd',f,f))
        rows.append(dict(N=n,third_max_error=float(np.max(abs(direct-original))),
                         fourth_ff_max_error=float(np.max(abs(ff-q4))),
                         f_norm=float(np.sum(f*f)),I3=float(2*np.sum(f*f)/(n*n-1)),
                         I4_ratio=hm.fourth_order_invariant(n,1,pts)['I4_tilde']/(2*n)**2))
    # Full field versus projected real covariance, calculated from quadratic matrices.
    b=matrices(su_generators(2),pts); h=realify(b); c=gram(h)
    pseudo=np.einsum('aij,bji->ab',b,b)
    herm=np.einsum('aij,bij->ab',b,b.conj())
    a=cauchy(pts)
    expected_p=np.kron(np.eye(3)/2,-a*a)
    expected_c=np.kron(np.eye(3)/2,np.diag(np.sum(abs(a)**2,axis=1)))
    # Independent real finite differences on one fixed primitive sample.
    rng=np.random.default_rng(90); x=rng.normal(size=2*b.shape[1]); eps=1e-5
    def evaluate(v):
        eta=(v[:len(v)//2]+1j*v[len(v)//2:])/np.sqrt(2)
        return np.einsum('i,aij,j->a',eta.conj(),h,eta).real
    num=np.column_stack([(evaluate(x+eps*np.eye(len(x))[j])-evaluate(x-eps*np.eye(len(x))[j]))/(2*eps) for j in range(len(x))])
    eta=(x[:b.shape[1]]+1j*x[b.shape[1]:])/np.sqrt(2)
    he=np.einsum('aij,j->ai',h,eta)
    analytic=np.concatenate((np.sqrt(2)*he.real,np.sqrt(2)*he.imag),axis=1)
    # Probe extension changes old marginal covariance, despite equal old holomorphic moments.
    extra=np.append(pts,complex(*protocol['extra_point']))
    b5=matrices(su_generators(2)[:1],extra,indices=range(4))
    herm5=np.einsum('aij,bij->ab',b5,b5.conj())
    # Similarity gives unchanged holomorphic law but different whitened real law.
    similarity=[]
    for scale in ([1,1,1],[4,1,1]):
        bp=embedded_projection(2,np.array([0,1,2],complex),scale)
        hw,cv,_=whiten(realify(bp)); tr3=third_real(hw,1)
        similarity.append(dict(scales=scale,holomorphic_cubic=cyclic_cumulant(bp),
            real_covariance_eigenvalues=np.linalg.eigvalsh(cv),white_real_third_norm2=float(np.sum(tr3**2))))
    full_dir=np.ones(6)/np.sqrt(6)
    bp=embedded_projection(2,pts);hw,_,_=whiten(realify(bp))
    # A fixed full-space direction, plus the exact norm, avoids optimizing on samples.
    rng=np.random.default_rng(93); v=rng.normal(size=6);v/=np.linalg.norm(v)
    return dict(algebra=rows,covariance=dict(pseudo_formula_error=float(np.max(abs(pseudo-expected_p))),
        hermitian_formula_error=float(np.max(abs(herm-expected_c))),
        full_real_eigenvalues=np.linalg.eigvalsh(c),full_real_rank=int(np.linalg.matrix_rank(c,tol=1e-10)),
        full_real_dimension=len(c),negative_level_two_point=pseudo[0,1],positive_level_prediction=-pseudo[0,1],
        added_probe_variance_increments=np.diag(herm5-herm[:4,:4]).real),
        finite_difference_max_error=float(np.max(abs(num-analytic))),similarity=similarity,
        fixed_full_projection_cubic=cyclic_cumulant([np.einsum('a,aij->ij',v,hw)]*3),
        fixed_full_projection_direction=v)


def draw_quadratic(h,k,size,rng):
    eta=(rng.normal(size=(size,k,h.shape[1]))+1j*rng.normal(size=(size,k,h.shape[1])))/np.sqrt(2)
    return np.einsum('bki,aij,bkj->ba',eta.conj(),h,eta,optimize=True).real/np.sqrt(k)


def stochastic_check(n,k,seed,blocks,size,pts,reporter):
    gens=su_generators(n);a=cauchy(pts);dim=len(gens)
    tr=np.einsum('aij,bjk,cki->abc',gens,gens,gens,optimize=True)
    f=(-2j*(tr-tr.transpose(0,2,1))).real
    probe=a[0,1]*a[1,2]*a[2,0]; f2=np.sum(f*f)
    b=matrices(gens,pts);h=realify(b)
    selected=[0,1,6,7]  # colors (0,0,1,1) at four distinct probes
    fourth=cyclic_cumulant(b[selected],k)
    chosen=b[selected]
    pairings=sum(cyclic_cumulant(chosen[list(p)],k)*cyclic_cumulant(chosen[list(q)],k)
        for p,q in [((0,1),(2,3)),((0,2),(1,3)),((0,3),(1,2))])
    bp=embedded_projection(n,pts);hp=realify(bp);cp=gram(hp)
    rng=np.random.default_rng(seed); summaries=[]
    for _ in reporter.tqdm(range(blocks),desc=f'Independent samples N={n}, K={k}, seed={seed}',unit='blocks'):
        eta=(rng.normal(size=(size,k,n,len(pts)))+1j*rng.normal(size=(size,k,n,len(pts))))/np.sqrt(2)
        psi=np.einsum('mp,bcjp->bcjm',a,eta)
        j=np.einsum('bcim,aij,bcjm->bam',eta.conj(),gens,psi,optimize=True)/np.sqrt(k)
        cubic=np.einsum('abc,xa,xb,xc->x',f,j[:,:,0],j[:,:,1],j[:,:,2],optimize=True)/(.5j*probe*f2)
        q4=j[:,0,0]*j[:,0,1]*j[:,1,2]*j[:,1,3]-pairings
        # Covariances and expected tangent use the same actual samples.
        flateta=eta.reshape(size,k,-1)
        vals=np.einsum('bki,aij,bkj->ba',flateta.conj(),hp,flateta,optimize=True).real/np.sqrt(k)
        he=np.einsum('aij,bkj->bkai',hp,flateta,optimize=True)
        tg=2*np.einsum('bkai,bkci->ac',he,he.conj(),optimize=True).real/(size*k)
        summaries.append(dict(beta=cubic.mean(),fourth=q4.mean(),pseudo=(j[:,0,0]*j[:,0,1]).mean(),
            hermitian=(j[:,0,0]*j[:,0,1].conj()).mean(),covariance=vals.T@vals/size,tangent=tg))
    def estimate(key,target):
        v=np.array([r[key] for r in summaries]); mean=v.mean(0)
        se_real=v.real.std(axis=0,ddof=1)/np.sqrt(blocks)
        se_imag=v.imag.std(axis=0,ddof=1)/np.sqrt(blocks)
        delta=mean-target
        z=max(float(np.max(abs(delta.real)/np.maximum(se_real,1e-14))),float(np.max(abs(delta.imag)/np.maximum(se_imag,1e-14))))
        return dict(mean=mean,target=target,se_real=se_real,se_imag=se_imag,max_abs_z=z)
    result=dict(N=n,K=k,seed=seed,draws=blocks*size,
        beta=estimate('beta',1/np.sqrt(k)),fourth=estimate('fourth',fourth),
        pseudo=estimate('pseudo',-.5*a[0,1]**2),hermitian=estimate('hermitian',0),
        covariance=estimate('covariance',cp),tangent=estimate('tangent',2*cp))
    return result,summaries


def law_checks(hm,protocol):
    pts=np.array([complex(*p) for p in protocol['points']]);rng=np.random.default_rng(protocol['cf_direction_seed'])
    dirs=rng.normal(size=(protocol['cf_directions'],6));dirs/=np.linalg.norm(dirs,axis=1)[:,None]
    grid=np.concatenate([r*dirs for r in protocol['cf_radii']]);laws={};checks=[]
    for n,k in [(2,3),(3,2),(3,3)]:
        mats,u=hm.projection_matrices(n,101)
        allb=matrices(mats,pts);bp=allb[[0,5,10]]
        hw,c,w=whiten(realify(bp))
        ex=hm.exact_projected_covariance(n,k,pts,u)['cov']
        checks.append(float(np.max(abs(c-ex))))
        laws[f'archived_{n}_{k}']=characteristic(hw,k,grid)
        he,_,_=whiten(realify(embedded_projection(n,pts)))
        laws[f'embedded_{n}_{k}']=characteristic(he,k,grid)
    for r,scale in [('identity',[1,1,1,1]),('changed',protocol['similarity_probe_scales'])]:
        he,_,_=whiten(realify(embedded_projection(2,pts,scale)))
        laws[f'similarity_{r}']=characteristic(he,3,grid)
    pairs=[('archived_2_3','archived_3_2'),('embedded_2_3','embedded_3_2'),
           ('embedded_2_3','embedded_3_3'),('similarity_identity','similarity_changed')]
    rows=[dict(a=a,b=b,mean_abs_cf=float(abs(laws[a]-laws[b]).mean()),max_abs_cf=float(abs(laws[a]-laws[b]).max())) for a,b in pairs]
    return dict(comparisons=rows,archived_covariance_max_errors=checks,grid=grid,laws=laws)


def features(x,degree):
    return np.column_stack([np.prod(x[:,ix],axis=1) for d in range(1,degree+1)
        for ix in itertools.combinations_with_replacement(range(x.shape[1]),d)])


def learning_check(protocol,reporter,small=False):
    spec=protocol['learning'];pts=np.array([complex(*p) for p in protocol['points']])
    h,_,_=whiten(realify(embedded_projection(2,pts)));rows=[]
    seeds=spec['seeds'][:1] if small else spec['seeds']
    nt=500 if small else spec['train_per_class'];nv=1000 if small else spec['test_per_class']
    jobs=list(itertools.product(spec['channel_pairs'],seeds))
    for pair,seed in reporter.tqdm(jobs,desc='Finite-prior learning controls',unit='fits sets'):
        rng=np.random.default_rng(seed)
        train=np.vstack([draw_quadratic(h,k,nt,rng) for k in pair]);y=np.repeat([0.,1.],nt)
        test=np.vstack([draw_quadratic(h,k,nv,rng) for k in pair]);yt=np.repeat([0.,1.],nv)
        for degree in spec['degrees']:
            ft=features(train,degree);fv=features(test,degree)
            mu=ft.mean(0);sd=ft.std(0);ft=(ft-mu)/sd;fv=(fv-mu)/sd
            ft=np.column_stack((np.ones(len(ft)),ft));fv=np.column_stack((np.ones(len(fv)),fv))
            ridge=spec['ridge']
            def objective(w):
                logits=ft@w;pen=w.copy();pen[0]=0
                return float(np.mean(np.logaddexp(0,logits)-y*logits)+ridge/2*np.dot(pen,pen)),ft.T@(expit(logits)-y)/len(y)+ridge*pen
            fit=minimize(objective,np.zeros(ft.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':spec['max_iterations'],'ftol':1e-10})
            logits=fv@fit.x;loss=np.logaddexp(0,logits)-yt*logits
            rows.append(dict(channels=pair,seed=seed,degree=degree,train_per_class=nt,test_per_class=nv,
                test_logloss=float(loss.mean()),test_logloss_se=float(loss.std(ddof=1)/np.sqrt(len(loss))),
                accuracy=float(np.mean((logits>0)==yt)),optimizer_success=bool(fit.success),iterations=int(fit.nit)))
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--skip-learning',action='store_true');ap.add_argument('--require-connected',action='store_true')
    args=ap.parse_args()
    if args.out.exists(): ap.error('Choose a new output directory; existing evidence is preserved')
    args.out.mkdir(parents=True)
    protocol=json.loads((HERE/'protocol.json').read_text())
    for p in [HERE/'protocol.json',Path(__file__)]: shutil.copy2(p,args.out/p.name)
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'protocol.json',Path(__file__)]}
    write_json(args.out/'frozen.json',dict(hashes=hashes,python=platform.python_version(),numpy=np.__version__,device='CPU',smoke=args.smoke))
    hm=extract_source();reporter=Reporter(name='AG6 consistency review',description='Independent finite Gaussian checks on CPU')
    connected=False;status='failed';start=time.monotonic()
    try:
        connected=reporter.wait_connected(timeout=10)
        if args.require_connected and not connected: raise RuntimeError('Required relay connection unavailable')
        with reporter.task('Exact matrix derivations',total=1,unit='phases') as task:
            exact=exact_checks(hm,protocol);write_json(args.out/'exact.json',exact);task.advance()
        pts=np.array([complex(*p) for p in protocol['points']]);results=[]
        blocks=protocol['smoke_blocks'] if args.smoke else protocol['blocks']
        size=protocol['smoke_block_size'] if args.smoke else protocol['block_size']
        seeds=protocol['validation_seeds'][:1] if args.smoke else protocol['validation_seeds']
        for n,k in protocol['pairs']:
            for seed in seeds:
                result,raw=stochastic_check(n,k,seed,blocks,size,pts,reporter)
                results.append(result);write_json(args.out/f'blocks_N{n}_K{k}_seed{seed}.json',raw)
                write_json(args.out/'sampling.json',results)
        with reporter.task('Exact characteristic functions',total=1,unit='phases') as task:
            law=law_checks(hm,protocol);write_json(args.out/'laws.json',law);task.advance()
        if not args.skip_learning:
            learning=learning_check(protocol,reporter,args.smoke);write_json(args.out/'learning.json',learning)
        status='completed'
    except KeyboardInterrupt:
        status='cancelled';raise
    finally:
        before=time.monotonic();flushed=reporter.close(timeout=5,status=status)
        write_json(args.out/'relay.json',dict(connected=connected,flushed=flushed,status=status,
            shutdown_seconds=time.monotonic()-before,elapsed_seconds=time.monotonic()-start,
            viewer_display_confirmed=False))
    print(json.dumps(dict(output=str(args.out),status=status,connected=connected,flushed=flushed)))


if __name__=='__main__': main()

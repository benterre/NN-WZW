"""Exact cubic-feature risk and independent finite-prior regression repair."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import time
import numpy as np
from progressrelay import Reporter
from verify_ag6 import HERE, embedded_projection, realify, whiten, draw_quadratic, write_json


def moment_by_cycles(mats,k):
    """Gaussian quadratic-form raw moment via all permutations, independently of cumulants."""
    n=len(mats);total=0j;coeff={}
    for perm in itertools.permutations(range(n)):
        seen=set();prod=1+0j;cycles=0
        for j in range(n):
            if j in seen:continue
            cycles+=1;p=np.eye(mats[0].shape[0],dtype=complex);l=j
            while l not in seen:
                seen.add(l);p=p@mats[l];l=perm[l]
            prod*=np.trace(p)
        total+=prod*k**(cycles-n/2)
        coeff[cycles]=coeff.get(cycles,0)+prod
    return total,coeff


def cubic(x):
    z=x[:,0::2]+1j*x[:,1::2]
    return np.prod(z,axis=1).imag


def exact_moments(k):
    mu=-8/(5*np.sqrt(5*k))
    second=4+164/(25*k)+368/(125*k*k)
    return mu,second-mu*mu


def population_fit(pair):
    m0,v0=exact_moments(pair[0]);m1,v1=exact_moments(pair[1])
    mg=(m0+m1)/2;cov=(m1-m0)/2
    vg=(v0+v1)/2+(m1-m0)**2/4
    slope=cov/vg
    return np.array([-slope*mg,slope]),1-cov*cov/vg


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    if args.out.exists():ap.error('Existing evidence is preserved; choose another output path')
    args.out.mkdir(parents=True)
    proto=json.loads((HERE/'followup_protocol.json').read_text())
    inputs=[Path(__file__),HERE/'verify_ag6.py',HERE/'followup_protocol.json']
    for path in inputs:shutil.copy2(path,args.out/path.name)
    write_json(args.out/'frozen.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})
    pts=np.array([complex(*p) for p in proto['points']]);h,_,_=whiten(realify(embedded_projection(2,pts)))
    b=h[0::2]+1j*h[1::2]
    reporter=Reporter(name='AG6 cubic learning check',description='Exact risk and held-out prior regression on CPU')
    connected=reporter.wait_connected(timeout=10);status='failed'
    try:
        exact=[]
        with reporter.task('Exact cubic variance',total=4,unit='channel counts') as task:
            for k in [1,2,3,8]:
                abs2,coeff_abs=moment_by_cycles(list(b)+list(b.conj().transpose(0,2,1)),k)
                square,coeff_sq=moment_by_cycles(list(b)+list(b),k)
                second=((abs2-square.real)/2).real
                mean=moment_by_cycles(list(b),k)[0].imag
                mu,var=exact_moments(k)
                exact.append(dict(K=k,mean=mean,second=second,variance=second-mean*mean,
                    mean_error=abs(mean-mu),second_error=abs(second-var-mu*mu),
                    abs2_cycle_coefficients=coeff_abs,square_cycle_coefficients=coeff_sq))
                task.advance()
        write_json(args.out/'exact_cubic_risk.json',dict(moments=exact,
            populations=[dict(channels=p,coefficients=population_fit(p)[0],risk=population_fit(p)[1]) for p in proto['pairs']]))
        seeds=proto['seeds'][:1] if args.smoke else proto['seeds']
        nt=500 if args.smoke else proto['train_per_class'];nv=1000 if args.smoke else proto['test_per_class']
        rows=[]
        for pair,seed in reporter.tqdm(list(itertools.product(proto['pairs'],seeds)),desc='Symmetry cubic regression',unit='experiments'):
            rng=np.random.default_rng(seed)
            train=np.concatenate([cubic(draw_quadratic(h,k,nt,rng)) for k in pair]);y=np.repeat([-1.,1.],nt)
            design=np.column_stack([np.ones(len(train)),train]);fit=np.linalg.lstsq(design,y,rcond=None)[0]
            # Fixed blocks keep temporary memory bounded, with each test draw used once.
            obs=[]
            for label,k in zip([-1.,1.],pair):
                pieces=[]
                for offset in range(0,nv,5000):
                    pieces.append(cubic(draw_quadratic(h,k,min(5000,nv-offset),rng)))
                g=np.concatenate(pieces);obs.append((label,g))
            for name,coef in [('fitted',fit),('population',population_fit(pair)[0])]:
                delta=np.concatenate([1-(label-coef[0]-coef[1]*g)**2 for label,g in obs])
                rows.append(dict(channels=pair,seed=seed,estimator=name,coefficients=coef,
                    test_mse=1-delta.mean(),improvement=delta.mean(),paired_se=delta.std(ddof=1)/np.sqrt(len(delta)),
                    train_per_class=nt,test_per_class=nv))
            write_json(args.out/'regression.json',rows)
        status='completed'
    except KeyboardInterrupt:status='cancelled';raise
    finally:
        before=time.monotonic();flushed=reporter.close(timeout=5,status=status)
        write_json(args.out/'relay.json',dict(connected=connected,flushed=flushed,status=status,
            shutdown_seconds=time.monotonic()-before,viewer_display_confirmed=False))
    print(json.dumps(dict(output=str(args.out),status=status,connected=connected,flushed=flushed)))


if __name__=='__main__':main()

"""Independent audit of actual finite-Fourier angular charged-seed probes.

No finite-width CAR or KZ equation is imposed. The empirical Berezin pairing
is evaluated from the actual even/odd Bessel features and then Wick contracted.
"""
from pathlib import Path
import json
import numpy as np
from scipy.integrate import quad
from scipy.special import jv

ROOT=Path(__file__).resolve().parent

def projectors():
    pairs=[(i,j) for i in range(6) for j in range(i+1,6)]
    lookup={p:k for k,p in enumerate(pairs)}
    swap=np.zeros((15,15))
    for k,(i,j) in enumerate(pairs):
        ri,ai=divmod(i,3);rj,aj=divmod(j,3)
        u,v=3*rj+ai,3*ri+aj
        swap[lookup[tuple(sorted((u,v)))],k]=1 if u<v else -1
    return pairs,(np.eye(15)+swap)/2,(np.eye(15)-swap)/2

def sample(width,seed,lo=.2,hi=3.,epsilon=.3):
    rng=np.random.default_rng(seed)
    u=rng.random(width)
    p=-np.log(np.exp(-epsilon*lo)-u*(np.exp(-epsilon*lo)-np.exp(-epsilon*hi)))/epsilon
    angle=rng.uniform(-np.pi,np.pi,width)
    return p,angle,(np.exp(-epsilon*lo)-np.exp(-epsilon*hi))/epsilon

def raw_mode(p,angle,Z,n,radius):
    # Coefficients of xi and bar-xi before global sqrt(i Z/L).
    W=p*np.exp(1j*angle)
    value=np.sqrt(2*W)*(1j**n)*jv(n,2*p*radius)*np.exp(-1j*n*angle)
    u=value if n%2==0 else np.zeros_like(value)
    v=value if n%2 else np.zeros_like(value)
    pref=np.sqrt(1j*Z/len(p))*p**(-.5)*radius**n
    return pref*u,pref*v

def empirical_pair(p,angle,Z,n,m,outer,inner):
    a,b=raw_mode(p,angle,Z,n,outer)
    c,d=raw_mode(p,angle,Z,m,inner)
    return np.sum(a*d-b*c)

def pf4(M):
    return M[0,1]*M[2,3]-M[0,2]*M[1,3]+M[0,3]*M[1,2]

def q2_gram(kappa,pairs):
    # Bra ordering psi_J psi_I is dual to ket tildepsi_I tildepsi_J.
    gram=np.empty((15,15),complex)
    for a,(i,j) in enumerate(pairs):
        for b,(k,l) in enumerate(pairs):
            channels=[j,i,k,l]
            M=np.zeros((4,4),complex)
            for r in [0,1]:
                for s in [2,3]:
                    M[r,s]=kappa*(channels[r]==channels[s]);M[s,r]=-M[r,s]
            gram[a,b]=pf4(M)
    return gram

def main():
    pairs,P9,P6=projectors()
    assert np.linalg.matrix_rank(P9)==9 and np.linalg.matrix_rank(P6)==6
    seed=np.eye(15)[:,pairs.index((0,4))]
    V=np.column_stack([P9@seed,P6@seed]);V/=np.linalg.norm(V,axis=0)
    assert np.max(abs(V.T@V-np.eye(2)))<1e-14
    outer,inner=1.4,.6
    rows=[]
    for L in [1,2,8,32,128,512]:
        p,phi,Z=sample(L,90000+L)
        kappa=empirical_pair(p,phi,Z,1,0,outer,inner)
        independent=2*Z*outer*np.mean(jv(1,2*p*outer)*jv(0,2*p*inner))
        assert abs(kappa-independent)<1e-13
        gram=q2_gram(kappa,pairs)
        assert np.max(abs(gram-kappa*kappa*np.eye(15)))<1e-13
        response=V.T@gram@V
        rows.append(dict(width=L,kappa_real=float(kappa.real),kappa_imag=float(kappa.imag),
                         direct_feature_vs_Bessel_error=float(abs(kappa-independent)),
                         q2_gram_max_error=float(np.max(abs(gram-kappa*kappa*np.eye(15)))),
                         channel_response_rank=int(np.linalg.matrix_rank(response,tol=1e-12)),
                         channel_response_real=response.real.tolist()))
    # The finite-width ensemble mean of a charged degree4 measurement includes
    # feature collisions: E[kappa_L²]=mu²+Var(single-feature contribution)/L.
    lo,hi,eps=.2,3.,.3
    Z=(np.exp(-eps*lo)-np.exp(-eps*hi))/eps
    f=lambda p:2*Z*outer*jv(1,2*p*outer)*jv(0,2*p*inner)
    mu=quad(lambda p:np.exp(-eps*p)/Z*f(p),lo,hi,epsabs=1e-12)[0]
    second=quad(lambda p:np.exp(-eps*p)/Z*f(p)**2,lo,hi,epsabs=1e-12)[0]
    variance=second-mu*mu
    means=[]
    for L in [8,32,128,512]:
        estimates=[]
        for rep in range(2000):
            p,_,_=sample(L,11000000+10000*L+rep)
            estimates.append(float(np.mean(f(p)))**2)
        truth=mu*mu+variance/L
        est=np.array(estimates)
        means.append(dict(width=L,exact_mean_charged_seed_norm=truth,
                          Wick_of_mean_kernel=mu*mu,finite_width_collision=variance/L,
                          MC_mean=float(est.mean()),MC_standard_error=float(est.std(ddof=1)/np.sqrt(len(est)))))
    # Regulator path is separate from the finite-width experiment, and only
    # checks elementary means. It cannot certify composite/KZ limits.
    regulator=[]
    for lo,hi,eps in [(.2,3.,.3),(.05,12.,.15),(.01,40.,.05)]:
        mean=2*outer*quad(lambda p:np.exp(-eps*p)*jv(1,2*p*outer)*jv(0,2*p*inner),lo,hi,epsabs=1e-11,limit=300)[0]
        regulator.append(dict(pmin=lo,pmax=hi,epsilon=eps,mean_crossradius_pair=mean,elementary_CAR_limit_error=abs(mean-1)))
    result=dict(scope='Actual finite-neural angular charge±2 seed observables, not individual KZ blocks',
                field='Fourier-Berezin alpha=.5 at declared annular regulator',
                radius_outer=outer,radius_inner=inner,normalization='No conditional inverse/whitening; original R^n angular rescaling only',
                sector_projector_ranks=[9,6],rows=rows,ensemble_means=means,
                regulator_elementary_check=regulator,
                unresolved='Ward/descendant matching beyond tested seeds and native four-point KZ identification remain separate gates')
    (ROOT/'ANGULAR_SEED_AUDIT.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()

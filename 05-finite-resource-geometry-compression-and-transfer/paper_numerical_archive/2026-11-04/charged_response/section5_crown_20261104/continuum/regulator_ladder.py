"""Original-law regulator/width ladder with analytic bias bounds.
Preserves prior outputs. Actual mode moments use exact collision bookkeeping;
regulator/finite-width bounds are separate from numerical reference validation.
"""
from pathlib import Path
import sys,json,hashlib,datetime,math,time,gc
import numpy as np

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parents[1]/'section5_finite_neural_20261104'
sys.path.insert(0,str(OLD/'ensemble_mode'))
from exact_mode_expectation import ModeMoments,coefficients,response,partitions

VARIABLES=((1,1),(1,3),(2,2),(3,1),(3,3))
A=np.array([.5**(1-k) for n,k in VARIABLES])
HARMONICS=np.array([k-n for n,k in VARIABLES])
POLYNOMIALS=OLD/'ensemble_mode/MODE_POLYNOMIALS.npz'
REFERENCE=OLD/'identification/finitegrade_frozen/REFERENCE.npz'

def ak(n,k):
    return math.prod(4*n*n-(2*j-1)**2 for j in range(1,k+1))/(math.factorial(k)*8**k) if k else 1.

def hankel_bound_factor(n,z):
    # DLMF10.17(iii), ell=3>=max(n-1/2,1) for n<=3.
    # H1/H2 truncation plus first neglected coefficient bounds J by triangle.
    return sum(abs(ak(abs(n),k))/z**k for k in range(4))

B0=np.array([math.sqrt(2)*a if abs(1-k)==0 else a for (n,k),a in zip(VARIABLES,A)])
D=np.array([2*a/(math.pi*math.sqrt(.5))*hankel_bound_factor(n,20)*hankel_bound_factor(abs(1-k),10)
            for (n,k),a in zip(VARIABLES,A)])

class Bounds:
    def __init__(self,epsilon,lower,upper):
        self.epsilon=epsilon;self.lower=lower;self.upper=upper
        self.Z=(np.exp(-epsilon*lower)-np.exp(-epsilon*upper))/epsilon
        # Exact full-radial regulated point kernel differs fromCauchy by
        # epsilon/(delta sqrt(epsilon²+4|delta|²)). R-S=.5.
        field=epsilon/(2*.5**2)+1.5*lower**2+2*np.exp(-epsilon*upper)/epsilon
        self.diag_delta=A*field
        self.cache={};self.partition_cache={}
    def block(self,types):
        types=tuple(types);r=len(types)
        if int(HARMONICS[list(types)].sum())!=0:return 0.
        if r==1:return float(1+self.diag_delta[types[0]])
        # |g_i|<=Z B0_i on[0,10]; <=Z D_i/p above10.
        integral=10*np.prod(B0[list(types)])+np.prod(D[list(types)])*10**(1-r)/(r-1)
        return float(self.Z**(r-1)*integral)
    def monomial_regulator(self,exponents):
        if exponents[1] or exponents[3]:return 0.
        return float(np.prod((1+self.diag_delta)**exponents)-1)
    def monomial_width(self,exponents,L):
        key=(tuple(exponents),L)
        if key in self.cache:return self.cache[key]
        types=tuple(i for i,n in enumerate(exponents) for _ in range(int(n)));r=len(types)
        if r not in self.partition_cache:self.partition_cache[r]=list(partitions(tuple(range(r))))
        singleton_product=math.prod(self.block((i,)) for i in types)
        distinct=math.prod(1-j/L for j in range(r)) if L>=r else 0.
        total=(1-distinct)*singleton_product
        for part in self.partition_cache[r]:
            b=len(part)
            if b==r or b>L:continue
            factor=math.prod(range(L-b+1,L+1))/(L**r)
            for block in part:
                factor*=self.block(tuple(types[i] for i in block))
                if factor==0:break
            total+=factor
        self.cache[key]=float(total);return float(total)

def coefficient_budget(data,side,bounds,L,kind):
    arrays=[]
    for c in range(2):
        grades=[]
        for n in range(3):
            exponents=data[f'{side}_c{c}_n{n}_exponents']
            co=np.abs(data[f'{side}_c{c}_n{n}_coefficients'])
            values=np.array([bounds.monomial_regulator(e) if kind=='regulator' else bounds.monomial_width(e,L) for e in exponents])
            grades.append(values@co)
        arrays.append(grades)
    return np.array(arrays)

def matrix_bound(data,side,coef_bound,xs,normalizer):
    raw=response(data,side,coef_bound,xs)
    # All absolute coefficient/powerbounds are nonnegative; right normalization
    # uses entrywise abs and does not renormalize any native output.
    return raw@np.abs(normalizer)

def gamma_gaussian_coefficients(data,means):
    out={}
    for side in ['su2_3','su3_2']:
        channels=[]
        for c in range(2):
            grades=[]
            for n in range(3):
                ex=data[f'{side}_c{c}_n{n}_exponents'];co=data[f'{side}_c{c}_n{n}_coefficients']
                grades.append(np.prod(means[None,:]**ex,axis=1)@co)
            channels.append(grades)
        out[side]=np.array(channels)
    return out

def main():
    start=time.perf_counter()
    spec={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'status':'Prospective original-law continuum ladder before new outcomes; prior eps.02 result known',
          'epsilon_ladder':[.2,.1,.05,.02,.01,.005,.002,.001,.0005],
          'alpha':.5,'lower_rule':'epsilon²','upper_rule':'(log(16)-3log(epsilon))/epsilon',
          'width_rules':{'fixed131072':131072,'moderate_joint':'ceil(16/epsilon²)','conservative_joint':'ceil(1000/epsilon²)'},
          'quadrature_orders':[16,24],'domain':'unchanged prior34nodegrid in[.1,.4],x0=.2,CARgrade2normalization',
          'metric':'fullresponsematrixFrobeniusRRMS; uniformnodeerror separately',
          'primary_endpoint':'conservativejoint at epsilon.0005: report1%aggregatebudget forbothsides; no uniform1%claim',
          'proof_scope':'analytic regulator/width majorants plus numericallyvalidated fixedgrade reference; not outward-roundedinterval KZ certification',
          'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),POLYNOMIALS,REFERENCE,OLD/'ensemble_mode/exact_mode_expectation.py']}}
    path=ROOT/'FROZEN_PROTOCOL.json'
    if path.exists():raise RuntimeError('Preserve frozen ladder; use versioned newdirectory for rerun.')
    path.write_text(json.dumps(spec,indent=2)+'\n')
    data=np.load(POLYNOMIALS);ref=np.load(REFERENCE);xs=ref['x']
    norms={'su2_3':ref['source_normalizer'],'su3_2':ref['target_normalizer']}
    kzs={'su2_3':ref['source_KZ'],'su3_2':ref['target_KZ']}
    cars={'su2_3':ref['source_CAR_grade2'],'su3_2':ref['target_CAR_grade2']}
    rows=[];arrays={'x':xs};gamma_rows=[]
    for eps in spec['epsilon_ladder']:
        lower=eps**2;upper=(math.log(16)-3*math.log(eps))/eps
        low=ModeMoments(order=16,eps=eps,lower=lower,upper=upper)
        high=ModeMoments(order=24,eps=eps,lower=lower,upper=upper)
        bound=Bounds(eps,lower,upper)
        means=np.array([high.moment((i,)) for i in range(5)])
        gcfs=gamma_gaussian_coefficients(data,means)
        ideal=np.array([1.,0.,1.,0.,1.]);actual_diag_error=abs(means-ideal)
        assert all(actual_diag_error[i]<=bound.diag_delta[i]+1e-10 for i in [0,2,4])
        gamma_rows.append({'epsilon':eps,'lower':lower,'upper':upper,'Z':high.Z,'means':means.tolist(),
                           'diagonal_Cauchy_error':[float(actual_diag_error[i]) for i in [0,2,4]],
                           'analytic_diagonal_error_bounds':[float(bound.diag_delta[i]) for i in [0,2,4]]})
        regimes={'fixed131072':131072,'moderate_joint':math.ceil(16/eps**2),'conservative_joint':math.ceil(1000/eps**2)}
        for regime,L in regimes.items():
            ca,cb=coefficients(data,low,L),coefficients(data,high,L)
            for side in cb:
                quad=max(float(abs(ca[side]-cb[side]).max()),0.)
                assert quad<1e-9*max(1.,float(abs(cb[side]).max()))
                u=response(data,side,cb[side],xs)@norms[side]
                gaussian=response(data,side,gcfs[side],xs)@norms[side]
                kz,car=kzs[side],cars[side];den=np.linalg.norm(kz)
                grade=float(np.linalg.norm(car-kz)/den)
                regulator=float(np.linalg.norm(gaussian-car)/den)
                width=float(np.linalg.norm(u-gaussian)/den)
                full=float(np.linalg.norm(u-kz)/den)
                rb=matrix_bound(data,side,coefficient_budget(data,side,bound,L,'regulator'),xs,norms[side])
                wb=matrix_bound(data,side,coefficient_budget(data,side,bound,L,'width'),xs,norms[side])
                rbound=float(np.linalg.norm(rb)/den);wbound=float(np.linalg.norm(wb)/den)
                assert regulator<=rbound+1e-10,(eps,regime,side,'reg',regulator,rbound)
                assert width<=wbound+1e-10,(eps,regime,side,'width',width,wbound)
                budget=grade+rbound+wbound
                assert full<=budget+1e-10
                rows.append({'epsilon':eps,'regime':regime,'L':L,'side':side,
                             'grade_RRMS':grade,'regulator_RRMS':regulator,'finite_width_RRMS':width,
                             'actual_total_RRMS':full,'max_node_relative':max(float(np.linalg.norm(a-b)/np.linalg.norm(b)) for a,b in zip(u,kz)),
                             'analytic_regulator_budget':rbound,'analytic_width_budget':wbound,
                             'combined_triangle_budget':budget,'sub1percent_actual':full<.01,'sub1percent_budget':budget<.01,
                             'quad16vs24_coefficient_max':quad,'L_times_epsilon':L*eps})
                arrays[f'eps{eps}_{regime}_{side}']=u
        del low,high;gc.collect()
        (ROOT/'PARTIAL_RESULTS.json').write_text(json.dumps({'rows':rows,'gamma':gamma_rows},indent=2)+'\n')
        print('completed',eps,'upper',upper,'conservativeL',regimes['conservative_joint'],flush=True)
    np.savez(ROOT/'CONTINUUM_RESPONSES.npz',**arrays)
    result={'status':'COMPLETED_ALL_FROZEN_REGIMES','protocol':spec,'rows':rows,'gamma':gamma_rows,
            'elapsed_seconds':time.perf_counter()-start,'theoretical_tail_constants':{'small_p_B0':B0.tolist(),'large_p_D':D.tolist()},
            'primary_endpoint':[r for r in rows if r['epsilon']==.0005 and r['regime']=='conservative_joint'],
            'reference_note':'Grade2 floor prevents uniform1%onunchangedgrid even at exactCAR; aggregateRRMS can bebelow1%.',
            'certificate_note':'Analyticbiasmajorants evaluatedinfloat64; quadraturevalidated byrefinement. No outward-roundedintervalcertificateclaimed.'}
    (ROOT/'RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['primary_endpoint'],indent=2))

if __name__=='__main__':main()

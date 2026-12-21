"""True finite-width two-stage expectation of grade<=2 angular charged probes.
All polynomial coefficients come from physical Fock/Riesz arrays; nofit/KZinput.
Every repeated-frequency term is retained by exact set-partition bookkeeping.
"""
from pathlib import Path
import sys,json,itertools,math,time,hashlib
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import jv
from scipy.integrate import quad

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'identification'))
from neural_mode_substitution import mean_modes
from extract_mode_polynomials import VARIABLES

def partitions(items):
    if not items:yield [];return
    for parts in partitions(items[1:]):
        yield [(items[0],)]+parts
        for i,block in enumerate(parts):yield parts[:i]+[(items[0],)+block]+parts[i+1:]

class ModeMoments:
    def __init__(self,order=24,eps=.02,lower=.001,upper=400.,R=1.,S=.5):
        self.eps,self.lower,self.upper,self.R,self.S=eps,lower,upper,R,S
        self.Z=(np.exp(-eps*lower)-np.exp(-eps*upper))/eps
        # Unit-width panels resolve oscillatory products uniformly; refinement
        # changes the per-panel Gauss order, not a data-dependent tail cut.
        breaks=np.r_[lower,np.arange(math.ceil(lower),math.floor(upper)+1),upper]
        breaks=np.unique(breaks);x,w=leggauss(order)
        p=((breaks[1:]+breaks[:-1])[:,None]/2+(breaks[1:]-breaks[:-1])[:,None]/2*x).ravel()
        weights=((breaks[1:]-breaks[:-1])[:,None]/2*w).ravel()*np.exp(-eps*p)/self.Z
        self.p,self.weights=p,weights;g=[];harmonics=[]
        for ni,ki in VARIABLES:
            n,k=ni+1,ki+1
            radial=-2*((-1)**n)*self.Z*(1j**(n-k))*R**n*S**(1-k)*jv(n,2*p*R)*jv(1-k,2*p*S)
            assert abs(radial.imag).max()<1e-12
            g.append(radial.real);harmonics.append(k-n)
        self.g=np.array(g);self.harmonics=np.array(harmonics);self.cache={};self.partition_cache={}
    def moment(self,types):
        key=tuple(sorted(types))
        if key in self.cache:return self.cache[key]
        if int(self.harmonics[list(types)].sum())!=0:value=0.
        else:value=float(np.sum(self.weights*np.prod(self.g[list(types)],axis=0)))
        self.cache[key]=value;return value
    def empirical_product(self,exponents,L):
        types=tuple(i for i,n in enumerate(exponents) for _ in range(int(n)))
        total=0.;r=len(types)
        if r not in self.partition_cache:self.partition_cache[r]=list(partitions(tuple(range(r))))
        for parts in self.partition_cache[r]:
            b=len(parts)
            if b>L:continue
            factor=math.prod(range(L-b+1,L+1))/(L**r)
            for block in parts:
                factor*=self.moment(tuple(types[i] for i in block))
                if factor==0:break
            total+=factor
        return total

def coefficients(data,moments,L):
    out={}
    for side in ['su2_3','su3_2']:
        channels=[]
        for c in range(2):
            grades=[]
            for n in range(3):
                exp=data[f'{side}_c{c}_n{n}_exponents'];weights=data[f'{side}_c{c}_n{n}_coefficients']
                vals=np.array([moments.empirical_product(e,L) for e in exp])
                grades.append(vals@weights)
            channels.append(np.array(grades))
        out[side]=np.array(channels)
    return out

def response(data,side,coef,xs):
    curves=[]
    for c in range(2):
        alpha=float(data[f'{side}_c{c}_alpha']);powers=np.array([[x**(alpha+n) for n in range(3)] for x in xs])
        curves.append(powers@coef[c])
    return np.stack(curves).transpose(1,2,0)

def main():
    start=time.perf_counter();data=np.load(ROOT/'MODE_POLYNOMIALS.npz')
    a=ModeMoments(order=16);b=ModeMoments(order=28)
    widths=[4,16,64,256,32768,131072,524288,2097152]
    reference=np.load(ROOT.parent/'identification/finitegrade_frozen/REFERENCE.npz')
    xs=reference['x'];P,P0=reference['P'],reference['P0'];f=xs**(1/6)*(1-xs)**(1/3)
    normalizers={'su2_3':reference['source_normalizer'],'su3_2':reference['target_normalizer']}
    arrays={'x':xs,'P':P,'P0':P0,'source_normalizer':normalizers['su2_3'],'target_normalizer':normalizers['su3_2']}
    rows=[]
    def relative(x,y):return float(np.linalg.norm(x-y)/np.linalg.norm(y))
    maxquad=0.
    for L in widths:
        ca,cb=coefficients(data,a,L),coefficients(data,b,L)
        quaderr=max(float(abs(ca[side]-cb[side]).max()) for side in cb)
        scale=max(1.,max(float(abs(v).max()) for v in cb.values()))
        assert quaderr<1e-10*scale,(L,quaderr,scale);maxquad=max(maxquad,quaderr)
        values={side:response(data,side,coef,xs)@normalizers[side] for side,coef in cb.items()}
        for side,coef in cb.items():
            arrays[f'L{L}_{side}_coefficients']=coef
            arrays[f'L{L}_{side}_response']=values[side]
        errors=[]
        for side,prefix in [('su2_3','source'),('su3_2','target')]:
            exact=reference[f'{prefix}_KZ'];car=reference[f'{prefix}_CAR_grade2'];u=values[side]
            errors.append({'side':side,'RRMS_to_full_KZ':relative(u,exact),'RRMS_to_CAR_grade2':relative(u,car),
                           'max_node_relative_to_KZ':max(float(np.linalg.norm(v-w)/np.linalg.norm(w)) for v,w in zip(u,exact))})
        pairing=np.einsum('n,nji,jk,nkl->nil',f,values['su2_3'],P,values['su3_2'])
        rows.append({'L':L,'coefficient_quad16_vs28_max':quaderr,'errors':errors,
                     'product_of_mean_response_flat_pairing_RRMS':float(np.linalg.norm(pairing-P0)/np.sqrt(len(xs))/np.linalg.norm(P0)),
                     'warning':'Pairing ofmeans is notthemean ofshared-bankbilinearpairing; individualresponsemeans are thetruefiniteLtwo-stageexpectations.'})
    # Independent adaptive radial quadrature for the highest one-feature moment.
    Z=b.Z
    def radial_g_a(p):return 2*Z*jv(1,2*p)*jv(0,p)
    exact_a6=quad(lambda p:np.exp(-b.eps*p)/Z*radial_g_a(p)**6,b.lower,b.upper,
                  epsabs=1e-7,epsrel=1e-10,limit=2000)[0]
    a6check=abs(exact_a6-b.moment((0,0,0,0,0,0)))
    assert a6check<1e-9*max(1.,abs(exact_a6))
    gamma_mean=mean_modes(.02,400.)
    mean_checks=[]
    for v,(n,k) in enumerate(VARIABLES):mean_checks.append(abs(b.moment((v,))-gamma_mean[n,k]))
    assert max(mean_checks)<1e-9
    np.savez(ROOT/'FINITE_L_MODE_EXPECTATIONS.npz',**arrays)
    record={'status':'PASS exactfiniteLtwo-stageangularsewingexpectationatgrade<=2',
            'observable':'samefixedconditionallyWickorderedphysicalRieszpolynomialsanddeclaredgradereadout; noKZcoefficientsinserted',
            'method':'exactcombinatorialΓpolynomial,fullsetpartitionfrequencyaverage,analyticangularselection,compositeGaussradialquadrature',
            'radial_law':{'alpha':.5,'epsilon':.02,'lower':.001,'upper':400.,'R':1.,'S':.5},
            'quadrature_orders':[16,28],'max_coefficient_refinement_error':maxquad,
            'one_feature_a6_adaptive_quad_abs_error':float(a6check),
            'one_feature_a6_value':float(exact_a6),'single_factor_vs_independent_mode_means_max':float(max(mean_checks)),
            'moment_cache_size':len(b.cache),'rows':rows,'elapsed_seconds':time.perf_counter()-start,
            'scope_warning':'FinitegradeangularsewingisnotbarepointfourpointWZWblocktheorem; fixedregulatordifferentfromCARlimit.'}
    (ROOT/'FINITE_L_MODE_EXPECTATIONS.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))

if __name__=='__main__':main()

"""Prospective D3 actual-neural full-ensemble regulator ladder.
Uses fixed physical determinant polynomials, never KZ coefficients as readoutdata.
"""
from pathlib import Path
import sys,json,math,hashlib,datetime,gc,time
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import jv

ROOT=Path(__file__).resolve().parent
LEGACY=ROOT.parents[1]/'section5_finite_neural_20261104'
sys.path.insert(0,str(LEGACY/'ensemble_mode'))
from exact_mode_expectation import ModeMoments
from regulator_ladder import Bounds,hankel_bound_factor

POLY=ROOT.parent/'audit/GRADE3_MODE_POLYNOMIALS.npz'
META=ROOT.parent/'audit/GRADE3_POLYNOMIAL_EXTRACTION.json'
REF=LEGACY/'identification/finitegrade_frozen/REFERENCE.npz'
VARIABLES=tuple(tuple(p) for p in json.loads(META.read_text())['variables'])
HARM=np.array([k-n for n,k in VARIABLES]);AA=np.array([.5**(-k) for n,k in VARIABLES])

def bound_q(n,z):
    ell=max(1,math.ceil(abs(n)-.5))
    def a(k):return math.prod(4*n*n-(2*j-1)**2 for j in range(1,k+1))/(math.factorial(k)*8**k) if k else 1.
    return sum(abs(a(k))/z**k for k in range(ell+1))

B0=np.array([math.sqrt(2)*a if k==0 else a for (n,k),a in zip(VARIABLES,AA)])
DD=np.array([2*a/(math.pi*math.sqrt(.5))*bound_q(n+1,20)*bound_q(k,10)
             for (n,k),a in zip(VARIABLES,AA)])

class GeneralMoments(ModeMoments):
    def __init__(self,eps,lower,upper,order):
        self.eps,self.lower,self.upper,self.R,self.S=eps,lower,upper,1.,.5
        self.Z=(np.exp(-eps*lower)-np.exp(-eps*upper))/eps
        breaks=np.unique(np.r_[lower,np.arange(math.ceil(lower),math.floor(upper)+1),upper]);x,w=leggauss(order)
        self.p=((breaks[1:]+breaks[:-1])[:,None]/2+(breaks[1:]-breaks[:-1])[:,None]/2*x).ravel()
        self.weights=((breaks[1:]-breaks[:-1])[:,None]/2*w).ravel()*np.exp(-eps*self.p)/self.Z
        g=[]
        for ni,ki in VARIABLES:
            n,k=ni+1,ki+1
            a=-2*(-1)**n*self.Z*1j**(n-k)*.5**(1-k)*jv(n,2*self.p)*jv(1-k,self.p)
            assert abs(a.imag).max()<1e-12;g.append(a.real)
        self.g=np.array(g);self.harmonics=HARM;self.cache={};self.partition_cache={};self.products={}
    def empirical_product(self,exponents,L):
        key=(tuple(exponents),L)
        if key not in self.products:self.products[key]=super().empirical_product(exponents,L)
        return self.products[key]

class GeneralBounds(Bounds):
    def __init__(self,eps,lower,upper):
        self.epsilon,self.lower,self.upper=eps,lower,upper
        self.Z=(np.exp(-eps*lower)-np.exp(-eps*upper))/eps
        self.diag_delta=AA*(2*eps+1.5*lower**2+2*np.exp(-eps*upper)/eps)
        self.cache={};self.partition_cache={}
    def block(self,types):
        r=len(types)
        if HARM[list(types)].sum()!=0:return 0.
        if r==1:return float(1+self.diag_delta[types[0]])
        return float(self.Z**(r-1)*(10*np.prod(B0[list(types)])+np.prod(DD[list(types)])*10**(1-r)/(r-1)))
    def monomial_regulator(self,exponent):
        if any(e and h for e,h in zip(exponent,HARM)):return 0.
        return float(np.prod((1+self.diag_delta)**exponent)-1)

def coefficients(data,means=None,moments=None,L=None,kind=None,bounds=None):
    out={}
    for side in ['su2_3','su3_2']:
        channels=[]
        for c in range(2):
            grades=[]
            for n in range(4):
                ex=data[f'{side}_c{c}_n{n}_exponents'];co=data[f'{side}_c{c}_n{n}_coefficients']
                if means is not None:vals=np.prod(means[None,:]**ex,axis=1)
                elif moments is not None:vals=np.array([moments.empirical_product(e,L) for e in ex])
                else:
                    vals=np.array([bounds.monomial_regulator(e) if kind=='regulator' else bounds.monomial_width(e,L) for e in ex]);co=np.abs(co)
                grades.append(vals@co)
            channels.append(grades)
        out[side]=np.array(channels)
    return out

def response(data,side,coef,xs):
    raw=[]
    for c in range(2):
        alpha=float(data[f'{side}_c{c}_alpha']);power=np.array([[x**(alpha+n) for n in range(4)] for x in xs]);raw.append(power@coef[c])
    return np.array(raw).transpose(1,2,0)

def main():
    protocol=ROOT/'GRADE3_PROTOCOL.json'
    spec={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'status':'Prospective D3 physical-state actual-neural expectation ladder before new outcomes;D2outcomesknown',
          'epsilon_ladder':[.02,.005,.002,.001,.0005],
          'widths':[131072,2097152,33554432],
          'additional_width':'ceil(1000/epsilon²)',
          'lower':'epsilon²','upper':'(log32−3logepsilon)/epsilon','alpha':.5,
          'reference':'unchanged priorxgrid,KZbasisU(.2)=I;nativeD3normalizationderivedonlyfromCARcoeffs',
          'quadrature':[16,24],
          'primary_precision_cell':{'epsilon':.001,'L':2097152,'metric':'uniformmaxnodephysicalerror<.01 inbothsides;reportallcells'},
          'scope':'finitegrade3actualangularneuralchargedpolynomials; nobarepointallgradeclaim',
          'variables':VARIABLES,
          'dependencies':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),POLY,META,REF]}}
    if protocol.exists():raise RuntimeError('Preserve oldfreeze;newversionrequired.')
    protocol.write_text(json.dumps(spec,indent=2)+'\n')
    start=time.perf_counter();data=np.load(POLY);ref=np.load(REF);xs=ref['x'];ideal=np.array([float(n==k) for n,k in VARIABLES])
    carcf=coefficients(data,means=ideal);normalizers={side:np.linalg.inv(response(data,side,cf,[.2])[0]) for side,cf in carcf.items()}
    cars={side:response(data,side,cf,xs)@normalizers[side] for side,cf in carcf.items()}
    kzs={'su2_3':ref['source_KZ'],'su3_2':ref['target_KZ']}
    arrays={'x':xs,'P':ref['P'],'P0':ref['P0']}
    for side in cars:arrays[f'{side}_CAR_grade3']=cars[side];arrays[f'{side}_normalizer']=normalizers[side];arrays[f'{side}_KZ']=kzs[side]
    rows=[];gammas=[]
    for eps in spec['epsilon_ladder']:
        lower=eps**2;upper=(math.log(32)-3*math.log(eps))/eps
        lo=GeneralMoments(eps,lower,upper,16);hi=GeneralMoments(eps,lower,upper,24);bound=GeneralBounds(eps,lower,upper)
        means=np.array([hi.moment((i,)) for i in range(len(VARIABLES))]);gcf=coefficients(data,means=means)
        assert all(abs(means[i]-1)<=bound.diag_delta[i]+1e-10 for i,(n,k) in enumerate(VARIABLES) if n==k)
        gammas.append({'epsilon':eps,'lower':lower,'upper':upper,'mean_diagonal':[means[i] for i,(n,k) in enumerate(VARIABLES) if n==k]})
        widths=spec['widths']+[math.ceil(1000/eps**2)]
        for L in widths:
            ca,cb=coefficients(data,moments=lo,L=L),coefficients(data,moments=hi,L=L)
            regbounds=coefficients(data,kind='regulator',bounds=bound,L=L);wbounds=coefficients(data,kind='width',bounds=bound,L=L)
            for side in cb:
                norm=normalizers[side];kz=kzs[side];car=cars[side];den=np.linalg.norm(kz)
                quad=float(abs(ca[side]-cb[side]).max());assert quad<1e-9*max(1.,float(abs(cb[side]).max()))
                u=response(data,side,cb[side],xs)@norm;g=response(data,side,gcf[side],xs)@norm
                grade=float(np.linalg.norm(car-kz)/den);reg=float(np.linalg.norm(g-car)/den);width=float(np.linalg.norm(u-g)/den);total=float(np.linalg.norm(u-kz)/den)
                rb=response(data,side,regbounds[side],xs)@np.abs(norm);wb=response(data,side,wbounds[side],xs)@np.abs(norm)
                rbound=float(np.linalg.norm(rb)/den);wbound=float(np.linalg.norm(wb)/den);budget=grade+rbound+wbound
                assert reg<=rbound+1e-10 and width<=wbound+1e-10 and total<=budget+1e-10
                arrays[f'eps{eps}_L{L}_{side}']=u
                arrays[f'eps{eps}_L{L}_{side}_coefficients']=cb[side]
                rows.append({'epsilon':eps,'L':L,'side':side,'grade_RRMS':grade,'regulator_RRMS':reg,'width_RRMS':width,'total_RRMS':total,
                             'max_node_relative':max(float(np.linalg.norm(a-b)/np.linalg.norm(b)) for a,b in zip(u,kz)),
                             'analytic_regulator_budget':rbound,'analytic_width_budget':wbound,'aggregate_triangle_budget':budget,
                             'quad16vs24_max':quad})
        del lo,hi;gc.collect()
        print('D3completed',eps,'upper',upper,flush=True)
        (ROOT/'GRADE3_PARTIAL.json').write_text(json.dumps({'rows':rows},indent=2)+'\n')
    np.savez(ROOT/'GRADE3_RESPONSES.npz',**arrays)
    result={'status':'COMPLETED_ALL_FROZEN_D3_REGIMES','protocol':spec,'rows':rows,'gamma':gammas,
            'endpoint':[r for r in rows if r['epsilon']==.001 and r['L']==2097152],
            'certificate_scope':'Analyticmajorantsinfloat64plusindependentlyvalidatedKZreference,notoutward-roundedintervalcertificate',
            'elapsed_seconds':time.perf_counter()-start}
    (ROOT/'GRADE3_RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['endpoint'],indent=2))

if __name__=='__main__':main()

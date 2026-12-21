"""Independent physical grade convergence and analytic tail/normalizer bounds."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.special import poch,betainc,gamma
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]/'section5_capstone_20261104/design_probe'))
from paired_covector import load_systems,transports

def relative(a,b):return float(np.linalg.norm(a-b)/np.linalg.norm(b))

def main():
    systems=load_systems()[:2];xs=np.linspace(.1,.4,301);x0=.2;rows=[]
    for name,system,beta in zip(['su2_3','su3_2'],systems,[2/3,8/9]):
        cap=np.load(ROOT/(name+'_grade4_physical_capability.npz'))
        alphas=[float(cap[f'c{ci}_alpha']) for ci in range(2)]
        coefs=[np.stack([cap[f'c{ci}_n{n}_CAR_coefficient'] for n in range(5)]) for ci in range(2)]
        exact=transports(system,xs,x0=x0)
        def F(c,x):
            return np.stack([sum(x[:,None]**(a+n)*v for n,v in enumerate(col)) for a,col in zip(alphas,c)],axis=-1)
        for D in range(5):
            c=[col[:D+1] for col in coefs];fd=F(c,xs);cd=F(c,np.array([x0]))[0];udi=fd@np.linalg.inv(cd)
            def delta(x):
                cols=[]
                for a,col in zip(alphas,c):
                    tn=sum(poch(beta,n)/gamma(n+1) for n in range(D+1))
                    pref=np.linalg.norm(col.sum(axis=0))/tn
                    tail=(1-x)**(-beta)*betainc(D+1,beta,x)
                    cols.append(x**a*pref*tail)
                return np.sqrt(sum(col**2 for col in cols))
            dx=delta(xs);d0=float(delta(np.array([x0]))[0]);sd=float(np.linalg.svd(cd,compute_uv=False)[-1]);cinv=float(np.linalg.norm(np.linalg.inv(cd),2))
            if sd>d0:
                bound=cinv*dx+(np.linalg.norm(fd,ord=2,axis=(1,2))+dx)*cinv*d0/(sd-d0)
                boundmax=float(bound.max())
                actual=np.linalg.norm(udi-exact,ord=2,axis=(1,2))
                assert np.all(actual<bound+1e-12),(name,D,float((actual-bound).max()))
            else:boundmax=None
            rows.append({'side':name,'grade':D,'domain':[.1,.4],'nodes':len(xs),'normalization_x0':x0,
                         'normalized_physical_CAR_vs_independent_KZ_RRMS':relative(udi,exact),
                         'max_absolute_operator_error':float(np.linalg.norm(udi-exact,ord=2,axis=(1,2)).max()),
                         'certified_analytic_operator_bound_max':boundmax,
                         'basepoint_tail_bound':d0,'basepoint_truncation_min_singular':sd})
    out={'status':'PASS physical coefficient grade sequence and analytic KZ tail with normalization perturbation',
         'reference':'independent DOP853 on public KZ, normalized at x0=.2; inputs are actual D4 Fock Riesz coefficients',
         'bound_scope':'analytic bound uses KZ continuum coefficients and supplied orthonormal frame; no finite-neural claim',
         'rows':rows}
    (ROOT/'PHYSICAL_GRADE_CONVERGENCE.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()

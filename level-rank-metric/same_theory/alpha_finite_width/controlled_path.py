"""Damped-path coefficients using a Laplace integral and explicit finite-UV bounds.

The finite normalizer is unchanged. The omitted UV integral is propagated as
an absolute bound, not silently identified with an infinite-annulus answer.
"""
import argparse,json,pickle,sys
from pathlib import Path
from functools import lru_cache
import numpy as np
import mpmath as mp
from scipy.integrate import quad
from scipy.special import jv,gamma,hyp2f1
from alpha_law import Law
from coefficients import Engine,PATTERNS,POSITIONS,probe_scale
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from direct_wzw_progress import progress_run


class LaplaceRadials:
    def __init__(self,law,alpha,z):self.law=law;self.alpha=alpha;self.z=z

    @lru_cache(None)
    def tail(self,r,n):
        a=self.alpha;law=self.law;nu=n-2*a*(r-1)
        pref=np.exp((r-1)*law.logL(a))*law.p0**(2*a*(r-1))
        return float(pref*law.eps**(-nu)*mp.gammainc(nu,law.eps*law.uv,mp.inf))

    @lru_cache(None)
    def radial(self,r,n,wave):
        law=self.law;a=self.alpha;nu=n-2*a*(r-1);x=sum(s*z for s,z in zip(wave,self.z));R=abs(x)
        if R==0 and n>0:return 0j,0.
        if n+nu<=0:raise ValueError('Origin integral is not convergent for this Laplace representation')
        whole=R**n*gamma(n+nu)/gamma(n+1)*law.eps**(-n-nu)*hyp2f1((n+nu)/2,(n+nu+1)/2,n+1,-4*R*R/law.eps**2)
        infrared=quad(lambda p:p**(nu-1)*np.exp(-law.eps*p)*jv(n,2*R*p),0,law.ir,epsabs=1e-12,epsrel=1e-11)[0]
        pref=np.exp((r-1)*law.logL(a))*law.p0**(2*a*(r-1))
        return pref*(whole-infrared)*np.exp(-1j*n*np.angle(x)),self.tail(r,n)

    def residual(self,recipe,m):
        value=0j;bound=0.
        for (j,factors),c in recipe.items():
            if not j:continue
            coefficient=float(c[0])+1j*float(c[1]);rs=[self.radial(*f) for f in factors]
            vals=[r[0] for r in rs]
            # Expand the product perturbation without subtracting almost equal products.
            product=1.;error=0.
            for v,b in rs:error=error*(abs(v)+b)+product*b;product*=abs(v)
            value+=coefficient*np.prod(vals)/m**j;bound+=abs(coefficient)*error/m**j
        return value,bound


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);args=ap.parse_args()
    here=Path(__file__).resolve().parent;out=Path(args.output);out.mkdir(parents=True,exist_ok=False);mp.mp.dps=45
    with (here/'results/exact_readout/radial_recipes.pkl').open('rb') as f:recipes=pickle.load(f)
    result={'path':'p_IR=t, p_UV=t^-2, eps=t; m=ceil(t^-4.25); finite L_alpha retained',
            'integration':'Laplace-Bessel hypergeometric integral minus infrared integral; absolute omitted UV bounds propagated through every coefficient',
            'floating_error':'Double-precision special functions independently checked at overlap; endpoint bounds do not certify all floating error',
            'independent_radial_checks':[],'runs':[]}
    with progress_run('WZW alpha controlled regulator path','Endpoint-bounded coefficient evaluation beyond the finite-map regulators') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        with run.task('Independent finite quadrature overlap',total=2,unit='alphas') as task:
            for a in [0.,1.04]:
                t=.025;law=Law(t,t**-2,t);z=POSITIONS[0];e=Engine(law,[a],z,28);lp=LaplaceRadials(law,a,z)
                for r,n,wave in [(1,1,(1,-1,0,0)),(2,2,(2,-2,0,0)),(2,4,(1,1,-1,-1)),(3,3,(1,1,1,1)),(4,4,(3,1,2,2))]:
                    exact=e.radial(r,n,wave)[0];v,b=lp.radial(r,n,wave);difference=abs(v-exact)
                    relative=difference/max(1,abs(exact));assert difference<=b+2e-7*max(1,abs(exact))
                    result['independent_radial_checks'].append({'alpha':a,'r':r,'n':n,'wave':wave,'relative_difference':relative,'absolute_UV_bound':b})
                task.advance()
        with run.task('Separated-bank path values',total=20,unit='model settings') as task:
            for name in ['A','B']:
                for a in [0.,1.04]:
                    for t in [.05,.025,.0125,.00625,.003125]:
                        law=Law(t,t**-2,t);m=int(np.ceil(t**-4.25));values=[];bounds=[]
                        for z in POSITIONS:
                            lp=LaplaceRadials(law,a,z)
                            for pat in PATTERNS:
                                v,b=lp.residual(recipes[name][pat],m);s=probe_scale(pat,z[:len(pat)])
                                values.append(s*v);bounds.append(abs(s)*b)
                        result['runs'].append({'model':name,'alpha':a,'t':t,'width':m,
                            'RMS_width_bias':float(np.linalg.norm(values)/np.sqrt(104)),
                            'absolute_RMS_UV_bound':float(np.linalg.norm(bounds)/np.sqrt(104))})
                        task.advance()
    result['relay_flush_ok']=run.flush_ok
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()

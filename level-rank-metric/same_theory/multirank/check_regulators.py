"""Independent finite quadrature and high-precision checks of the new paths."""
import argparse,json,pickle,sys
from pathlib import Path
import numpy as np
import mpmath as mp
from regulators import BASE,Law,Engine,PATTERNS,POSITIONS,bank,coefficients
from direct_wzw_progress import progress_run

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--smallest-t',default='.003125');a=ap.parse_args();out=Path(a.output);out.mkdir(exist_ok=False)
    with (BASE/'results/exact_readout/radial_recipes.pkl').open('rb') as f:recipes=pickle.load(f)
    result={'checks':[],'high_precision_t':a.smallest_t}
    with progress_run('WZW independent path checks','Finite quadrature and sufficient width exponents') as run:
        result['connected']=run.wait_connected(10)
        with run.task('Independent finite endpoint integrations',total=4,unit='checks') as task:
            for name in ['A','B']:
                for alpha in [0.,.4]:
                    law=Law(.05,400,.05);z=POSITIONS[0];c,b=coefficients(recipes,name,law,alpha,z);engine=Engine(law,[alpha],z,28)
                    other=[]
                    from coefficients import probe_scale
                    for pat in PATTERNS:
                        v,_=engine.expression({'__radial__':recipes[name][pat]});v=v[0]*probe_scale(pat,z[:len(pat)])
                        other.append(np.pad(v,(0,4-len(v))))
                    other=np.array(other);excess=np.max(np.maximum(abs(c-other)-b,0)/(1+abs(other)))
                    assert excess<2e-8
                    result['checks'].append({'model':name,'alpha':alpha,'max_relative_discrepancy_after_UV_bound':float(excess)});task.advance()
        mp.mp.dps=60
        result['high_precision']=[]
        from functools import lru_cache
        for path in ['I','II']:
            t=mp.mpf(result['high_precision_t']);a=mp.mpf('.18');ir=t if path=='I' else t*t;uv=t**(-2 if path=='I' else -3)
            L=t**(-2*a)*mp.gammainc(2*a,t*ir,t*uv);z=POSITIONS[0]
            @lru_cache(None)
            def radial(r,n,wave):
                x=sum(s*zz for s,zz in zip(wave,z));R=mp.mpf(abs(x));phase=mp.arg(mp.mpc(x.real,x.imag))
                if R==0 and n>0:return mp.mpc(0)
                nu=n-2*a*(r-1);q=n+nu
                whole=R**n*mp.gamma(q)/mp.gamma(n+1)*t**(-q)*mp.hyp2f1(q/2,(q+1)/2,n+1,-4*R*R/t**2)
                infrared=mp.mpf(0)
                for ell in range(100):
                    power=q+2*ell
                    term=(-1)**ell*R**(n+2*ell)/mp.factorial(ell)/mp.gamma(n+ell+1)*t**(-power)*mp.gammainc(power,0,t*ir)
                    infrared+=term
                    if ell>8 and abs(term)<mp.mpf('1e-55')*max(1,abs(infrared)):break
                return L**(r-1)*(whole-infrared)*mp.exp(-1j*n*phase)
            for name in ['A','B']:
                c,b=coefficients(recipes,name,Law(float(ir),float(uv),float(t)),float(a),z);maxerr=0.
                for i,pat in enumerate(PATTERNS):
                    for power in range(4):
                        v=mp.mpc(0)
                        for (j,fs),(re,im) in recipes[name][pat].items():
                            if j!=power:continue
                            coef=mp.mpc(mp.mpf(re.numerator)/re.denominator,mp.mpf(im.numerator)/im.denominator)
                            v+=coef*mp.fprod(radial(*f) for f in fs)
                        v*=complex(probe_scale(pat,z[:len(pat)]))
                        maxerr=max(maxerr,float(abs(v-complex(c[i,power]))/(1+abs(v))))
                assert maxerr<1e-8
                result['high_precision'].append({'path':path,'model':name,'digits':60,'max_relative_coefficient_difference':maxerr})
        result['sufficient_exponents']={}
        for name in ['A','B']:
            rows=[]
            for alpha in [-.2,0.,.18,.4,1.04,1.2]:
                for path in ['I','II']:
                    ir_power=1 if path=='I' else 2
                    def b(r,n):
                        if r==1:return 0.
                        normal=2*max(alpha,-ir_power*alpha)*(r-1)
                        nu=n-2*alpha*(r-1)
                        return normal+max(nu,-ir_power*nu,0.)
                    gamma=max(sum(b(r,n) for r,n,w in fs)/j for pat in PATTERNS for (j,fs) in recipes[name][pat] if j)
                    rows.append({'alpha':alpha,'path':path,'sufficient_threshold':gamma});assert gamma<6.25
            result['sufficient_exponents'][name]=rows
    result['flush']=run.flush_ok
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')

if __name__=='__main__':main()

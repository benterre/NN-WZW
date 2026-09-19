"""65-digit independent evaluation of the regulator-path ordering reversal."""
import argparse,json,pickle,sys
from pathlib import Path
from functools import lru_cache
import mpmath as mp
from coefficients import PATTERNS,POSITIONS,probe_scale
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from direct_wzw_progress import progress_run


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);args=ap.parse_args()
    here=Path(__file__).resolve().parent;out=Path(args.output);out.mkdir(parents=True,exist_ok=False);mp.mp.dps=65
    with (here/'results/exact_readout/radial_recipes.pkl').open('rb') as f:recipes=pickle.load(f)
    previous=json.loads((here/'results/controlled_path/results.json').read_text(encoding='utf-8'))
    result={'digits':65,'UV_bounds':'Inherited unchanged from controlled_path; this checks floating evaluation independently','runs':[]}
    with progress_run('WZW alpha path precision','Independent 65-digit normalizers, radial symbols and full physical-bank values') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        with run.task('High-precision path checks',total=4,unit='alpha regulators') as task:
            for alpha in [0.,1.04]:
                a=mp.mpf(str(alpha))
                for time in [.0125,.003125]:
                    t=mp.mpf(str(time));uv=t**-2;L=t**(-2*a)*mp.gammainc(2*a,t*t,t*uv)
                    @lru_cache(None)
                    def radial(r,n,wave,config):
                        x=sum(s*z for s,z in zip(wave,POSITIONS[config]));R=mp.mpf(abs(x));phase=mp.arg(mp.mpc(x.real,x.imag))
                        if R==0 and n>0:return mp.mpc(0)
                        nu=n-2*a*(r-1);q=n+nu
                        whole=R**n*mp.gamma(q)/mp.gamma(n+1)*t**(-q)*mp.hyp2f1(q/2,(q+1)/2,n+1,-4*R*R/t**2)
                        # Independent convergent Bessel series for the short IR integral.
                        ir=mp.mpf(0)
                        for ell in range(150):
                            s=q+2*ell
                            term=(-1)**ell*R**(n+2*ell)/mp.factorial(ell)/mp.gamma(n+ell+1)*t**(-s)*mp.gammainc(s,0,t*t)
                            ir+=term
                            if ell>8 and abs(term)<mp.mpf('1e-60')*max(1,abs(ir)):break
                        else:raise ArithmeticError('IR series did not converge')
                        return L**(r-1)*(whole-ir)*mp.exp(-1j*n*phase)
                    for name in ['A','B']:
                        reference=next(r for r in previous['runs'] if r['model']==name and r['alpha']==alpha and r['t']==time)
                        m=reference['width'];squares=[]
                        for config,z in enumerate(POSITIONS):
                            for pattern in PATTERNS:
                                value=mp.mpc(0)
                                for (j,factors),c in recipes[name][pattern].items():
                                    if not j:continue
                                    coefficient=mp.mpc(mp.mpf(c[0].numerator)/c[0].denominator,mp.mpf(c[1].numerator)/c[1].denominator)
                                    value+=coefficient*mp.fprod(radial(r,n,wave,config) for r,n,wave in factors)/mp.mpf(m)**j
                                scale=probe_scale(pattern,z[:len(pattern)])
                                squares.append(abs(value*mp.mpc(scale.real,scale.imag))**2)
                        rms=mp.sqrt(mp.fsum(squares)/104);difference=abs(float(rms)-reference['RMS_width_bias'])
                        assert difference/max(1e-20,float(rms))<1e-8
                        result['runs'].append({'model':name,'alpha':alpha,'t':time,'width':m,'RMS_width_bias_65digits':str(rms),
                            'double_precision_relative_difference':difference/float(rms),
                            'absolute_RMS_UV_bound':reference['absolute_RMS_UV_bound']})
                    task.advance()
    result['relay_flush_ok']=run.flush_ok
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()

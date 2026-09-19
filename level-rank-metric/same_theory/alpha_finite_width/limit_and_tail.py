"""Conservative uniform-limit exponents and exact rare-radius noise contributions."""
import argparse,json,pickle,sys
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from alpha_law import Law
from coefficients import Engine,POSITIONS,PATTERNS,probe_scale
from sampling import cartan_radial_arrays,cartan_noise
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from direct_wzw_progress import progress_run


def exponent(recipe,alpha):
    """R_1 is bounded at separated insertions along the specified damped path."""
    out=[]
    for (j,factors),coefficient in recipe.items():
        if not j:continue
        beta=sum(2*abs(alpha)*(r-1)+abs(n-2*alpha*(r-1)) for r,n,v in factors if r>1)
        out.append((beta/j,j,factors))
    return max(out,key=lambda x:x[0],default=(0,0,()))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);args=ap.parse_args()
    here=Path(__file__).resolve().parent;out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    with (here/'results/exact_readout/radial_recipes.pkl').open('rb') as f:recipes=pickle.load(f)
    result={'path':'p_IR=t, p_UV=t^-2, eps=t, fixed separated position bank, fixed alpha',
            'width':'ceil(t^(-gamma-0.25)); conservative sufficient rate, not necessary or optimized',
            'exponent_bounds':[],'path_checks':[],'tail_checks':[]}
    with progress_run('WZW alpha limits and tails','Explicit sufficient width growth and rare-radius contribution to exact uncertainty') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        with run.task('Uniform exponent bounds',total=2,unit='models') as task:
            for name in ['A','B']:
                for alpha in [-2.,0.,1.04,2.]:
                    candidates=[(exponent(recipes[name][pat],alpha),pat) for pat in PATTERNS]
                    item,pat=max(candidates,key=lambda x:x[0][0])
                    result['exponent_bounds'].append({'model':name,'alpha':alpha,'gamma_sufficient_infimum':item[0],
                        'attaining_pattern':pat,'inverse_width_power':item[1],'radial_factors':item[2]})
                task.advance()
        with run.task('Finite checks along a declared path',total=12,unit='model settings') as task:
            for name in ['A','B']:
                for alpha in [0.,1.04]:
                    gamma=max(exponent(recipes[name][pat],alpha)[0] for pat in PATTERNS)
                    for t in [.3,.2,.1]:
                        law=Law(t,t**-2,t);m=int(np.ceil(t**(-gamma-.25)));res=[]
                        for z in POSITIONS:
                            e=Engine(law,[alpha],z,28)
                            for pat in PATTERNS:
                                c,_=e.expression({'__radial__':recipes[name][pat]})
                                res.append((c[0,1:]@(float(m)**-np.arange(1,c.shape[1])))*probe_scale(pat,z[:len(pat)]))
                        result['path_checks'].append({'model':name,'alpha':alpha,'t':t,'width':m,'RMS_width_bias':float(np.linalg.norm(res)/np.sqrt(104))})
                        task.advance()
        with run.task('Rare-radius noise analysis',total=6,unit='alpha widths') as task:
            law=Law();z,w=POSITIONS[0][:2];d2=(z-w)**2
            for alpha in [0.,1.04,2.]:
                p,wq=law.quadrature(28);prob=wq*np.exp(2*alpha*np.log(p/law.p0)-law.logL(alpha))
                f,tt=cartan_radial_arrays(p,law,alpha,z,w);mf=prob@f;mt=prob@tt
                for m in [2048,8192]:
                    exact=cartan_noise(law,alpha,m,z,w)
                    for cutoff in [.06,.12,.3]:
                        def density(x):return np.exp(2*alpha*np.log(x/law.p0)-law.eps*x-law.logL(alpha))/x
                        mass=quad(density,law.ir,cutoff,epsabs=1e-15,epsrel=1e-12)[0]
                        def integrand(x):
                            fx,tx=cartan_radial_arrays(np.array([x]),law,alpha,z,w)
                            h=(tx[0]-mt)/m-2*(1-1/m)*mf*(fx[0]-mf)
                            return density(x)*(d2*h).real**2/m
                        contribution=quad(integrand,law.ir,cutoff,epsabs=1e-10,epsrel=1e-10)[0]
                        result['tail_checks'].append({'alpha':alpha,'width':m,'radius_below':cutoff,'single_feature_probability':mass,
                            'fraction_of_exact_real_variance_from_linear_rare_radius':contribution/exact['variance_real'],
                            'A_expected_hits_at_S16384':mass*m*16384,'B_expected_hits_at_S16384':9*mass*m*16384,
                            'A_S_for_real_SE0.005':int(np.ceil(exact['variance_real']/.005**2)),
                            'B_S_for_real_SE0.005':int(np.ceil(9*exact['variance_real']/.005**2))})
                    task.advance()
    result['relay_flush_ok']=run.flush_ok
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()

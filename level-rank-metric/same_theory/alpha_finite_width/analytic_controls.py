"""Independent finite integrals, alpha slopes, shared-pool control and provenance."""
import argparse,hashlib,json,sys,zipfile
from pathlib import Path
from math import factorial
import numpy as np
import mpmath as mp
from scipy.integrate import quad
from scipy.special import jv
from coefficients import *
from alpha_law import Law
from run_maps import bank
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from direct_wzw_progress import progress_run


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);args=ap.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    here=Path(__file__).resolve().parent;root=here.parents[2];law=Law();models=models_with_stress();result={};arrays={}
    with progress_run('WZW alpha analytic controls','Independent finite quadrature, shared frequency law, slopes and source preservation') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        with run.task('Independent identities',total=3,unit='identities') as task:
            z,w=POSITIONS[0][:2];d=z-w;s=z+w
            def H(r,n,a,x):
                f=lambda p:law.L(a)**(r-1)*(p/law.p0)**(-2*a*(r-1))*np.exp(-law.eps*p)*p**(n-1)*jv(n,2*abs(x)*p)
                re=quad(f,law.ir,law.uv,epsabs=1e-9,epsrel=1e-11,limit=2000)[0]
                return re*np.exp(-1j*n*np.angle(x))
            k2=2*d*d*H(1,2,0,d);k4=d**4/3*H(1,4,0,d)
            expr,_=compile_expression([models['A']['stress']]*2);alphas=[-.5,0.,1.05,2.]
            c,_=Engine(law,alphas,POSITIONS[0],28).expression(expr)
            errors=[]
            for i,a in enumerate(alphas):
                expected=3.5*H(2,4,a,2*d)+2*H(2,4,a,2*s)-1.5*k2*k2/d**4
                errors.append(abs(c[i,1]-expected)/max(1,abs(expected)))
            result['direct_TT_coefficient_relative_discrepancy']=errors;assert max(errors)<1e-9;task.advance()
            # Shared scalar/ghost moment is independent amplitude Wick, but ONE common frequency.
            a=.51+.09j;b=.23-.13j;p,wq=law.quadrature(24);theta=np.arange(512)*2*np.pi/512;W=p[:,None]*np.exp(1j*theta)
            controls=[]
            for alpha in [-.5,0.,1.05]:
                weight=law.L(alpha)*(p/law.p0)**(-2*alpha)
                B=-2*weight[:,None]*W**2*np.cos(2*np.real(W*a));V=-2*weight[:,None]*W*np.sin(2*np.real(W*b))
                prob=wq*(p/law.p0)**(2*alpha)/law.L(alpha)
                joint=prob@np.mean(B*V,axis=1)
                expected=-2*(H(2,3,alpha,b+a)+H(2,3,alpha,b-a))
                covariance=(2*H(1,2,0,a))*(-2*H(1,1,0,b))
                controls.append({'alpha':alpha,'single_feature_connected':[float((joint-covariance).real),float((joint-covariance).imag)],'angular_relative_error':float(abs(joint-expected)/max(1,abs(expected)))})
            result['shared_pool']=controls;assert max(r['angular_relative_error'] for r in controls)<1e-10;task.advance()
            # Normalizer and covariance factors for complex conjugated and unconjugated jets cancel pointwise.
            result['p0_cancellation_max_relative']=max(abs(Law(p0=3.7).L(a)*3.7**(2*a)/law.L(a)-1) for a in np.linspace(-2,2,41));task.advance()
        with run.task('Alpha zero derivatives',total=2,unit='models') as task:
            for name,model in models.items():
                ops={**dict(enumerate(model['currents'])),'T':model['stress']};expr={p:compile_expression([ops[i] for i in p])[0] for p in PATTERNS}
                aa=np.array([-.0002,-.0001,0,.0001,.0002]);c,ab,t=bank(model,expr,law,aa,POSITIONS,PATTERNS,28,run)
                err2=np.sum(abs(c[:,:13,:,1:]@((1/8192)**np.arange(1,8)))**2,axis=(1,2))/104
                result[name+'_alpha_zero_slopes']=[float((err2[3]-err2[1])/.0002),float((err2[4]-err2[0])/.0004)]
                arrays[name+'_coefficients']=c;task.advance()
        # Bounds are on unnormalized radial pieces with the finite L held fixed.
        bounds=[];mp.mp.dps=40
        for alpha in [-2.,0.,1.04,2.]:
            for r,n in [(2,2),(2,4),(3,3),(4,4)]:
                nu=n-2*alpha*(r-1);pref=law.L(alpha)**(r-1)*law.p0**(2*alpha*(r-1))
                finite=mp.quad(lambda p:p**(nu-1)*mp.exp(-law.eps*p),[law.ir,1,law.uv])
                tail=law.eps**(-nu)*mp.gammainc(nu,law.eps*law.uv,mp.inf)
                bounds.append({'alpha':alpha,'r':r,'n':n,'absolute_finite_integral_bound':float(pref*finite),'absolute_UV_tail_bound':float(pref*tail),'small_p_Bessel_IR_exponent':2*n-2*alpha*(r-1)})
        result['endpoint_bounds']=bounds
        sources=[root/'Wakimoto.py',root/'Wakimoto_claude.py',root/'level-rank-metric/COLLABORATOR_REPORT4.md',here.parent/'freefields.py',here.parent/'build_probes.py',
                 Path('C:/Users/benja/Documents/PhD/dCFT-NN/WZW-project-notes/WZW.tex')]
        result['source_hashes']={str(p):{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sources}
        manuscript=str(sources[-1]);assert result['source_hashes'][manuscript]['sha256']=='88905fdab37128aa4c4dde48e0ea8fed6f21a7dfc730ad7ccbf6577e6333e91b'
        archive=root/'level-rank-metric/NN-WZW-integration-pre-discovery-levelrank-verifiers.zip'
        with zipfile.ZipFile(archive) as zf:
            names=[n for n in zf.namelist() if n.endswith('.py') and any(w in n.lower() for w in ['width','finite','polynom','partition','alpha'])]
        result['archive_candidate_paths']=names
    result['relay_flush_ok']=run.flush_ok
    np.savez_compressed(out/'arrays.npz',**arrays)
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()

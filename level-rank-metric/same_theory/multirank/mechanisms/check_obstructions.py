"""Exact rational endpoint certificates and independent physical checks."""
import argparse,json,math,time
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from scipy.special import jv
from run_mechanisms import Law,progress_run,POSITIONS,scalar_moment,cumulants,iid_sum_moments


def complex_fraction(z):return F(str(z.real)),F(str(z.imag))
def cmul(a,b):return a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0]
def csub(a,b):return a[0]-b[0],a[1]-b[1]
def cadd(a,b):return a[0]+b[0],a[1]+b[1]


def bessel_phase_certificate(x,p,terms=420):
    """e^(-2i arg x) J2(4|x|p), exact rational series plus absolute tail."""
    square=cmul(x,x);norm=x[0]**2+x[1]**2;u=4*p*p*norm
    term=F(1,2);summed=term
    for j in range(1,terms+1):term*=-u/F(j*(j+2));summed+=term
    first_omitted=abs(term*u/F((terms+1)*(terms+3)))
    ratio=u/F((terms+2)*(terms+4))
    assert ratio<1
    tail=first_omitted/(1-ratio)
    factor=(4*p*p*square[0],-4*p*p*square[1])
    value=(factor[0]*summed,factor[1]*summed)
    error=(abs(factor[0])*tail,abs(factor[1])*tail)
    return value,error


def endpoint(z,w,p):
    zz=complex_fraction(z);ww=complex_fraction(w);difference=csub(zz,ww);summed=cadd(zz,ww)
    a,ea=bessel_phase_certificate(summed,p);b,eb=bessel_phase_certificate(difference,p)
    factor=cmul(difference,difference);factor=(2*p*p*factor[0],2*p*p*factor[1])
    val=cmul(factor,csub(a,b));ea=(ea[0]+eb[0],ea[1]+eb[1])
    err=(abs(factor[0])*ea[0]+abs(factor[1])*ea[1],abs(factor[0])*ea[1]+abs(factor[1])*ea[0])
    bounds=[[np.nextafter(float(v-e),-np.inf),np.nextafter(float(v+e),np.inf)] for v,e in zip(val,err)]
    return dict(p=float(p),real_interval=bounds[0],imag_interval=bounds[1],nonzero_certified=any(a>0 or b<0 for a,b in bounds),method='Exact Fraction Bessel series through420; geometric absolute tail; outward-rounded float display')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--production',required=True);ap.add_argument('--output',required=True);args=ap.parse_args()
    source=Path(args.production);out=Path(args.output);out.mkdir(parents=True,exist_ok=False);law=Law();result={}
    with progress_run('WZW locality and optimality checks','Exact rational tail certificates and unused physical probes',close_timeout=10) as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        with run.task('Exact endpoint certificates',total=2,unit='endpoints') as task:
            cert=[]
            for p in [F(3,100),F(24)]:
                cert.append(endpoint(POSITIONS[0][0],POSITIONS[0][1],p));task.advance()
            result['full_bank_coercivity']={'cartan_radial_endpoints':cert,'conclusion':'Full-bank fixed-width bias attains a finite alpha minimum: exact Cartan component is coercive. This does not locate all interior minima or prove uniqueness.'}
        p,w=law.quadrature(40);L=law.L();r=.19+.07j
        def K(n,d):return 2*abs(d)**n/math.factorial(n-1)*np.sum(w*p**n*jv(n,2*abs(d)*p))
        def H(n,x,a):return law.L(a)*np.exp(-1j*n*np.angle(x))*np.sum(w*(p/law.p0)**(-2*a)*p**n*jv(n,2*abs(x)*p))
        def jj(z,t,a,m,parent=False):
            d=z-t;mult=9 if parent else 1;scalar=10.5 if parent else 2.5
            return (scalar*K(2,d)-mult*K(1,d)**2)/d**2+mult*(2*(H(2,2*(z+t),a)-H(2,2*d,a))+K(1,d)**2/d**2)/m
        arrays=np.load(source/'depth_arrays.npz');dep=[]
        for D in [0,1,3]:
            x=arrays['depth_'+str(D)];m=16;scale=(1+2/m)**D
            currents=np.sqrt(10)/2*1j*x[:,3:6]+x[:,6:9]*x[:,9:12]
            y=r*r*currents[:,0]*currents[:,1]
            # z=0,w=r makes S_alpha=0, so finite c_H=K1^2.
            exact=2.5*K(2,r)-scale*K(1,r)**2+scale*K(1,r)**2/m
            dep.append(dict(D=D,exact=[exact.real,exact.imag],sample=[y.mean().real,y.mean().imag],real_empirical_standard_error=float(y.real.std(ddof=1)/np.sqrt(len(y))),imag_empirical_standard_error=float(y.imag.std(ddof=1)/np.sqrt(len(y))),caution='Empirical SE descriptive; theorem supplies exact expectation; these complex composite moments have larger tails than scalar fourth moment.'))
        result['depth_physical_Cartan_prediction']=dep
        # Separate finite regulator obstruction from the new finite-width one.
        inside=np.array([.17+.06j,.29-.12j,-.22+.19j,.41+.09j]);grams=[]
        with run.task('Reflection and amplitude obstructions',total=2,unit='checks') as task:
            for parent in [False,True]:
                g=np.array([[jj(1/z.conjugate(),t,0,np.inf,parent)/z.conjugate()**2 for t in inside] for z in inside])
                grams.append(dict(representation='B' if parent else 'A',width='infinite, fixed annulus',hermiticity_defect=float(np.linalg.norm(g-g.conj().T)),smallest_eigenvalue_of_Hermitian_part=float(np.linalg.eigvalsh((g+g.conj().T)/2)[0])))
            result['Gaussian_radial_Gram']=grams;task.advance()
            tau=F(8,5);prob=[1-F(1)/tau,F(1)/(2*tau),F(1)/(2*tau)]
            amplitude=[0.,-math.sqrt(float(tau)),math.sqrt(float(tau))]
            mu2=sum(float(a)*b*b for a,b in zip(prob,amplitude));mu4=sum(float(a)*b**4 for a,b in zip(prob,amplitude))
            table=[]
            for a4 in [1.,1.6,2.,3.]:
                table.append(dict(amplitude_fourth=a4,coincident_coefficient_in_L0_squared=6*a4-12,far_cluster_coefficient_in_L0_squared=4*a4-4,worst_absolute=max(abs(6*a4-12),abs(4*a4-4))))
            result['positive_architecture_bound']={'class':'iid single cosine features, uniform phase, independent symmetric variance-one amplitude, positive radial density with covariance compensation','exact_minimax_in_L0_squared':'12/5','attaining_amplitude_fourth':'8/5','attaining_radial':'r=1/L0 relative to damped dp/p','amplitude_support':amplitude,'amplitude_probabilities':[float(v) for v in prob],'verified_variance':mu2,'verified_fourth':mu4,'table':table,'no_full_quartic_cancellation':'Coincident cancellation needs tau*B/L0^2=2, distant-cluster cancellation needs1; incompatible.'};task.advance()
        # A fourth-cumulant effective interaction predicts an UNUSED sixth moment.
        # The independent exact cumulant remainder is O(m^-2), not fitted.
        momentrows=[]
        for alpha in [0.,.4,.7]:
            raw=np.array([1]+[0. if j%2 else scalar_moment(law,alpha,j//2) for j in range(1,7)])
            kap=cumulants(raw)
            for m in [8,32,128,512]:
                exact=iid_sum_moments(law,alpha,m)[6]
                predicted=15*raw[2]**3+15*raw[2]*kap[4]/m
                remainder=exact-predicted
                momentrows.append(dict(alpha=alpha,m=m,exact_sixth=exact,quartic_vertex_prediction=predicted,remainder=remainder,predicted_remainder=kap[6]/m**2,scaled_remainder=m*m*remainder))
        result['unused_sixth_moment_predictions']=momentrows
    result['relay_flush_ok']=run.flush_ok
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'output':str(out),'relay_connected':result['relay_connected'],'relay_flush_ok':run.flush_ok}))


if __name__=='__main__':main()

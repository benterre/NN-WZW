"""Convex, unequal-width allocation for a specified conditional Cartan task.

The radial conditional estimator targets the unchanged finite-network mean.
Its covariance is not raw-network covariance. Scalar pools are integrated out.
"""
import argparse,json
from collections import Counter
import numpy as np
from scipy.optimize import minimize
from atlas import *
from sampling import cartan_radial_arrays

def noise_coefficients(law,alpha,z,w):
    p,weights=law.quadrature(32);prob=weights*np.exp(2*alpha*np.log(p/law.p0)-law.logL(alpha));f,t=cartan_radial_arrays(p,law,alpha,z,w)
    mf=prob@f;mt=prob@t;df=f-mf;a=-2*mf*df;b=t-mt+2*mf*df;vf=prob@abs(df)**2;factor=abs(z-w)**4
    v=np.array([prob@abs(a)**2,2*np.real(prob@(a.conj()*b))+2*vf*vf,prob@abs(b)**2-2*vf*vf])*factor
    bias=(z-w)**2*(mf*mf+mt)
    # v''(m) >= 0 iff v1*m²+3*v2*m+6*v3 >=0, m>=1.
    vertex=max(1.,-3*v[1]/(2*v[0]));curvature_lower=float(v[0]*vertex**2+3*v[1]*vertex+6*v[2])
    return bias,v,curvature_lower

def optimize_allocation(count,weight,M,S,bias,v):
    c=np.array(count,float);w=np.array(weight,float);d=len(c)
    def objective(x,grad=False):
        B=np.sum(c*w*w/x);variance=np.sum(c*w**4*(v[0]/x+v[1]/x**2+v[2]/x**3));value=abs(bias)**2*B*B+variance/S
        derivative=-2*abs(bias)**2*B*c*w*w/x**2-c*w**4*(v[0]/x**2+2*v[1]/x**3+3*v[2]/x**4)/S
        return derivative if grad else value
    initial=np.full(d,M/c.sum());scale=max(objective(initial),1e-20)
    fit=minimize(lambda x:objective(x)/scale,initial,jac=lambda x:objective(x,True)/scale,bounds=[(1.,M)]*d,constraints={'type':'eq','fun':lambda x:c@x-M,'jac':lambda x:c},method='SLSQP',options={'ftol':1e-12,'maxiter':1000})
    x=fit.x;g=objective(x,True);gap=float(g@(x-1)-(M-c.sum())*min(g/c))
    # A feasible integer construction uses the continuous optimum rounded down;
    # remaining features are assigned to whole symmetry groups where affordable.
    integer=np.maximum(1,np.floor(x));remaining=int(M-c@integer)
    while any(c<=remaining):
        candidates=[(objective(integer)-objective(integer+np.eye(d)[i]),i) for i in range(d) if c[i]<=remaining];_,i=max(candidates);integer[i]+=1;remaining-=int(c[i])
    return {'continuous_widths':x.tolist(),'continuous_MSE':float(objective(x)),'continuous_convex_gap':max(0.,gap),'constraint_residual':float(c@x-M),'solver_success':bool(fit.success),'integer_widths':integer.astype(int).tolist(),'integer_used_features':int(c@integer),'integer_MSE':float(objective(integer)),'equal_width_MSE':float(objective(initial))}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);args=ap.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    alphas=[0.,.48,1.04,2.];M=8192;S=2048;law=Law();z,w=POSITIONS[0][:2];noise={a:noise_coefficients(law,a,z,w) for a in alphas};rows=[]
    with progress_run('Multirank Cartan width allocation','Exact conditional variance and convex resource allocation') as run:
        connected=run.wait_connected(timeout=10)
        with run.task('Ordered pairs',total=len(CORE+EXTENSION),unit='pairs') as task:
            for n,k in CORE+EXTENSION:
                # A frozen adjacent Cartan reaches three root magnitudes in
                # higher rank; the nonzero magnitudes are 1 and 1/2.
                h=cartan_vectors(n)[0];roots=cartan_components(n,k,h)[1];groups=Counter(abs(x) for x in roots if x);weights=sorted(groups);counts=[groups[x] for x in weights]
                for rep,mult in [('A',1),('B',k*k)]:
                    for a in alphas:
                        bias,v,lower=noise[a];assert lower>0
                        result=optimize_allocation(np.array(counts)*mult,[float(x) for x in weights],M,S,bias,v)
                        rows.append({'N':n,'k':k,'representation':rep,'alpha':a,'group_weights':[str(x) for x in weights],'group_counts':[int(x*mult) for x in counts],'variance_coefficients':v.tolist(),'positive_variance_curvature_numerator_min_m_ge_1':lower,'pure_bias_continuous_lower_factor':float(sum(c*mult*float(x) for c,x in zip(counts,weights))**2/M),**result})
                task.advance()
    (out/'results.json').write_text(json.dumps({'budget_features':M,'sample_count':S,'scope':'One dimensionless complex HH conditional estimator; scalar integration analytic; active ghost feature budget; alpha choices predeclared, not optimized here.','relay_connected':connected,'relay_flush_ok':run.flush_ok,'rows':rows},indent=2)+'\n',encoding='utf-8')

if __name__=='__main__':main()

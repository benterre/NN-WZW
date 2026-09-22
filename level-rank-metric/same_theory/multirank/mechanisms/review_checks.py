"""Independent small CPU checks of root regulator and sampled learning code."""
import argparse,json,sys,pickle
from pathlib import Path
from fractions import Fraction
import numpy as np
from scipy.special import roots_hermitenorm
from run_mechanisms import HERE,BASE,progress_run
sys.path.insert(0,str(HERE.parent/'learning'))
from finite_fields import amplitude_basis,generate,forward,models_with_stress,Law


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);a=ap.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=False);result={}
    with progress_run('Independent WZW learning review','Amplitude covariance, literal Jacobians, output kernel and width exponents',close_timeout=10) as run:
        result['connected']=run.wait_connected(10)
        x,w=roots_hermitenorm(100);b=amplitude_basis(x);gram=(b*w)@b.T/np.sqrt(2*np.pi)
        result['amplitude_basis_Gram']=gram.tolist();result['amplitude_basis_max_error']=float(np.max(abs(gram-np.eye(3))))
        assert result['amplitude_basis_max_error']<2e-13
        result['models']={};models=models_with_stress();theta=np.array([.02,-.01,.03,.015])
        with run.task('Independent field and gradient checks',total=2,unit='representations') as task:
            for name,model in models.items():
                jets=generate(model,Law(),(.4,.7),4,3,[.19+.07j,.53-.11j],np.random.default_rng(20260922113))
                y,j=forward(model,jets,theta);fd=[]
                for k in range(4):
                    e=np.eye(4)[k]*1e-6
                    yp,_=forward(model,jets,theta+e);ym,_=forward(model,jets,theta-e);fd.append((yp-ym)/2e-6)
                finite=np.stack(fd,axis=-1);error=float(np.max(abs(finite-j))/(1+np.max(abs(j))))
                assert error<2e-8
                initial,j0=forward(model,jets,np.zeros(4));res=initial-y
                def matrix(v):return np.concatenate([v.real.reshape(-1,4),v.imag.reshape(-1,4)])
                J=matrix(j);J0=matrix(j0);rv=np.r_[res.real.ravel(),res.imag.ravel()];g=J0.T@rv/len(rv)
                per=np.real(np.einsum('szoa,szo->sa',np.conj(j0),res))/(initial.shape[1]*initial.shape[2])
                identity=float(np.max(abs(per.mean(0)-2*g))/(1+np.max(abs(g))))
                K=J@J.T;K0=J0@J0.T
                direct=float(np.linalg.norm(K-K0)/np.linalg.norm(K0))
                fast=float(np.sqrt(max(0.,np.linalg.norm(J.T@J)**2+np.linalg.norm(J0.T@J0)**2-2*np.linalg.norm(J.T@J0)**2))/np.linalg.norm(J0.T@J0))
                parameter=float(np.linalg.norm(J.T@J-J0.T@J0)/np.linalg.norm(J0.T@J0))
                assert abs(direct-fast)<2e-12
                result['models'][name]={'field_jacobian_relative_error':error,'original_per_gradient_equals_twice_optimizer_gradient_error':identity,'output_NTK_drift_explicit':direct,'output_NTK_drift_small_Gram_formula':fast,'parameter_Gram_drift_different_quantity':parameter};task.advance()
        with (BASE/'results/exact_readout/radial_recipes.pkl').open('rb') as f:recipes=pickle.load(f)
        exponents=[]
        for name in ['A','B']:
            for h in [1,2]:
                for alpha in [Fraction(-1,5),Fraction(6,5)]:
                    def power(r,n):
                        if r==1:
                            assert n>0
                            return Fraction(0)
                        nu=n-2*alpha*(r-1)
                        return 2*max(alpha,-h*alpha)*(r-1)+max(nu,-h*nu,Fraction(0))
                    gamma=max(sum(power(r,n) for r,n,wave in factors)/j for pat,recipe in recipes[name].items() for (j,factors) in recipe if j)
                    exponents.append({'model':name,'IR_power':h,'alpha':str(alpha),'gamma_exact':str(gamma),'gamma':float(gamma)})
                    assert gamma<Fraction(25,4)
        result['exact_endpoint_exponents']=exponents
        result['uniform_interval_argument']='Each recipe exponent is convex in alpha; finite maximum remains convex; supremum on[-1/5,6/5] is at an endpoint. Positive slack absorbs logarithms.'
    result['flush']=run.flush_ok
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()

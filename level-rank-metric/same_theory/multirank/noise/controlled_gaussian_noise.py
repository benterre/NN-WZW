"""Controlled-regulator Gaussian raw covariance from closed elementary kernels."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from scipy.special import jv,roots_legendre
from hermitian import Law,HermitianEngine
from run_noise import bank_covariance
from coefficients import POSITIONS
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from direct_wzw_progress import progress_run


class ClosedGaussian(HermitianEngine):
    def __init__(self,law,positions,order=32):
        self.law=law;self.alphas=np.array([0.]);self.z=np.asarray(positions);self.widths=np.array([np.inf])
        self.radials={};self.blocks={};self.moments={}
        x,w=roots_legendre(order);self.ir_p=law.ir*(x+1)/2;self.ir_w=law.ir*w/2
    def radial(self,r,power,angular,wave):
        assert r==1
        key=r,power,angular,wave
        if key not in self.radials:
            z=np.dot(wave,self.z);b=2*abs(z);eps=self.law.eps;n=abs(angular);R=np.hypot(eps,b)
            if power==1 and n==0:infinite=1/R
            elif power==1 and n==1:infinite=0. if b==0 else b/(R*(R+eps))
            elif power==2 and n==0:infinite=eps/R**3
            elif power==2 and n==2:infinite=0. if b==0 else 2/(R*(R+eps))-eps/R**3
            else:raise ValueError((power,angular))
            if angular<0:infinite*=(-1)**n
            lower=np.sum(self.ir_w*self.ir_p**(power-1)*np.exp(-eps*self.ir_p)*jv(angular,b*self.ir_p))
            value=(infinite-lower)*np.exp(-1j*angular*np.angle(z))
            self.radials[key]=np.array([value])
        return self.radials[key]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);args=ap.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    t=3.0517578125e-6;law=Law(t,t**-2,t);positions=np.array(POSITIONS)[:,:2].ravel();arrays={};rows={}
    with progress_run('WZW controlled-regulator raw Gaussian floor','Closed pair kernels, exact Gaussian contractions, explicit endpoint bounds') as run:
        connected=run.wait_connected(timeout=10)
        with run.task('Independent infrared integration orders',total=2,unit='orders') as task:
            first,_=bank_covariance(law,[0.],[np.inf],POSITIONS,engine=ClosedGaussian(law,positions,32));task.advance()
            second,_=bank_covariance(law,[0.],[np.inf],POSITIONS,engine=ClosedGaussian(law,positions,16));task.advance()
        maxD4=max(abs(z[0]-z[1])**4 for z in POSITIONS);M=2/t**2
        # |J_n|<=1 and the exactly integrated exponential UV envelope.
        log_delta=np.log(4)-t*law.uv+np.log(law.uv/t+1/t**2)
        for name,csum,coefficient in [('A',np.sqrt(2.5)+1,9.),('B',np.sqrt(2.1)+np.sqrt(3.15)+np.sqrt(5.25)+9,57.)]:
            cov=first[name]['cov'][0,0];trace=float(np.trace(cov)/104)
            asymptotic=float(sum(abs(z[0]-z[1])**4 for z in POSITIONS)*coefficient**2/t**4/104)
            # 105 pairings maximum; telescoping at most4 pair factors; conservative500.
            log_metric_bound=np.log(4/104*500*csum**4*maxD4*M**3)+log_delta
            rows[name]={'raw_Cartan_trace_over104':trace,'leading_asymptotic':asymptotic,
                'ratio_to_asymptotic':trace/asymptotic,
                'necessary_Gaussian_draw_count_for_RMS_sampling_0.001':trace/1e-6,
                'metric_trace_UV_endpoint_error_bound_log10':float(log_metric_bound/np.log(10)),
                'IR_order16_vs32_max_relative':float(np.max(abs(cov-second[name]['cov'][0,0])/(1+abs(cov))))}
            arrays[name+'_covariance']=cov
    np.savez_compressed(out/'gaussian_covariance.npz',**arrays)
    (out/'results.json').write_text(json.dumps({'law':law.__dict__,'status':'Gaussian-limit finite-annulus contraction with explicit UV envelope; ordinary floating arithmetic',
        'rows':rows,'raw_networks_generated':0,'finite_width_excess_not_included':True,
        'relay_connected':connected,'relay_flush_ok':run.flush_ok},indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()

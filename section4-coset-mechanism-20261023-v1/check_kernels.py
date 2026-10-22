"""Independent Gaussian cross-Wick reconstruction and conservative endpoint bounds.

Uses the exact pole spectra already exported by stress_decomposition.py. The
current spectral integral remains the numerical kernel; no continuum expression
is substituted for the regulated production readout.
"""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_key]='1'
import json
import math
from pathlib import Path
import sys
import numpy as np
from scipy.special import gammaincc
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from stress_decomposition import ROOT,CURRENT,PROTOCOL,REGULATORS,CHANNELS,rms,write,sha
sys.path.insert(0,str(CURRENT.parent))
from spectral import SpectralLaw
from direct_wzw_progress import progress_run

def main():
    from ast import literal_eval
    from fractions import Fraction
    summary=json.loads((HERE/'gaussian_summary.json').read_text())
    spectra={k:{literal_eval(p):float(Fraction(c)) for p,c in sp.items()}
             for k,sp in summary['exact']['pole_spectra'].items()}
    result={}
    with progress_run('Section 4 kernel verification','Independent pole reconstruction and endpoint bounds',close_timeout=5) as progress:
        with progress.task('Check endpoint-preserving Gaussian kernels',total=6,unit='banks') as task:
            for reg in REGULATORS:
                with np.load(HERE/'raw'/f'gaussian_{reg}.npz') as raw:
                    pairs=raw['positions'];prod=raw['production'];edge=raw['edge_suppressed']
                radius=abs(pairs[:,0]-pairs[:,1]);eps=PROTOCOL['epsilons'][reg]
                for uv,label,values in ((1000.,'production',prod),(4000.,'edge',edge)):
                    law=SpectralLaw(0.,eps,.01,uv,reg,80)
                    kernels=np.array([[2*r**n/math.gamma(n)*law.radial_integral(n-1,n,r) for r in radius] for n in range(1,5)])
                    upper=np.array([2*radius**n*gammaincc(n,eps*uv)/eps**n for n in range(1,5)])
                    # |J_n(2rp)| <= (rp)^n/n! suffices on this omitted small interval.
                    lower=np.array([radius**(2*n)*.01**(2*n)/(n*math.factorial(n)*math.gamma(n)) for n in range(1,5)])
                    predictions=[];bounds={}
                    for k in CHANNELS:
                        prediction=np.zeros(len(pairs));buv=np.zeros(len(pairs));bir=np.zeros(len(pairs))
                        for poles,c in spectra[k].items():
                            indices=np.array(poles)-1
                            v=np.prod(kernels[indices],axis=0);prediction+=c*v
                            # Positive telescoping products avoid losing tiny UV
                            # bounds by subtracting nearly equal float products.
                            x=abs(kernels[indices])
                            for i in range(len(indices)):
                                buv+=abs(c)*upper[indices[i]]*np.prod(x[:i]+upper[indices[:i]],axis=0)*np.prod(x[i+1:],axis=0)
                                bir+=abs(c)*lower[indices[i]]*np.prod(x[:i]+lower[indices[:i]],axis=0)*np.prod(x[i+1:],axis=0)
                        predictions.append(prediction)
                        bounds[k]=dict(omitted_UV_N_RMS_bound=rms(buv[:64]),omitted_IR_N_RMS_bound=rms(bir[:64]))
                    prediction=np.array(predictions)
                    difference=np.max(abs(prediction-values))
                    assert difference<1e-9,(reg,label,difference)
                    result[reg+'_'+label]=dict(maximum_cross_Wick_reconstruction_difference=float(difference),bounds=bounds)
                    task.advance()
    # The three published values are rounded manuscript checks, not new targets
    # used by the forward integrator or a regulator optimization.
    published={'exponential':(.073951,.236269),'smooth-ir':(.073891,.238665),'symmetric':(.108578,.561155)}
    table_check=max(abs(summary['regulators'][r]['statistics'][k]['relative_RMS']-expected)
        for r,pair in published.items() for k,expected in zip(('WW','CC'),pair))
    assert table_check<.00000051
    result.update(dict(rounded_manuscript_table_maximum_change=table_check,
        limitations='Absolute endpoint bounds use |J_n|<=1 in the UV and the power-series bound in the IR; the production UV bound can be very loose. IR remains fixed. These are bounds for the Gaussian kernel polynomial, not finite-L tails.',
        source_sha256=sha(__file__),relay_flush_ok=progress.flush_ok))
    write(HERE/'kernel_check_summary.json',result)
    print(json.dumps(dict(maximum_difference=max(v['maximum_cross_Wick_reconstruction_difference'] for k,v in result.items() if isinstance(v,dict)),relay_flush_ok=progress.flush_ok)))

if __name__=='__main__':main()

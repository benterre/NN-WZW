"""Separate endpoint bounds from double-precision special-function error."""
from pathlib import Path
import argparse,json,sys
from math import comb,factorial
import mpmath as mp
from scipy.special import exp1,gammaincc
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from direct_wzw_progress import progress_run
from kernels import abel_factor


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args()
    mp.mp.dps=70;rows=[]
    with progress_run('Finite annulus: numerical precision','CPU high-precision polynomial check and separate endpoint bounds') as run:
        connected=run.wait_connected(timeout=10)
        with run.task('Independent Abel evaluations',total=60,unit='kernels') as task:
            for epsilon in [.1,.075,.0375,.000125,.0000625]:
                for radius in [.013,abs(1+.05j),2.]:
                    for n in range(1,5):
                        a=mp.mpf(epsilon)/(2*mp.mpf(radius));tt=a/mp.sqrt(1+a*a)
                        exact=1-2*mp.gamma(n+mp.mpf('.5'))/(mp.sqrt(mp.pi)*mp.gamma(n))*sum((-1)**j*comb(n-1,j)*tt**(2*j+1)/(2*j+1) for j in range(n))
                        observed=float(abel_factor(n,radius,epsilon))
                        rows.append(dict(epsilon=epsilon,radius=radius,order=n,reference=float(exact),double_value=observed,absolute_error=abs(observed-float(exact))))
                        task.advance()
        tails=[dict(order=n,bound=float(4**n/(2**(n-1)*factorial(n-1))*factorial(n-1)*gammaincc(n,100)/.0000625**n)) for n in range(1,5)]
        normalizers=[]
        for lo,hi,e in [(.001,80,.1),(.001,1000,.075),(1e-5,1600000,.0000625)]:
            exact=mp.e1(mp.mpf(e)*lo)-mp.e1(mp.mpf(e)*hi);numeric=exp1(e*lo)-exp1(e*hi)
            normalizers.append(dict(ir=lo,uv=hi,epsilon=e,L=float(exact),absolute_error=abs(float(exact)-float(numeric))))
    result={'mpmath_precision_digits':70,'method':'Finite polynomial in a/sqrt(1+a^2), independent of the double hypergeometric implementation',
            'rows':rows,'max_absolute_error':max(r['absolute_error'] for r in rows),
            'universal_UV_bound_for_r_at_most_2_at_finer_cutoff':tails,'normalizers':normalizers,
            'relay_connected':connected,'relay_flush_ok':run.flush_ok}
    Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
    print('Maximum absolute double-precision error:',result['max_absolute_error'])


if __name__=='__main__':main()

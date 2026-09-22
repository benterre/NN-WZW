"""Target-correct bounded integration of the alpha-two eight-field tail.

Only a one-feature moment integral is sampled under a proposal. It is not
a new finite neural architecture, nor a whole-network importance weight.
Gaussian amplitudes and angle have already been integrated analytically.
"""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from scipy.special import jv
from hermitian import Law,HermitianEngine,fourier
from coefficients import POSITIONS
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from direct_wzw_progress import progress_run


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--samples',type=int,default=262144);args=ap.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    law=Law();z,w=POSITIONS[0][:2];positions=np.array([z,w]);alpha=2.;proposal=-4.
    fields=tuple((k,0,i,c) for i,c in [(0,False),(1,False),(0,True),(1,True)] for k in ['p','q'])
    terms=fourier(fields,2);assert all(power==4 and angular==0 for power,angular,wave,c in terms)
    factor=law.L(2.)**3*law.L(-4.)*law.p0**4
    coefficient_bound=sum(abs(c) for power,angular,wave,c in terms)
    # L_2 <= 6/(eps^4*p0^4), L_-4 <= p0^8/(8*ir^8).
    # This bound needs no numerical normalizer or quadrature certificate.
    bound=coefficient_bound*6**3/(8*law.eps**12*law.ir**8)*(1+1e-12)
    engine=HermitianEngine(law,[alpha],positions,[1]);truth=engine.block(fields)[0].real
    records=[];start=time.perf_counter()
    with progress_run('WZW positive tail integration','Four independent bounded target-correct importance batches') as run:
        connected=run.wait_connected(timeout=10)
        with run.task('Independent importance batches',total=4,unit='batches') as task:
            for i in range(4):
                rng=np.random.default_rng(2026092270+i);p=law.sample(rng,proposal,(args.samples,))
                value=np.zeros(args.samples,complex)
                for power,angular,wave,c in terms:value+=c*jv(0,2*abs(np.dot(wave,positions))*p)
                value=(factor*value).real
                assert np.min(value)>-1e-12*bound and np.max(value)<bound*(1+1e-12)
                # A separate 98.75% Hoeffding interval per batch: union coverage >=95%.
                radius=bound*np.sqrt(np.log(2/(.05/4))/(2*args.samples))
                mean=float(value.mean());se=float(value.std(ddof=1)/np.sqrt(args.samples))
                records.append({'seed':2026092270+i,'samples':args.samples,'estimate':mean,
                    'exact_quadrature':truth,'relative_error':(mean-truth)/truth,
                    'empirical_SE':se,'finite_sample_Hoeffding_radius':radius,
                    'simultaneous_95_percent_interval_contains_integral':bool(abs(mean-truth)<=radius),
                    'band_003_0045_draws':int(np.count_nonzero(p<.045)),
                    'band_003_006_draws':int(np.count_nonzero(p<.06))})
                np.savez_compressed(out/f'batch_{i}.npz',sample_count=args.samples,mean=mean,variance=value.var(ddof=1),tail_count=np.count_nonzero(p<.045))
                task.advance()
        result={'target_alpha':alpha,'proposal_alpha':proposal,'law':law.__dict__,
            'positive_integral':'E[|p(z)q(z)p(w)q(w)|^2] for ONE alpha-two neural feature',
            'bound_source':'positive elementary integral upper bounds; no numerical quadrature needed','bound':float(bound),'bound_over_integral':float(bound/truth),
            'records':records,'relay_connected':connected,'elapsed_seconds':time.perf_counter()-start,
            'whole_network_estimator':False,'amplitudes_and_angle_exactly_integrated':True}
    result['relay_flush_ok']=run.flush_ok
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'max_relative_error':max(abs(r['relative_error']) for r in records),'flush':run.flush_ok}))


if __name__=='__main__':main()

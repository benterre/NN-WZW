"""Relate executed estimates to conditional variance, tails and frozen gates."""
import os
for _k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[_k]="1"
import json
import numpy as np
from run_study import freeze,DATA,jwrite
from ensemble_adapter import sha
from direct_wzw_progress import progress_run


def main():
    p=freeze();samples=json.loads((DATA/'sampling/results.json').read_text())
    moments=json.loads((DATA/'conditional_noise/results.json').read_text());rows=[]
    with progress_run('Current W/C: sampling precision audit',
        'Executed networks versus full-annulus conditional variance and fixed accuracy gates',close_timeout=5) as reporter:
        connected=reporter.wait_connected(timeout=10)
        with reporter.task('Conditional precision comparisons',total=72,unit='cells') as task:
            for r in p['regulators']:
                for n in ('W','C'):
                    for L in (256,4096):
                        for a in p['alpha_centres']:
                            pick=lambda power:[x for x in moments if x['name']==n and x['regulator']==r and x['L']==L and x['alpha']==a and x['power']==power]
                            high=pick(18);low=pick(16);var=np.array([x['variance_complex'] for x in high]);v=float(np.median(var))
                            sample=next(x for x in samples if x['name']==n and x['regulator']==r and x['L']==L and x['alpha']==a and x['estimator'].startswith('amplitude'))
                            mu=complex(*high[0]['mean']);target=complex(*sample['finite_target']);S=sample['samples']
                            need=v/(2*p['sampling']['se_gate']**2)
                            row=dict(name=n,regulator=r,L=L,alpha=a,executed_samples=S,
                                current_target_crosscheck_absolute_error=float(abs(mu-target)),
                                variance_complex_median=v,variance_complex_replicate_range=[float(var.min()),float(var.max())],
                                moment_resolution_relative_change=float(abs(v-np.median([x['variance_complex'] for x in low]))/v),
                                empirical_over_integrated_conditional_variance=float(np.trace(sample['covariance'])/v),
                                predicted_RMS_SE_for_executed_samples=float(np.sqrt(v/(2*S))),
                                theoretical_uncertainty_gate_pass=bool(np.sqrt(v/(2*S))<=p['sampling']['se_gate']),
                                estimated_samples_for_SE_gate=need,estimated_seconds_for_SE_gate=need*sample['seconds']/S,
                                estimate_status='variance-integration/linear-throughput projection, not an executed run or rigorous tail bound',
                                low_radius_first_order_fraction_of_full_variance=float(np.median([x['low_radius_first_order_variance']/x['variance_complex'] for x in high])),
                                sampling_MSE_prediction=v/(2*S),continuum_MSE_prediction=abs(target-1.5)**2/2+v/(2*S),
                                irreducible_fixed_finite_bias_RMS=abs(target-1.5)/np.sqrt(2),
                                continuum_gate_impossible_by_sample_count_alone=bool(abs(target-1.5)/np.sqrt(2)>p['sampling']['total_error_gate']))
                            rows.append(row);task.advance()
    jwrite(DATA/'sampling/precision_audit.json',dict(source_sha256=sha(__file__),metric='I2/2',rows=rows,
        conditional_scope='complete amplitude-conditional Cartan estimator; no raw-network or whole-bank exact variance claim',
        relay_connected=connected,relay_flush_ok=reporter.flush_ok))


if __name__=='__main__':main()

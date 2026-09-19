"""Render all executed numerical evidence as Markdown, without rounding away failures."""
import json,sys
from pathlib import Path
import numpy as np
from coefficients import PATTERNS
from analyze import residual, error
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from direct_wzw_progress import progress_run


def fmt(x):return f'{x:.8g}'
def cfmt(z):return f'{z.real:.8g}{z.imag:+.8g}i'


def main():
    here=Path(__file__).resolve().parent;read=lambda p:json.loads((here/p).read_text(encoding='utf-8'))
    summary=read('results/analysis_final/summary.json');samples=read('results/sampling_v2/results.json');cost=read('results/matched_cost_v2/results.json')
    if len(samples['runs'])!=44 or 'relay_flush_ok' not in samples:raise RuntimeError('Production is not complete')
    if len(cost['runs'])!=6 or 'relay_flush_ok' not in cost:raise RuntimeError('Matched cost is not complete')
    coefficients=np.load(here/'results/maps_symbolic/coefficients.npz');alpha=coefficients['alphas']
    lines=['# Numerical evidence for the alpha extension','',
           'All values concern the fixed finite law. Exact formula coefficients are numerically integrated; sampled uncertainties are separately labelled. Mathematical conventions and full formulas are in [DERIVATIONS.md](DERIVATIONS.md).','']
    with progress_run('WZW alpha numerical tables','Render completed evidence, including unresolved measurements') as run:
        connected=run.wait_connected(timeout=10)
        with run.task('Evidence tables',total=6,unit='sections') as task:
            lines+=['## Width-dependent choices','','| Model | Width | Selected alpha | Alpha-zero bias | Selected bias | Reduction |','|---|---:|---:|---:|---:|---:|']
            for name,row in summary['models'].items():
                for i,m in enumerate(row['widths']):lines.append(f"| {name} | {int(m)} | {row['alpha_star'][i]:.3f} | {fmt(row['E_zero'][i])} | {fmt(row['E_selected'][i])} | {fmt(row['bias_reduction'][i])} |")
            lines+=['','## First accepted power-of-two width','','These are grid minima under bias tolerances. Entries beyond width 65536 are analytic evaluations, not new Monte Carlo.','','| Model | Tolerance | Alpha-zero width | Selected-alpha width |','|---|---:|---:|---:|']
            for name,row in summary['models'].items():
                for tol,values in row['tolerance_widths'].items():lines.append(f"| {name} | {tol} | {values['alpha_zero']} | {values['optimized_grid']} |")
            fine=np.load(here/'results/refined_grid/coefficients.npz')
            lines+=['','## Sector and worst-component errors at width 8192','','Sector RMS uses fixed engineering coordinates within each sector. Sector-optimal alpha is selected on the original 0.05 grid and is distinct from the refined full-bank choice. Worst error is the largest complex-coordinate magnitude.','','| Model | Sector | Alpha-zero RMS | Full-bank-selected RMS | Sector best coarse alpha | Sector best RMS |','|---|---|---:|---:|---:|---:|']
            for name in ['A','B']:
                selected=summary['models'][name]['alpha_star'][13]
                ia=int(np.argmin(abs(fine['alphas']-selected)));iz=int(np.argmin(abs(fine['alphas'])))
                for label,ids in [('JJ',[0,1,2,3,4]),('JJJ',[5,6]),('JJJJ',[7,8,9]),('TT',[10]),('TJ',[11]),('TJJ',[12]),('connected JJJJ',[13,14])]:
                    allc=coefficients['main_'+name][:,ids]
                    er=error(residual(allc,np.array([8192.])) )[:,0];opt=int(np.argmin(er))
                    fr=residual(fine['main_'+name][:,ids],np.array([8192.]));fe=error(fr)[:,0]
                    lines.append(f'| {name} | {label} | {fmt(fe[iz])} | {fmt(fe[ia])} | {alpha[opt]:.2f} | {fmt(er[opt])} |')
            lines+=['','| Model | Validation regulator | Alpha-zero worst | Selected worst |','|---|---|---:|---:|']
            for name,row in summary['models'].items():
                for setting,r in row['heldout'].items():lines.append(f"| {name} | {setting} | {fmt(r['worst_zero'][13])} | {fmt(r['worst_selected'][13])} |")
            checks=read('results/final_checks/results.json')
            lines+=['','## Width, cutoff and cross term at width 8192','','The cross term contributes to squared error; RMS columns have not been squared. Slopes differentiate the squared width objective under the finite integrals.','','| Model | Alpha | Width RMS | Cutoff RMS | Cross term | Total CFT RMS | Objective slope |','|---|---:|---:|---:|---:|---:|---:|']
            for name,row in checks['models'].items():
                for a,r in row.items():
                    if isinstance(r,dict):lines.append(f"| {name} | {a} | {fmt(r['finite_width_RMS'])} | {fmt(r['cutoff_RMS'])} | {fmt(r['squared_error_cross_term'])} | {fmt(r['CFT_RMS'])} | {fmt(r['objective_derivative_from_integrals'])} |")
            task.advance()
            lines+=['','## Numerical coefficients at the first original configuration','','The coefficients below include the frozen engineering scale. Column zero is the same-regulator Gaussian mean. Patterns use the code indices 0,1,2 for the physical currents $J^1,J^2,J^3$. Every alpha/configuration/regulator is retained in the compressed coefficient arrays; exact rational integral formulas are in the catalogue.','','| Model | Alpha | Pattern | Constant | $m^{-1}$ | $m^{-2}$ | $m^{-3}$ |','|---|---:|---|---|---|---|---|']
            for name in ['A','B']:
                for a in [0.,1.05]:
                    i=int(np.argmin(abs(alpha-a)))
                    for j,pat in enumerate(PATTERNS+[('connected',0,0,2,2),('connected',2,2,2,2)]):
                        c=coefficients['main_'+name][i,j,0,:4]
                        lines.append(f'| {name} | {a:g} | {pat} | '+' | '.join(cfmt(x) for x in c)+' |')
            task.advance()
            lines+=['','## Fresh conditional finite-network draws','','The standard errors labelled exact are from the independent Hermitian variance formula, divided by the actual number of networks. Empirical variance ratios far below one reveal missed tails. Z values are descriptive exact-variance standardizations, not assertions of Gaussian coverage.','','| Model | Width | Alpha | Networks | Mean real | Exact mean real | Empirical real SE | Exact real SE | Empirical/exact real variance | Real z | Status |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
            for r in samples['runs']:
                if r['method']!='conditional':continue
                s=r['statistics'];boundary=r['alpha']==2.;status='unresolved tail' if boundary else ('pilot cap; measured uncertainty retained' if r['budget_capped'] else 'finite mean / variance comparison')
                lines.append(f"| {r['model']} | {r['width']} | {r['alpha']:g} | {r['S']} | {fmt(s['mean_real'])} | {fmt(r['exact_mean'][0])} | {fmt(s['se_real'])} | {fmt(np.sqrt(r['exact_variance_real']/r['S']))} | {fmt(r['measured_to_exact_real_variance'])} | {fmt(r['z_real'])} | {status} |")
            lines+=['','## Raw full-bank uncertainty','','These are raw network draws with all fields and full stress polynomials. The displayed metric SE is the square root of the empirical trace variance divided by sample count. It is descriptive when the tails are poorly sampled. No cell reached the requested full-bank uncertainty gate.','','| Model | Width | Alpha | Networks | Empirical full-bank metric SE | Seconds | Pilot requested networks |','|---|---:|---:|---:|---:|---:|---:|']
            for r in samples['runs']:
                if r['method']!='raw':continue
                s=r['statistics'];lines.append(f"| {r['model']} | {r['width']} | {r['alpha']:g} | {r['S']} | {fmt(np.sqrt(s['trace_variance_over_104']/r['S']))} | {fmt(r['seconds'])} | {r['requested_from_pilot']} |")
            task.advance()
            lines+=['','## Matched physical bias and uncertainty: actual new costs','','Accepted limits: RMS finite-law bias at most 0.003 and exact RMS uncertainty at most 0.0015. Actual observed mean error is reported too, and need not equal its expectation. CPU and wall seconds include production generation and conditional integration; pilot selection cost is separate. One fixed cutoff is evaluated.','','| Model | Alpha | Width | Networks | Exact RMS bias | Exact RMS uncertainty | Observed RMS error | CPU seconds | Wall seconds | Empirical/exact complex variance |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
            for r in cost['runs']:
                c=r['chosen'];lines.append(f"| {r['model']} | {r['alpha']:g} | {c['m']} | {c['S']} | {fmt(c['bias_rms'])} | {fmt(r['exact_uncertainty_rms'])} | {fmt(r['observed_physical_rms_error'])} | {fmt(r['CPU_seconds'])} | {fmt(r['wall_seconds'])} | {fmt(r['measured_to_exact_complex_variance'])} |")
            lines+=['','| Model | Alpha | Width-selection pilot CPU seconds | Production plus those pilots |','|---|---:|---:|---:|']
            for r in cost['runs']:
                pilot=sum(c['pilot_CPU_seconds'] for c in r['candidates'])
                lines.append(f"| {r['model']} | {r['alpha']:g} | {fmt(pilot)} | {fmt(pilot+r['CPU_seconds'])} |")
            for name in ['A','B']:
                rr={r['alpha']:r for r in cost['runs'] if r['model']==name};factor=rr[0.]['CPU_seconds']/rr[.48]['CPU_seconds']
                total=lambda r:r['CPU_seconds']+sum(c['pilot_CPU_seconds'] for c in r['candidates'])
                lines+=['',f'Including the recorded width-selection pilots, the alpha-zero / alpha-0.48 CPU ratio for {name} is {total(rr[0.])/total(rr[.48]):.3f}. Offline coefficient and alpha-search costs remain outside this execution-cost comparison.']
                lines+=['',f'Within {name}, alpha 0.48 used {factor:.3f} times less measured production CPU time than alpha zero at these tolerance gates. This is an estimator/implementation-specific observation.']
            task.advance()
            controls=read('results/controls_v1/results.json');lines+=['','## Nonzero-alpha endpoint bounds','','These bound radial pieces with the finite normalizer held fixed, not a claim that the annulus can be replaced by infinity. The full endpoint change also changes the normalizer. See the derivation for $r,n$ and the infrared exponent.','','| Alpha | Half block size $r$ | Angular order $n$ | Absolute finite radial bound | Absolute missing UV bound | Small-momentum exponent |','|---|---:|---:|---:|---:|---:|']
            for r in controls['endpoint_bounds']:lines.append('| '+ ' | '.join(fmt(r[k]) for k in ['alpha','r','n','absolute_finite_integral_bound','absolute_UV_tail_bound','small_p_Bessel_IR_exponent'])+' |')
            tails=read('results/limits_tails/results.json');path=read('results/controlled_path/results.json')
            lines+=['','## Controlled regulator path','','The finite normalizer is retained. The endpoint error column bounds the omitted UV contribution; it does not bound all floating error. Independent 65-digit full-bank checks are in the precision record. Widths here are analytic coefficient evaluations, not sampled networks.','','| Model | Alpha | Path parameter | Width | Width RMS | Absolute RMS UV bound |','|---|---:|---:|---:|---:|---:|']
            for r in path['runs']:lines.append(f"| {r['model']} | {r['alpha']:g} | {r['t']:g} | {r['width']} | {fmt(r['RMS_width_bias'])} | {fmt(r['absolute_RMS_UV_bound'])} |")
            lines+=['','## Rare-radius contribution to real uncertainty','','This table isolates momentum below 0.06. The reported fraction is the linear Hoeffding contribution divided by the total exact real variance, with the second-order noise contribution excluded.','','| Alpha | Width | Probability per feature | Fraction of exact variance | Expected A hits at 16384 draws | Expected B hits | Exact networks for A real SE 0.005 | Exact networks for B |','|---|---:|---:|---:|---:|---:|---:|---:|']
            for r in tails['tail_checks']:
                if r['radius_below']==.06:lines.append('| '+' | '.join(fmt(r[k]) for k in ['alpha','width','single_feature_probability','fraction_of_exact_real_variance_from_linear_rare_radius','A_expected_hits_at_S16384','B_expected_hits_at_S16384','A_S_for_real_SE0.005','B_S_for_real_SE0.005'])+' |')
            task.advance()
            lines+=['','## Progress Relay and numerical completion','','A false final flush flag does not undo saved numerical results. Absence of a final flag in an interrupted historical run does not certify its shutdown. Viewer display is not asserted.','','| Evidence directory | Connected | Final flush confirmed | Numerical status |','|---|---|---|---|']
            for sub in ['maps_v1','maps_order28','refined_v1','refined_grid','symbolic_v1','exact_readout','maps_symbolic','controls_v1','secondary_v1','cancellation_v2','learning_v1','matched_cost_v2','sampling_v2','final_checks','limits_tails','controlled_path','path_precision','positive_sector','analysis_final']:
                r=read(f'results/{sub}/results.json') if sub!='analysis_final' else summary
                lines.append(f"| {sub} | {r.get('relay_connected')} | {r.get('relay_flush_ok')} | completed; interpretation as stated in report |")
            lines+=['','The initial script smoke failed because the local progress wrapper has no `tqdm` method; it was repaired to use its documented task interface and rerun successfully. Historical `sampling_v1` and `matched_cost_v1` are preserved interrupted runs. The latter had an unresolved short CPU-timer pilot and is not used for accepted cost claims.','']
            task.advance()
    (here/'NUMERICAL_TABLES.md').write_text('\n'.join(lines),encoding='utf-8')
    (here/'results/tables_status.json').write_text(json.dumps({'relay_connected':connected,'relay_flush_ok':run.flush_ok,'conditional_cells':20,'raw_cells':24,'cost_cells':6},indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()

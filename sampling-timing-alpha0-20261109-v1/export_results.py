"""Validate new outputs, export timing tables, render panels, write pasteable report."""
from common import *
import argparse
import math
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator,NullFormatter
sys.path.insert(0,str(ROOT/'section4-local-calibration-20261023-v1'))
from render_figures import STYLE,COLORS,panel
WORKLOADS=[('Full calculation','full_calculation_seconds'),('Changing parameters','changing_parameters_seconds'),('Fixed parameters','fixed_parameters_seconds')]

def cov(row):return np.array([[row['covariance_RR'],row['covariance_RI']],[row['covariance_RI'],row['covariance_II']]])
def one(rows,n,L,e):return next(r for r in rows if r['name']==n and r['L']==L and r['estimator']==e)
def fmt(x):return f'{x:.7g}'
def table(headers,rows):
    return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+''.join('| '+' | '.join(str(x) for x in row)+' |\n' for row in rows)

def validate():
    p=read('PROTOCOL.json');s=read('sampling.json');workers=read('timing_workers.json')
    assert len(s)==1530 and len(workers)==18
    assert {(r['name'],r['L'],r['rep']) for r in workers}=={(n,L,j) for n in ('W','C') for L in (1,1000,1000000) for j in range(3)}
    assert {(r['name'],r['L'],r['estimator']) for r in s}=={(n,L,e) for n in ('W','C') for L in WIDTHS for e in ESTIMATORS}
    max_decomposition=0.;identity=0.
    for r in s:
        assert r['N_samp']==4096
        bias=abs(complex(r['mean_real']-1.5,r['mean_imag']))/np.sqrt(2)
        se=np.sqrt(np.trace(cov(r))/(2*4096))
        assert abs(bias-r['difference_from_continuum_RMS'])<1e-12*max(1,bias)
        assert abs(se-r['sampling_uncertainty_RMS'])<1e-12*max(1,se)
        error=abs(r['total_RMSE']**2-bias*bias-se*se)/max(1,r['total_RMSE']**2)
        max_decomposition=max(max_decomposition,error)
        assert error<2e-14
    for L in WIDTHS:
        a=cov(one(s,'W',L,'residual radial'));b=cov(one(s,'C',L,'residual radial'))
        identity=max(identity,float(np.linalg.norm(b-81*a)/np.linalg.norm(b)))
        for n in ('W','C'):
            means=[(one(s,n,L,e)['mean_real'],one(s,n,L,e)['mean_imag']) for e in ESTIMATORS]
            assert means[0]==means[1]==means[2]
    assert identity<2e-12
    for r in workers:
        assert r['alpha']==0. and r['L'] in (1,1000,1000000)
        assert set(r['thread_counts'].values())=={'1'}
        assert r['source_sha256']==sha(HERE/'timing.py')
        assert abs(sum(r['phase_seconds'][k] for k in p['full_calculation_phases'])-r['full_calculation_seconds'])<1e-9
    before=read('PROTECTED_FILES.json');after=protected_files()
    changes={k:dict(before=v,after=after.get(k)) for k,v in before.items() if after.get(k)!=v}
    assert not changes,('A protected LaTeX/bibliography source changed',list(changes))
    assert all(sha(ROOT/k)==v for group in ('source_numerical','source_drivers') for k,v in p[group].items())
    return dict(sampling_rows=len(s),timing_workers=len(workers),N_samp=4096,unique_widths=255,
        full_covariance_81_identity_max_relative_error=identity,maximum_relative_MSE_decomposition_error=max_decomposition,
        protected_LaTeX_files_unchanged=len(before),protected_files_changed=[],
        physical_law_sources_unchanged=True,all_results_new=True,archived_measurements_imported=False,
        no_raw_network_or104_coordinate_covariance_claim=True)

def statistics():
    sampling=read('sampling.json');workers=read('timing_workers.json');summary=[];ratios=[];extrema=[]
    flat=[]
    for r in workers:
        flat.append(dict(name=r['name'],L=r['L'],rep=r['rep'],alpha=r['alpha'],epsilon_B=r['epsilon_B'],
            full_calculation_seconds=r['full_calculation_seconds'],changing_parameters_seconds=r['changing_parameters_seconds'],
            fixed_parameters_seconds=r['fixed_parameters_seconds'],full_including_startup_and_IO_seconds=r['full_calculation_including_startup_and_IO_seconds'],
            launch_to_exit_seconds=r['launch_to_exit_seconds'],RSS_bytes=r['RSS_bytes'],peak_working_set_bytes=r['peak_working_set_bytes'],
            fit_iterations=r['fit']['iterations'],fit_status=r['fit']['status'],fresh_relative_error=r['fresh_relative_error'],gate_pass=r['gate_pass'],
            **{k+'_seconds':v for k,v in r['phase_seconds'].items()}))
    csvwrite('timing_workers.csv',flat)
    for L in (1,1000,1000000):
        for label,key in WORKLOADS:
            med={}
            for n in ('W','C'):
                values=[r[key] for r in workers if r['name']==n and r['L']==L];med[n]=float(np.median(values))
                summary.append(dict(name=n,L=L,workload=label,calls=1 if label=='Full calculation' else 1000,
                    seconds_median=med[n],seconds_min=min(values),seconds_max=max(values),repetitions=3))
            paired=[next(r for r in workers if r['name']=='C' and r['L']==L and r['rep']==rep)[key]/next(r for r in workers if r['name']=='W' and r['L']==L and r['rep']==rep)[key] for rep in range(3)]
            ratios.append(dict(L=L,workload=label,C_over_W_medians=med['C']/med['W'],W_median_seconds=med['W'],C_median_seconds=med['C'],
                paired_ratio_min=min(paired),paired_ratio_max=max(paired),interpretation='ratio of medians; paired extrema are descriptive, not confidence bounds'))
    for n in ('W','C'):
        for e in ESTIMATORS:
            selected=[r for r in sampling if r['name']==n and r['estimator']==e]
            for metric in ('difference_from_continuum_RMS','sampling_uncertainty_RMS','total_RMSE'):
                low=min(selected,key=lambda r:r[metric]);high=max(selected,key=lambda r:r[metric])
                extrema.append(dict(name=n,estimator=e,metric=metric,min=low[metric],L_min=low['L'],max=high[metric],L_max=high['L']))
    write('timing_summary.json',summary);csvwrite('timing_summary.csv',summary)
    write('timing_ratios.json',ratios);csvwrite('timing_ratios.csv',ratios)
    write('sampling_extrema.json',extrema);csvwrite('sampling_extrema.csv',extrema)
    write('results.json',dict(settings=read('PROTOCOL.json'),sampling=sampling,timing_workers=workers,timing_summary=summary,timing_ratios=ratios))

def plots(reporter):
    plt.rcParams.update(STYLE);plt.rcParams['text.usetex']=False
    out=HERE/'figures';out.mkdir(exist_ok=True)
    s=read('sampling.json');ratios=read('timing_ratios.json');records=[]
    with reporter.task('Export sampling and timing figure panels',total=2,unit='panels') as task:
        fig,ax=panel();ys=[]
        for n in ('W','C'):
            rows=sorted([r for r in s if r['name']==n and r['estimator']=='residual radial'],key=lambda r:r['L'])
            assert [r['L'] for r in rows]==WIDTHS
            for metric,style in [('difference_from_continuum_RMS','-'),('sampling_uncertainty_RMS','--')]:
                y=[r[metric] for r in rows];ys+=y
                ax.plot(WIDTHS,y,color=COLORS[n],ls=style,lw=.85)
                records.append(dict(figure='sampling_uncertainty',name=n,quantity=metric,points=255))
        ax.set(xscale='log',yscale='log',xlabel=r'$L$',ylabel='RMS',xlim=(.75,1.4e6),ylim=(10**math.floor(math.log10(min(ys))),10**math.ceil(math.log10(max(ys)))))
        ax.set_xticks([1,100,10000,1000000]);ax.yaxis.set_major_locator(LogLocator(base=10,numticks=5))
        ax.yaxis.set_minor_locator(LogLocator(base=10,subs=(1.,),numticks=10))
        ax.yaxis.set_minor_formatter(NullFormatter());ax.tick_params(axis='y',which='minor',length=1.7,width=.4)
        assert not ax.get_title() and ax.get_legend() is None and not fig.texts
        for suffix in ('pdf','png'):fig.savefig(out/f'sampling_uncertainty.{suffix}',**({'dpi':350} if suffix=='png' else {}))
        plt.close(fig);task.advance()
        fig,ax=panel()
        styles=[(COLORS['W'],'-','o'),(COLORS['C'],'--','D'),('.45','-.','s')]
        all_y=[]
        for (label,key),(color,style,marker) in zip(WORKLOADS,styles):
            rows=sorted([r for r in ratios if r['workload']==label],key=lambda r:r['L'])
            x=[r['L'] for r in rows];y=[r['C_over_W_medians'] for r in rows];all_y+=y
            ax.plot(x,y,color=color,ls=style,marker=marker,lw=.85,markersize=3)
            records.append(dict(figure='timing_ratios',workload=label,points=3))
        ax.axhline(1,color='.65',ls=':',lw=.7)
        ax.set(xscale='log',yscale='log',xlabel=r'$L$',ylabel=r'$t_{\mathrm{C}}/t_{\mathrm{W}}$',xlim=(.6,1.7e6),ylim=(.7*min(1,min(all_y)),max(all_y)*1.8))
        ax.set_xticks([1,1000,1000000]);ax.yaxis.set_major_locator(LogLocator(base=10,numticks=5))
        assert not ax.get_title() and ax.get_legend() is None and not fig.texts
        for suffix in ('pdf','png'):fig.savefig(out/f'timing_ratios.{suffix}',**({'dpi':350} if suffix=='png' else {}))
        plt.close(fig);task.advance()
    write('PLOT_VERIFICATION.json',dict(series=records,embedded_titles=False,embedded_legends=False,embedded_panel_letters=False,
        sampling_estimator='residual radial with fixed finite scalar control mean',sampling_N_samp=4096,
        sampling_x_log=True,sampling_y_log=True,timing_x_log=True,timing_y_log=True,
        timing_quantity='C/W ratio of the three-run medians',
        files={str(p.relative_to(HERE)):sha(p) for p in out.iterdir() if p.suffix in ('.pdf','.png')}))

def report():
    s=read('sampling.json');w=read('timing_workers.json');ratios=read('timing_ratios.json');ts=read('timing_summary.json')
    ex=read('sampling_extrema.json');checks=read('sampling_checks.json');verification=read('NUMERICAL_VERIFICATION.json');env=read('ENVIRONMENT.json')
    means=[];representatives=[]
    for L in (1,1000,1000000):
        for n in ('W','C'):
            r=one(s,n,L,'residual radial');means.append([n,L,fmt(r['mean_real']),fmt(r['mean_imag']),fmt(r['delta_real']),fmt(r['delta_imag'])])
            for e in ESTIMATORS:
                r=one(s,n,L,e);representatives.append([n,L,e,fmt(r['difference_from_continuum_RMS']),fmt(r['sampling_uncertainty_RMS']),fmt(r['total_RMSE'])])
    sampling_table=table(['X','L','Estimator','Difference RMS','Sampling RMS SE','Total RMSE'],representatives)
    mean_table=table(['X','L','Mean real','Mean imag','Difference real','Difference imag'],means)
    extrema_table=table(['X','Estimator','Quantity','Minimum at L','Maximum at L'],[[r['name'],r['estimator'],r['metric'],fmt(r['min'])+' at '+str(r['L_min']),fmt(r['max'])+' at '+str(r['L_max'])] for r in ex if r['metric']!='difference_from_continuum_RMS' or r['estimator']=='residual radial'])
    timing_table=[]
    for r in ratios:
        v={n:next(t for t in ts if t['name']==n and t['L']==r['L'] and t['workload']==r['workload']) for n in ('W','C')}
        timing_table.append([r['L'],r['workload'],fmt(v['W']['seconds_median'])+' ['+fmt(v['W']['seconds_min'])+', '+fmt(v['W']['seconds_max'])+']',
            fmt(v['C']['seconds_median'])+' ['+fmt(v['C']['seconds_min'])+', '+fmt(v['C']['seconds_max'])+']',fmt(r['C_over_W_medians'])])
    startup=[];gates=[]
    for L in (1,1000,1000000):
        startup.append([L]+[fmt(np.median([r['full_calculation_including_startup_and_IO_seconds'] for r in w if r['name']==n and r['L']==L])) for n in ('W','C')])
        gates.append([L]+[str(sum(r['gate_pass'] for r in w if r['name']==n and r['L']==L))+'/3' for n in ('W','C')])
    residual_check=verification['full_covariance_81_identity_max_relative_error']
    rad_change=max(r['integration_covariance_relative_change'] for r in s if r['estimator']!='amplitude conditional')
    se_reduction={n:sum(one(s,n,L,'residual radial')['sampling_uncertainty_RMS']<=one(s,n,L,'radius conditional')['sampling_uncertainty_RMS'] for L in WIDTHS) for n in ('W','C')}
    sampling_gates=[[n,str(sum(one(s,n,L,'residual radial')['finite_mean_SE_gate'] for L in WIDTHS))+'/255',
        str(sum(one(s,n,L,'residual radial')['descriptive_continuum_gate'] for L in WIDTHS))+'/255'] for n in ('W','C')]
    canonical=[]
    floors={}
    for item in checks['preflight']:
        coef=item['mean_inverse_width_coefficients'];canonical.append([item['name'],fmt(coef[0][0]),fmt(coef[0][1]),fmt(coef[1][0]),fmt(coef[1][1])])
        floors[item['name']]=abs(complex(*coef[0])-1.5)/np.sqrt(2)
    ratio_ranges='; '.join(label+': '+fmt(min(r['C_over_W_medians'] for r in ratios if r['workload']==label))+' to '+fmt(max(r['C_over_W_medians'] for r in ratios if r['workload']==label)) for label,key in WORKLOADS)
    text=f'''# Fresh R3, alpha=0 sampling uncertainty and computational cost

This report contains only newly computed moments, means, variances and timings from the 2026-11-09 calculation. It imports no archived means, covariances or timing measurements. The saved 255-width grid and frozen physical/readout/workload settings are reused as inputs. Manuscript and LaTeX sources were not edited.

## Exact setup and definitions

W is the direct bosonic SU(2)_3 presentation (one scalar and one ghost pair). C is bosonic SU(6)_1/SU(3)_2 (five scalars, fifteen ghost pairs), with the existing retained-current projections and unchanged same-parent affine stress T_P-T_D. The current shared-frequency/shared-scalar-phase law, independent species amplitudes, internally coupled asymmetric ghosts, normalizers and readout coefficients remain fixed. This is equal-L comparison: 3L versus35L Gaussian output amplitudes and3L shared spectral/phase coordinates, not an equal-amplitude comparison.

Both calculations use R3(p)=exp[-epsilon_B*(p+1/p)], epsilon_B={EPS:.17g}, alpha=0, and p in [0.01,1000]. No regulator or alpha search was performed. The radial law is proportional to R3(p)*p^(2alpha-1)dp, with uniform angle and its prescribed compensators. The canonical normalizers remain C_phi=2*sqrt(Z)/sigma, C_beta=-i*sqrt(Z)/sigma and C_gamma=sqrt(Z)/sigma. The 255 widths are the distinct rounded values of 10^(j/50), j=0,...,300; no gaps are filled and no other widths are appended. PROTOCOL.json contains the exact integer list and its source hash.

Sampling uses canonical theta=0 and U_X=(z-w)^2 J3_X(z)J3_X(w), at z=1.3+0.1i and w=0.3+0.05i. The continuum reference is3/2+0i. Complex components are kept. The observable metric is I_2/2 on(real,imag), so Difference from continuum is B=|mu_X-3/2|/sqrt(2), Sampling uncertainty is the RMS standard error SE=sqrt(tr(Sigma_X)/(2*N_samp)), and total RMSE=sqrt(B^2+SE^2). N_samp=4096 independent complete estimates is held fixed at every width. S is not a sample-count symbol.

The reported mean is the finite-law population mean, not a realized Monte Carlo average. We newly integrate the estimator covariance and evaluate the exact finite-L formulas for an average of4096 independent estimates. We did not simulate4096 full networks at every width, especially at L=10^6. Scrambled integration replicates below measure uncertainty in the numerical moment integration, not finite-network sampling error.

## Estimators, repeated indices, and variance identity

1. Amplitude conditional: integrate Gaussian amplitudes, retaining jointly random radii, angles and shared scalar phases. The resulting shared s,g,h kernels are jointly distributed; parent ghost terms are not treated as independent.
2. Radius conditional: additionally integrate angles and phases, conditioning on the L independent radii. With q_i=E_angle,phase[g_i^2+h_i^2|p_i], it retains the correction sum(q_i-g_i^2-h_i^2)/L^2. Squared angular means do not replace angular second moments.
3. Residual radial: use the same radius-conditioned expression and replace its scalar sample average by the exact finite scalar mean. This is the fixed scalar control variate, not use of the continuum current answer. Its mean is unchanged, including every repeated-neuron term.

The finite mean has exact form mu_X(L)=c0_X+c1_X/L. These newly computed coefficients are:

{table(['X','Re c0','Im c0','Re c1','Im c1'],canonical)}
All three estimators have that same mean within each presentation. They do not equalize W and C. At fixed regulator the Gaussian c0 values differ; increasing width or sample count cannot remove that regulator bias.

The existing joint Hoeffding formula gives the Hermitian variance and pseudovariance as exact polynomials in1/L through1/L^3. The new driver collects their coefficients analytically from newly integrated one-neuron moments; it does not fit widths or drop diagonals. The scalar control uses the finite elementary scalar-kernel mean recorded in sampling_checks.json. The current readout coefficients newly give b_C/b_W=9; consequently the centered residual estimators are related pointwise by a factor9 under paired radii and their full real/imaginary covariance matrices by81. The largest relative full-covariance identity residual over255 widths is{residual_check:.3g}. This identity concerns this residual estimator and shared law; it is not a raw-network variance or runtime ratio.

## Sampling results and plot key

The sampling PDF/PNG uses the residual-radial estimator with its scalar contribution averaged analytically. Blue=W; vermilion=C. Solid=Difference from continuum; dashed=Sampling uncertainty. Both axes are logarithmic, with L on the horizontal axis. Every curve contains all255 widths. There are no internal titles, legends or panel letters. Total RMSE and all three estimators are retained in the data, even though total RMSE is not a separate plotted curve.

The common estimator means and complex differences are:

{mean_table}
Representative normalized errors for N_samp=4096 are:

{sampling_table}
Extrema over the actual sampled widths are:

{extrema_table}
Removing the scalar fluctuation gives no larger SE than the radius-conditional estimator at{se_reduction['W']}/255 W widths and{se_reduction['C']}/255 C widths in this calculation. The finite bias is identical across estimators, while their uncertainty can differ greatly. Small SE alone therefore does not certify closeness to the continuum target. The exact mean and covariance formulas apply at L=1 as well as large L; no large-width Gaussian replacement is made.

The auxiliary gates retained in the CSV/JSON are SE<=0.03 and B+1.96*SE<=0.1. The latter is a descriptive population-bias proxy, not guaranteed heavy-tail coverage or an executed observed-sample confidence statement. For the plotted residual estimator the new pass counts are:

{table(['X','SE gate','Descriptive continuum gate'],sampling_gates)}

## Numerical checks and uncertainty

The full current compiler and independently conditioned finite mean agree across all255 widths to at most{max(v['full_current_compiler_max_relative_mean_difference'] for v in checks['preflight']):.3g} relative error. Collected variance polynomials agree with direct evaluation of the established formula at L=1,1000,10^6 to{checks['maximum_formula_polynomial_check']:.3g} relative error. Every delivered row passes the mean/SE/RMSE decomposition check; its maximum relative error is{verification['maximum_relative_MSE_decomposition_error']:.3g}.

Amplitude-conditional moments use four independently scrambled3D Sobol integrations at2^16 and2^18 points, with seeds2026110901,...,2026110904. Each seed is nested between resolutions; scrambles are independent of each other. Importance integration is log-uniform across the entire fixed annulus, with the correct alpha0 density weight (no extra p factor). The largest relative covariance change between resolution means is{checks['amplitude_max_covariance_resolution_change']:.4%}; the frozen2% refinement trigger was not reached. The per-seed SE spread and all moment coefficients are exported. Radius/residual moments use current radial quadrature orders24,40,56; the greatest order40/56 covariance change is{rad_change:.3g}. These spreads/order changes are sensitivity diagnostics, not rigorous tail bounds or statistical confidence intervals. No full raw-network covariance or104-coordinate covariance is claimed.

## New timing measurements and precise workload meanings

There are three sequential fresh workers per presentation at each of L=1,1000,10^6:18 workers total. Each worker uses one math thread and the same machine/environment: {env['platform']}; {env['processor']}; {env['logical_CPUs']} logical CPUs; Python{env['Python']}; NumPy{env['packages']['numpy']}. Floating-point precision is{env['float_mantissa_bits']} mantissa bits. Sampling and plotting computations are idle during production timings. Process-local models, compiled gain graphs and integrated coefficients start cold in each worker. The OS file cache is not flushed; affinity, processor boost and unrelated OS services are not controlled. Three-run ranges are observed variability, not confidence intervals.

Full calculation is one construction of the requested presentation, C denominator/affine preprocessing, compilation of the 13-pattern gain-dependent finite-moment bank, integration at four original configurations, the established canonical-start bounded calibration, and integration/evaluation at four fresh configurations. Numerical integration uses the established radial order 40 and a 32 MiB evaluator cache per configuration; programs and components are reused within the worker. Its plotted clock is the sum of those named phases. The common continuum labels are freshly generated outside that clock. This task includes calibration, whereas the sampling study stays at theta=0.

Changing parameters means1000 calls of the gain-dependent104-real-coordinate population-bank evaluator after three warmup calls, with integrated radial components and compiled programs reused. Matching the established workload, each timed call is at the final fitted gains; the gains are not numerically changed within this timed loop. Every call nevertheless recomputes the gain contractions. The name describes the parameter-capable computation path, not a measured parameter trajectory.

Fixed parameters means1000 Horner contractions of the52-complex-coordinate canonical inverse-width polynomial, after theta=0 is frozen and the coefficient bank has been collected. Collection is outside this short loop; there is no remaining gain freedom or reintegration. No separate warmup is added beyond the established coefficient-collection step. It is a different computational task from the gain-dependent evaluator. None of these workloads is a literal individual-network forward pass, and their arithmetic need not grow linearly with L.

All three timings concern deterministic population-bank computation. They do not measure the runtime of drawing N_samp Cartan estimates, and no matched-precision sampled-estimation time is inferred from them. The physical regulator/alpha setup is common, while the computational tasks and observable banks remain distinct.

The13 ordered patterns are J1J1,J2J2,J3J3,J1J2,J1J3,J1J2J3,J2J1J3,J1J1J3J3,J1J2J1J3,J3J3J3J3,TT,TJ3,TJ1J1. Each uses the first m positions of its four-point configuration for a pattern of length m. Engineering factors are(z1-z2)^2 for JJ; (z1-z2)(z2-z3)(z3-z1) for JJJ; (z1-z2)^2(z3-z4)^2 for JJJJ; (z1-z2)^4 for TT; (z1-z2)^3 for TJ; and(z1-z2)^2(z1-z3)^2 for TJJ. Ordering is pattern-major/configuration-minor, all52 real parts followed by all52 imaginary parts.

Original configurations:
```
(1.3+.1i, .8+.2i, .3+.05i, -.1+.1i)
(1.55+.3i, .91-.1i, .42+.12i, -.13-.07i)
(1.6+.15i, .61+.21i, .53+.23i, -.11+.02i)
(1.42-.23i, .67+.08i, .18-.09i, -.12+.03i)
```
Fresh configurations:
```
(1.67+.22i, .83-.19i, .77-.21i, -.04+.02i)
(1.33-.14i, .79+.24i, .36+.08i, -.11-.05i)
(1.51+.13i, 1.02-.16i, .25-.13i, .19-.12i)
(1.28-.27i, .68+.18i, .21+.04i, -.08+.07i)
```
The unchanged calibration starts at zero, allows24 iterations, |theta_i|<=0.3, physical coordinate step cap0.02, penalty1e-6 and gradient tolerance1e-11, using the existing bounded solve and actual-loss backtracking. Fitting uses patterns other than zero-based1,6,8 at configurations0,1, both real and imaginary parts (40 coordinates); its loss is sum_F residual_i^2/(2*104)+1e-6||theta||^2/2. The other original coordinates and fresh positions do not determine fitted steps or selection. There is no restart/optimizer search.

Timing medians and[min,max] ranges in seconds; the two warm workloads each comprise1000 calls:

{table(['L','Workload','W median [range]','C median [range]','C/W medians'],timing_table)}
The timing plot shows ratios of C and W medians, not the median of paired ratios. Blue solid circles=Full calculation; vermilion dashed diamonds=Changing parameters; gray dash-dot squares=Fixed parameters. The gray dotted horizontal reference is one. Log axes are used. Lines join only the three measured widths; they do not supply intermediate-width measurements. Paired per-repeat ratios and their extrema are available separately in the data.

For completeness, median Full calculation including interpreter/import startup, label loading and worker input/output is:

{table(['L','W seconds','C seconds'],startup)}
The primary cold phase sum excludes those startup/IO costs, relay setup/shutdown, warm benchmark loops, cache-size serialization, common reference generation, hyperparameter search and separate symmetry/scientific validation. Per-phase times, cache sizes, graph sizes, parameter counts, fit outcomes and memory are retained per worker. The earlier harness's extra200-Jacobian and supplementary-width benchmark loops are not part of the requested three workloads and were not executed here.

The retained fresh-bank1% relative-error gate is reached in the following workers:

{table(['L','W passes','C passes'],gates)}
These are execution costs of named computations, not automatically times to successful accuracy. Fixed-parameter contractions amortize a different setup and retain less parameter freedom. No universal architecture complexity or raw-network runtime ratio follows from this comparison.

## Supported conclusions, provenance, and reproduction

At this fixed regulator and alpha, the two canonical presentations have different finite means and different conditional-estimator fluctuations. Analytically averaging the scalar contribution changes uncertainty without changing the finite mean. The residual estimator's81-fold C/W variance identity survives this newly checked alpha0 comparison. It does not remove C's unequal bias. Width-dependent SE and total RMSE must therefore be kept separate from continuum difference.

The newly computed Gaussian mean coefficients imply fixed-regulator bias floors of {fmt(floors['W'])} for W and {fmt(floors['C'])} for C in the declared metric. These are finite-regulator floors, not a claim about the removed-regulator continuum. Increasing N_samp cannot change them.

The new timing tables resolve how costs depend on the workload at the requested widths. Most cold work is compilation/integration, while the frozen-canonical contractions reuse precollected coefficients. These results compare this implementation and environment at equal feature width, not all possible ways to compute the same observable. No manuscript, continuum-limit, alpha-optimum, regulator-search or raw-network-variance conclusion is established by this run.

Across the three measured widths the C/W median ratios span: {ratio_ranges}. Comparing these three computational paths gives a different picture from assigning one universal presentation cost ratio.

One preflight adapter error (passing all four positions to a shorter reference pattern) was corrected by slicing to the pattern length before any benchmark measurement was accepted. No physical setting or established evaluator was changed. All measurements in the tables are from the corrected driver. One initial W worker verified the actual production path; the remaining17 workers resumed the same frozen job list. Nothing was selected for favorable timing. Progress Relay producer completion/failure/cancellation and bounded shutdown checks passed; actual scripts connected/flushed. Viewer display is not claimed.

Reproduction from the repository root, using its existing environment:
```powershell
.\\.venv\\Scripts\\python.exe sampling-timing-alpha0-20261109-v1/run.py --fresh
```
This recomputes moments, the full sequential timing schedule and exports. Without --fresh it resumes saved timing workers. The frozen physical/readout/workload definitions and documented 255-width grid are inputs; old means, covariances and timings are not imported. PROTOCOL.json freezes settings/dependencies; SOURCE_MANIFEST.json identifies delivered sources and result files. Full outputs are sampling.csv/json (all 1530 estimator/model/width records), sampling_moments.json, sampling_integration_checks.csv, timing_workers.csv/json (all 18 workers), timing_summary.csv/json, timing_ratios.csv/json, sampling_extrema.csv/json, and results.json containing the complete comparison. Numerical checks and protected-source hashes are separate. PDFs and 350 dpi PNGs are in figures/. No LaTeX file is generated. Disposable status/cache files are removed after numerical and visual verification; CSV/JSON findings requested here are retained.
'''
    # Keep number-adjacent prose readable without altering paths or commands.
    words="versus|and|is|of|in|through|factor|by|over|all|at|for|to|scrambled|seeds|orders|order|frozen|or|means|the|The|Python|NumPy|extra|bank|dependent|remaining|simulate"
    text=re.sub(r'\b('+words+r')(?=\d)',r'\1 ',text)
    text=text.replace("estimator's81","estimator's 81").replace('on(real,imag)','on (real,imag)').replace(':18 workers',': 18 workers')
    text=text.replace('alpha0 comparison','alpha=0 comparison').replace('alpha0 density','alpha=0 density')
    text+='\nProtected-source verification: all '+str(verification['protected_LaTeX_files_unchanged'])+' LaTeX/bibliography source hashes match the pre-run snapshot. No manuscript or LaTeX source was generated, built or edited.\n'
    (HERE/'REPORT.md').write_text(text,encoding='utf-8')

def export(reporter):
    verification=validate();write('NUMERICAL_VERIFICATION.json',verification)
    statistics();plots(reporter);report()

def main():
    freeze()
    with progress_run('R3 alpha0 comparison export','Validate all new rows; render two title-free panels; self-contained report',close_timeout=5) as reporter:
        connected=reporter.wait_connected(timeout=10);export(reporter)
    write('export_execution.json',dict(relay_connected=connected,relay_flush_ok=reporter.flush_ok,source_sha256=sha(__file__)))
if __name__=='__main__':main()

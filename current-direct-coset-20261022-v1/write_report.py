"""Write the findings report from freshly executed results, not archived values."""
from pathlib import Path
import json
import numpy as np
from ensemble_adapter import HERE,ROOT,sha
from run_study import DATA,freeze,PATTERNS,POSITIONS,FRESH,EXCLUDED,jwrite
from direct_wzw_progress import progress_run


def load(p):return json.loads((DATA/p).read_text())
def fmt(v):
    if v is None:return '—'
    if isinstance(v,bool):return 'yes' if v else 'no'
    if isinstance(v,(int,np.integer)):return str(v)
    return f'{v:.6g}'
def table(headers,rows):
    cell=lambda x:str(x).replace('|',r'\|')
    return '\n'.join(['| '+' | '.join(map(cell,headers))+' |','|'+'|'.join(['---']*len(headers))+'|']+
        ['| '+' | '.join(map(cell,row))+' |' for row in rows])+'\n'
def link(path,label=None):
    p=HERE/path
    return f'[{label or path}](current-direct-coset-20261022-v1/{path})'
def sel(rows,**wanted):return next(x for x in rows if all(x[k]==v for k,v in wanted.items()))


def main():
    protocol=freeze();g=load('geometry/results.json');bias=load('bias/results.json');tt=load('tt_diagnostic/results.json')
    fits=load('calibration/fits.json');fresh=load('fresh_validation/results.json');excluded=load('excluded/results.json')
    sym=load('symmetry/fit_results.json');extra=load('extrapolation/arms.json');noise=load('sampling/precision_audit.json')['rows']
    samples=load('sampling/results.json');times=load('benchmark/results.json');physics=load('physics_controls/results.json')
    radial_variances=load('radial_sampling/variances.json');radial_samples=load('radial_sampling/samples.json')
    controls=load('calibration/local_controls.json');match=load('calibration/matched_initial_attempts.json')
    paragraphs=[];add=paragraphs.append
    with progress_run('Current W/C: findings report',
        'Fresh evidence, source identifiers, limitations and manuscript passages',close_timeout=5) as reporter:
        connected=reporter.wait_connected(timeout=10)
        with reporter.task('Report and manuscript outputs',total=3,unit='documents') as task:
            add('# Current direct/coset reanalysis\n\nVersion 1, 22 October 2026. CPU computations; all numerical results below are newly executed unless explicitly labelled imported or historical.\n')
            add('The tested limiting SU(2)_3 current/stress sector agrees between W and C. Their current finite ensembles differ in regulator bias, finite-width corrections, calibration response and estimator fluctuations. C supplies additional accessible calibration directions, including very slow modes; extra dimension alone does not predict task performance. Alpha preserves each Gaussian covariance but changes finite-width responses and sampling variance. Measured costs apply to the named implementation and workload, with failed accuracy gates retained.\n')
            add(table(['Historical finding','Current test and settings','New result','Status','Precise scope'],[
                ['Same limiting sector','Current polynomial OPE, TT/TJ/TJJ/TTT and grades 1–4','Current/stress residuals zero with existing 2e−12 polynomial trim; common measured c≈1.8','Confirmed within numerical tolerance','Tested SU(2)_3 sector and low grades; no all-state proof'],
                ['Different local ranges and conditioning','104 real coordinates; M=I; continuum, Gaussian and finite L','Continuum ranks 2/8; finite spectra and containment below','Confirmed with changed finite ranks','Frozen gain family, bank, metric and tolerances'],
                ['Metric and coordinate effects','Transport D, M, box, step cap and penalty','Transported trajectories agree; identity reset changes optimizer','Confirmed','Ensemble covariance calibration, not individual-network NTK'],
                ['Alpha affects bias and estimation differently','Current TT bank and shared-law Cartan estimator','Objective- and width-dependent values below','Changed quantitatively','No historical optimum or universal alpha claimed'],
                ['Two-point data insufficient','Current modified-readout parent-field mixing','Continuum JJ matches; affine closure fails; higher data distinguish it','Confirmed in continuum; finite matching changed','A negative control, not a third primary presentation'],
                ['Calibration and extrapolation distinct','Five arms; R3 L=256 alpha=0; fixed endpoints','Actual signed-estimator outcomes and applicability below','Retested; cancellation not presumed','Separate control; fixed-epsilon main protocol unchanged'],
                ['Evaluation/task/sampling costs differ','Three sequential fresh CPU workers; literal and conditional sampling','New workload timings and gate outcomes below','Remeasured','No universal complexity or inherited timing ratio'],
                ['Three dense excluded C quartics','Bounded expanded, conditional and factorized compilation attempts','Resource limits; no finite numerical confirmation','Not resolved','Other fresh higher-point and six excluded patterns completed'],
                ['Other ranks, charged sewing, O9, transfer, depth','Outside this protocol','No new result','Not rerun','Neither failed nor reconfirmed']]))
            add('## Fixed conventions and compatibility\n')
            add('W is direct bosonic SU(2)_3 with one scalar and one beta/gamma pair. C is bosonic SU(6)_1/SU(3)_2 with five scalars and fifteen pairs. The three retained currents and eight denominator currents are the fixed projections t^a⊗I_3 and I_2⊗T^A of the **same parent fields**. C uses the explicit polynomial T_parent−(1/5)Σ_A :j_D^A j_D^A:_aff, including the current canonical affine derivative corrections. No retained-current Sugawara substitution, independent denominator draw, fitted current normalization or changed stress lift is used.\n')
            add(table(['Convention','Historical implementation','This execution'],[
                ['Spectral sharing','Independent species pools in the recovered finite-width drivers','One independent frequency vector per neuron, shared across every species; shared scalar phase'],
                ['Amplitudes/ghost features','Former symmetric ghost feature convention','Current draft asymmetric internally coupled ghost features; independent Gaussian amplitude species'],
                ['Normalization notation','Area normalizer included 2π','Radial Z=∫R p^(2alpha−1)dp; existing code stores law.L=Z and law.Z=2πZ; code unchanged'],
                ['Regulators/endpoints','Historical cutoffs and tuning objectives','All three current fixed matched-minimax profiles, [0.01,1000]'],
                ['TT objective','Historical absolute MSE on other banks','Complex relative RMS on exact saved disk64; reserved16 untuned'],
                ['Broader bank','13 patterns × 4 separated configurations','Same patterns, coordinate factors and Omega=I/104; current finite law'],
                ['Holdout','An overlapping historical holdout was not independent','Disjoint coordinate split plus genuinely fresh positions and separate excluded components']]))
            add('The current law is dnu=R_eta(p)p^(2alpha−1)dp dvarphi/(2πZ), with p^(−alpha) in every feature and C_phi=2√Z/sigma, C_beta=−i√Z/sigma, C_gamma=√Z/sigma. Gaussian amplitudes are species-specific; ghost partners have the prescribed internal coupling. Distinct neurons are independent. The old area/radial normalizer difference is notation, not an effect discovered here.\n')
            add(table(['Profile','R_eta(p)','Fixed epsilon_B'],[[f'R{i}',s,format(protocol['epsilons'][r],'.17g')] for i,(r,s) in enumerate(zip(protocol['regulators'],['exp(−epsilon_B p)','(1−exp(−p/epsilon_B))exp(−epsilon_B p)','exp(−epsilon_B(p+1/p))']),1)]))
            add('These epsilon values were imported from the current infinite-width TT relative-RMS minimax selection and were not reoptimized for presentation, alpha, calibration direction or task. Current TT alpha selections and 5% RMS near-optimal sets are imported and hash-identified in '+link('protocol.json')+'. Their values were checked by fresh integrations, not adopted as fresh experimental outputs.\n')
            add('## Observable definitions, splits and independent references\n')
            add('For TT, Q_s=(10/9)(z_s−w_s)^4 mu_X^TT(z_s,w_s), E_TT=√mean|Q_s−1|². All 64 ordered unit-disk pairs are used without a separation cut; the reserved 16 are evaluated without tuning. The complex deviation is squared before averaging. The separated response bank has 52 complex coordinates, realified as all real parts followed by all imaginary parts, ordered by pattern then configuration; y_X is this 104-vector and Omega=I/104 **after** its fixed engineering factors. Neither metric is inferred from the data. No zero-reference normalization or learned whitening occurs.\n')
            add(table(['Pattern index','Ordered operator pattern','Coordinate factor'],[[str(i),' '.join(p),
                '(z1−z2)^(sum dimensions)' if len(p)==2 else '(z1−z2)^2(z1−z3)^2' if p[0]=='T' else '(z1−z2)(z2−z3)(z3−z1)' if len(p)==3 else '(z1−z2)^2(z3−z4)^2'] for i,p in enumerate(PATTERNS)]))
            add('Current dimensions in these fixed factors are h_J=1 and h_T=2. Positions are truncated to the number of insertions; no position-dependent factors are fitted.\n')
            add(table(['Configuration','Historical-protocol positions','Genuinely fresh positions'],[[str(i),', '.join(map(str,z)),', '.join(map(str,f))] for i,(z,f) in enumerate(zip(POSITIONS,FRESH))]))
            add('Calibration uses the first two configurations for patterns other than indices 1, 6 and 8: 20 complex/40 real training coordinates. The remaining 32 complex/64 real coordinates are disjoint held-out coordinates; algebraic relations can make them statistically dependent. **Independent position validation** uses all 13 patterns at the four frozen fresh configurations, including JJJ, JJJJ and TJJ. The TT reserved16 bank does not substitute for this higher-point bank. Six additional excluded patterns at fresh positions are '+', '.join(' '.join(EXCLUDED[i]) for i in [0,1,2,3,7,8])+'. The dense excluded quartics '+', '.join(' '.join(EXCLUDED[i]) for i in [4,5,6])+' remain unresolved for C after bounded compilation attempts. No fitted point is relabelled independent validation.\n')
            add('Continuum benchmark labels come from separate existing contractions. The freshly reused current regression suite checks all nine ordered current OPEs, the stress OPE, current weight one, TT/TJ/TJJ/TTT and current-mode Grams through grade four. Both presentations give zero polynomial current/stress residuals after the existing numeric polynomial routine’s 2×10^−12 coefficient trim; this is a tolerance-based check, not a newly proved exact identity. Numerical mixed contractions agree at about 10^−15. Gram dimensions are 3,9,22,51 with numerical ranks 3,9,22,42 at 10^−8. The grade-four highest-root null and its overlaps are numerically small. These finite-grade checks do not prove equality of the entire Hilbert space. See '+link('results/physics_controls/results.json')+'.\n')
            add('## Gaussian regulator bias and finite-width corrections\n')
            add('The finite expectation is evaluated with the current full-ensemble elementary Wick prescription and exact feature-index partitions. Repeated-neuron terms are retained. Gaussian amplitude integration is only an expectation-preserving reorganization; it does not replace finite moments by Gaussian moments or sample-conditional Wick subtraction. Isotropic same-insertion elementary ensemble subtractions vanish, including under the gains used here; conditional internal contractions remain in the estimator. No finite Gaussian W/C agreement is imposed.\n')
            add(table(['Profile','W Gaussian E_TT (64)','C Gaussian E_TT (64)','W validation16','C validation16'],[[f'R{i}',*[fmt(sel(tt,name=n,regulator=r,L='infinity',alpha=0.)[k]) for k,n in [('primary_E_TT','W'),('primary_E_TT','C'),('validation_E_TT','W'),('validation_E_TT','C')]]] for i,r in enumerate(protocol['regulators'],1)]))
            add('For every coordinate, regulator bias=y_X(infinity)−y_reference, width correction=y_X(L,alpha)−y_X(infinity), and total residual is their sum. Their vector decomposition, complex/inverse-width coefficients and observable-family contributions are saved in '+link('results/bias/arrays.npz')+' and '+link('results/bias/results.json')+'. A fixed nonzero regulator bias cannot be removed merely by increasing sample count.\n')
            add(table(['Profile','Model','L','alpha','Regulator bias RMS','Width correction RMS','Total RMS'],[[f'R{i}',n,str(L),fmt(a),*[fmt(v[k]) for k in ['regulator_bias_RMS','width_correction_RMS','total_residual_RMS']]] for i,r in enumerate(protocol['regulators'],1) for n in ('W','C') for L in (256,4096) for a in (0.,.5,1.) for x in [sel(bias,name=n,regulator=r,alpha=a)] for v in [next(z for z in x['settings'] if z['L']==L)]]))
            add('The 104-coordinate RMS can be large because the original engineering factors and Omega are preserved. It is not a percentage or the manuscript TT RMS. Each family’s full-metric squared contribution and within-family RMS are exported; large aggregate improvements can conceal individual deterioration. Numerical integration uses independently compared radial orders 24 and 40; finite-difference and rank sensitivity below include their observed differences, rather than treating integration bars as whole-network fluctuations.\n')
            mechanism=load('mixed_feature_mechanism.json')
            add('One elementary mechanism check makes the shared-frequency effect explicit. For W’s existing scalar xi_b0 and its p=−beta, q=−gamma fields, at the four fresh positions in configuration 1, we evaluate E[xi1 xi2 p3 q4]−E[xi1 xi2]E[p3 q4]. The Gaussian factorization residual is below 9×10^−16. At finite L it equals a nonzero complex coefficient divided by L, with the coefficient changing under alpha. The independently evaluated L=256 and 4096 values agree after multiplication by L; '+link('results/mixed_feature_mechanism.json')+' retains the full values and radial-order checks. This is one elementary mechanism example, not a full bank covariance calculation.\n')
            add(table(['alpha','Complex coefficient of 1/L','Order24/40 coefficient difference'],[[fmt(x['alpha']),str([float(fmt(v)) for v in x['source_inverse_L_coefficient']]),fmt(x['coefficient_order_change'])] for x in mechanism['results']]))
            add('## Local response geometry and calibration directions\n')
            add('Each scalar species and ghost pair has an independent log-covariance coordinate: phi→exp(theta_phi/2)phi, beta/gamma→exp(theta_g/2)(beta/gamma), with identical input-derivative gains. W has two coordinates; C has twenty. Canonical normalizers, level/background-charge coefficients, current projections and all stress/affine polynomial coefficients stay fixed. These directions move away from the canonical algebra; they are neither exact conformal moduli nor the covariance-preserving alpha family. The species-resolved adapter retains gain exponents through the current readout compiler and differentiates their exponentials analytically, including all repeated-feature contributions.\n')
            add('The declared baseline is M_X=I in these log-covariance coordinates. A_X=Omega^(1/2)D_X M_X^(−1/2), H_X=A_X A_X^T. It is a chosen optimization metric across unequal parameter spaces, not a canonical physical identification. Singular values are computed from the actual population Jacobian, not a sampled individual-network NTK. Nonzero-range condition numbers are squared singular-value ratios. The resolved threshold is max(10^−9,10^−9 s_max,10 ||(D_40−D_24)/√104||_2); additional relative 10^−8 and 10^−10 ranks are exported.\n')
            keep=['continuum']+[r+'_Gaussian' for r in protocol['regulators']]+[f'{r}_L{L}_a{a:g}' for r in protocol['regulators'] for L in (256,4096) for a in (0.,.5,1.)]
            add(table(['Regime','W rank','C rank','W cond(H)','C cond(H)','W outside C','C outside W'],[[x['case'],*[str(x['models'][n]['rank']) for n in ('W','C')],*[fmt(x['models'][n]['condition_number']) for n in ('W','C')],fmt(x['W_outside_C_frobenius']),fmt(x['C_outside_W_frobenius'])] for x in g if x['case'] in keep]))
            add('Directional containment uses ||U_W−U_C U_C^T U_W||_F and its reverse, so dimensions and non-nesting remain visible; it is not inferred from rank alone. Principal angles, all singular/eigen spectra, actual Jacobians, fields, gain-column family norms, parameter-mode contents, tolerance sensitivity and six frozen nearby points per setting are in '+link('results/geometry/results.json')+' and '+link('results/geometry/arrays.npz')+'. Continuum target alignment is undefined when its residual is only roundoff, and is labelled accordingly.\n')
            add(table(['Case','Principal angles (degrees)'],[[x['case'],', '.join(fmt(a) for a in x['principal_angles_degrees'])] for x in g if x['case'] in ['continuum','symmetric_Gaussian','symmetric_L256_a0','symmetric_L4096_a0']]))
            add('The historical continuum ranks 2 and 8 survive this particular current bank, but they do not transfer to finite ensembles: C has 16–18 resolved Gaussian directions across the three regulators and 20 at the tested finite operating points, while W has two. Continuum W lies in C’s resolved range to numerical precision. At finite regulators the two ranges are not nested; for example, the R3 Gaussian angles are about 1.48 and 0.60 degrees, and the finite L=256 angles are about 4.90 and 0.15 degrees. Extra C directions therefore do not simply append to an unchanged W response.\n')
            add(table(['Canonical case','W nearby ranks','C nearby ranks','C order24→40 fixed-rank maximum angle (deg)'],[[x['case'],str(sorted({v['rank'] for v in x['models']['W']['nearby_points']})),str(sorted({v['rank'] for v in x['models']['C']['nearby_points']})),fmt(x['models']['C']['integration_range_check']['fixed_rank_max_subspace_angle_degrees'])] for x in g if x['case'] in ['continuum','exponential_Gaussian','smooth-ir_Gaussian','symmetric_Gaussian','symmetric_L256_a0','symmetric_L4096_a0']]))
            add('The canonical continuum rank need not persist after moving the covariance gains: those nearby points deform the algebra. Very small Gaussian singular values and the largest condition numbers are especially tolerance sensitive; the alternate ranks and fixed-rank order24/40 range changes quantify that sensitivity. Conditions are obtained by squaring resolved SVD ratios, rather than directly inverting a numerically singular 104×104 H.\n')
            rep=sel(g,case='symmetric_L256_a0')
            add(table(['R3 L=256 alpha=0','Rank threshold','Smallest resolved s','Target inaccessible fraction','Fast target weight','Slow target weight','Cost of accessible projection'],[[n,fmt(rep['models'][n]['rank_threshold']),fmt(rep['models'][n]['singular_values'][rep['models'][n]['rank']-1]),fmt(rep['models'][n]['inaccessible_fraction']),fmt(rep['models'][n]['fast_slow_target_weight']['fast']),fmt(rep['models'][n]['fast_slow_target_weight']['slow']),fmt(rep['models'][n]['accessible_projection_parameter_cost'])] for n in ('W','C')]))
            add('Fast/slow means the first floor(rank/2), at least one, versus the remaining resolved singular modes in descending order; this split is declared for description, not a fitted threshold. The cost is ||M^(1/2)delta theta_min||² for the accessible **projection** only. It is not a cost for attaining the full target when a perpendicular residual remains. Mode coefficients and the perpendicular vectors are exported to permit that distinction to be checked.\n')
            add('At R3, L=256, alpha=0, C leaves a smaller **fraction** of its own continuum residual outside its tangent range, but that residual starts much larger than W’s. Its squared minimum local projection cost is about 3492 versus 0.507 for W in the declared log-covariance metric, and cond(H) is about 7.77×10^12 versus 731. These costs describe unconstrained linear projections; they neither satisfy the bounded nonlinear fit automatically nor establish that C can attain the common target. C’s tiny slow-mode target weights can still be expensive after division by tiny singular values.\n')
            add('At the representative R3 finite point, the exported unit C displacement has inaccessible squared fraction '+fmt(rep['extra_C_direction']['inaccessible_fraction_in_W'])+' in W. It is constructed inside C’s resolved range, then tested against W’s range; exact orthogonality or nested ranges is not assumed. Its 104 components, minimum parameter preimage and shrinking perturbations at parameter norms 10^−2,10^−3,10^−4 are exported. These tests compare the actual nonlinear observable change with its derivative prediction; the reported error must shrink before a linear interpretation is credible.\n')
            with np.load(DATA/'geometry/arrays.npz') as ga:
                field_direction=ga['symmetric_L256_a0_extra_C_parameter_direction']
            field_direction=field_direction/np.linalg.norm(field_direction)
            add(table(['Parent elementary field coordinate','Kind','Component of normalized log-covariance direction'],[[rep['models']['C']['fields'][j][1],'scalar' if rep['models']['C']['fields'][j][0]=='s' else 'beta/gamma pair',fmt(field_direction[j])] for j in np.argsort(abs(field_direction))[::-1][:8]]))
            add('These are actual gains on the named parent scalar or internally coupled ghost pair, including the same gains on every derivative. The scalar/ghost columns in W change its one scalar covariance and its one pair covariance. In C, independent parent-species gains also change the denominator projections through the shared parent; they do not introduce independently sampled denominator fields or refit a current basis. Full 20-component preimages, gain-column family norms and singular-mode field contents identify which elementary variations generate the measured directions.\n')
            refined=load('geometry/extra_direction_refinement.json')
            fine=next(x['tests'] for x in refined['cases'] if x['case']=='symmetric_L256_a0')
            add(table(['R3 extra-C perturbation norm','Forward linearization relative error','Centered derivative relative error','Actual fraction outside W'],[[fmt(x['theta_norm']),fmt(x['relative_forward_linearization_error']),fmt(x['relative_centered_derivative_error']),fmt(x['actual_fraction_outside_W'])] for x in fine]))
            add('The coarse 0.01 displacement is strongly nonlinear; finer steps of the **same** direction are required to enter its local linear regime. Centered differences and still smaller forward perturbations expose both curvature and the eventual floating-point floor. This verifies a centered local displacement available to C; it is not a common-continuum training victory or a global impossibility theorem for W. All containment statements refer to the resolved subspaces at their declared tolerances, especially for the small Gaussian fringe modes.\n')
            add(table(['Model','Theta finite-difference relative errors','Nearby ranks','Alpha column norm','Alpha outside gains / column norm','Resolved range rank after alpha'],[[n,', '.join(fmt(v['relative_error']) for v in rep['models'][n]['gain_finite_difference_checks']),str(sorted({v['rank'] for v in rep['models'][n]['nearby_points']})),fmt(rep['models'][n]['alpha_response']['derivative_norm']),fmt(rep['models'][n]['alpha_response']['quotient_outside_gain_range_fraction_of_column_norm']),str(rep['models'][n]['alpha_response']['resolved_range_rank_after_alpha'])] for n in ('W','C')]))
            add('Alpha derivatives use the five-point Richardson combination of the frozen central steps 0.002 and 0.001. The added coordinate has metric 1, separately from the baseline gain comparison. A large alpha column can change a relative SVD threshold and obscure previously resolved gain modes; it cannot remove the exact response range. Accordingly, the joint SVD exports both base and appended ranks at the **same** joint threshold. A separate quotient test projects the alpha column outside the already resolved gain range, comparing its norm with ten times the projected finite-difference-step and order24/40 changes (and a 10^−9 normalized floor). Column normalization is used only to test a range; it does not change the alpha metric or H. Gaussian alpha derivatives vanish within each presentation. At the representative finite R3 point the range tests resolve an extra direction for both models; all other settings and numerical sensitivities are exported in '+link('results/geometry/alpha_response_refined.json')+' and '+link('results/geometry/results.json')+'. No extra neuron or exact conformal modulus is inferred.\n')
            add('## Alpha objectives and inverse-width structure\n')
            add(table(['Profile','Model','L','Imported TT alpha','Fresh E_TT 64','Reserved16 E_TT','Fresh−imported'],[[f'R{i}',n,str(L),fmt(x['alpha']),fmt(x['primary_E_TT']),fmt(x['validation_E_TT']),fmt(x['fresh_minus_imported_E'])] for i,r in enumerate(protocol['regulators'],1) for n in ('W','C') for L in (256,4096) for x in [next(v for v in tt if v['name']==n and v['regulator']==r and v['L']==L and v['TT_optimal_for_this_L'])]]))
            add('The imported near-optimal sets remain the original 5% RMS sets; they are not absolute-MSE optima. Fresh TT results agree with the imports at numerical precision, while reserved pairs remain untuned. The six alpha points are the union of {0,0.5,1} and compatible TT selections; a minimum among these points is not a newly optimized global objective.\n')
            alpha_rows=[]
            for n in ('W','C'):
                for L in (256,4096):
                    cells=[x for x in bias if x['name']==n and x['regulator']=='symmetric']
                    for objective,key in [('own-Gaussian width bias','width_correction_RMS'),('total continuum bank error','total_residual_RMS')]:
                        best=min(cells,key=lambda x:next(v[key] for v in x['settings'] if v['L']==L))
                        alpha_rows.append([n,str(L),objective,fmt(best['alpha']),fmt(next(v[key] for v in best['settings'] if v['L']==L))])
                    choices=[x for x in noise if x['name']==n and x['regulator']=='symmetric' and x['L']==L]
                    best=min(choices,key=lambda x:x['predicted_RMS_SE_for_executed_samples'])
                    alpha_rows.append([n,str(L),'amplitude-conditional Cartan SE',fmt(best['alpha']),fmt(best['predicted_RMS_SE_for_executed_samples'])])
                    best_mse=min(choices,key=lambda x:x['continuum_MSE_prediction'])
                    alpha_rows.append([n,str(L),'amplitude-conditional Cartan RMS-MSE',fmt(best_mse['alpha']),fmt(np.sqrt(best_mse['continuum_MSE_prediction']))])
                    for estimator in ('radius-conditional','residual radial'):
                        choices=[x for x in radial_variances if x['name']==n and x['regulator']=='symmetric' and x['L']==L and x['order']==56 and x['estimator']==estimator]
                        best=min(choices,key=lambda x:x['variance_complex'])
                        alpha_rows.append([n,str(L),estimator+' Cartan SE',fmt(best['alpha']),fmt(np.sqrt(best['variance_complex']/8192))])
                        mse=lambda x:abs(complex(*x['mean'])-1.5)**2/2+x['variance_complex']/8192
                        best=min(choices,key=mse)
                        alpha_rows.append([n,str(L),estimator+' Cartan RMS-MSE',fmt(best['alpha']),fmt(np.sqrt(mse(best)))])
            add(table(['R3 model','L','Objective','Best tested alpha','Value (own metric)'],alpha_rows))
            add('Finite-width coefficients are source-derived from the current exact feature partitions and then radially integrated, rather than fitted from archived arrays. The exact algebraic upper degree and numerically resolved coefficient vectors are distinguished. Each entire complex coefficient vector is tested; cancellation of one real component is not called cancellation of the observable. Horner evaluation is checked at held widths 512,1024,8192; these are consistency checks of the exact coefficients, not independent coefficient-fit validation. No historical polynomial degree is imposed.\n')
            add(table(['R3 model','alpha','Resolved leading 1/L power','Resolved max degree','Effective power L256→4096','RMS coefficient of 1/L'],[[n,fmt(a),str(x['resolved_leading_width_power']),str(x['resolved_max_degree']),fmt(x['effective_256_to_4096_power']),fmt(x['coefficient_norms'][1])] for n in ('W','C') for a in (0.,.5,1.) for x in [sel(bias,name=n,regulator='symmetric',alpha=a)]]))
            tw=load('bias/TT_width_structure.json')
            add(table(['R3 TT model','alpha','Source degree upper bound','Resolved leading power','Primary RMS of complex 1/L coefficient','Effective width power L256→4096'],[[x['name'],fmt(x['alpha']),str(x['exact_source_degree_upper_bound']),str(x['resolved_leading_width_power']),fmt(x['coefficient_primary_RMS'][1]),fmt(x['effective_256_to_4096_width_power'])] for x in tw if x['regulator']=='symmetric' and x['alpha'] in (0.,.4,.4666666666666667,.5,1.)]))
            add('Coefficient resolution uses the exported radial-order differences. A finite-pair effective power can differ from the leading asymptotic power when higher powers are important. Alpha selection can substantially change coefficients without removing the leading vector. Per-family and symmetry checks are needed before calling an aggregate change an improvement.\n')
            add('Across the displayed R3 alpha points the complete leading coefficient remains nonzero: the asymptotic correction is still order 1/L. Alpha mainly changes that vector and the higher-order terms. In particular, W’s TT correction has exact source degree one, whereas C’s has degree at most five; C’s apparent L=256-to-4096 power near 3.51 at alpha=1 reflects substantial higher-order terms, not cancellation of the full 1/L vector. The broader bank prefers alpha=0.433333 for W among the tested points, while its imported TT selection is 0.466667. The scalar-controlled sampling estimator prefers 0.4 for variance, and can prefer 0.5 once continuum bias enters MSE. These are distinct tasks and finite tested sets.\n')
            asy=load('symmetry_alpha/results.json')
            add(table(['R3 canonical model','L','alpha','Maximum relative TJJ Ward','Maximum scaled TJJ translation'],[[n,str(L),fmt(a),fmt(x['maximum_relative_Ward']),fmt(x['maximum_scaled_translation'])] for n in ('W','C') for L in (256,4096) for a in (0.,.5,1.) for x in [sel(asy,name=n,L=L,alpha=a)]]))
            add('The additional canonical alpha symmetry control uses the same frozen separations/translation and unchanged readouts, at all six alpha points. Its full output is '+link('results/symmetry_alpha/results.json')+'. These tests distinguish improved aggregate TT/bank bias from Ward or translation improvement; no alpha was tuned on a symmetry residual.\n')
            tradeoffs=[]
            with np.load(DATA/'bias/arrays.npz') as bank:
                for n in ('W','C'):
                    for L in (256,4096):
                        alpha=protocol['tt_optimal_imports']['symmetric'][n][str(L)]['alpha']
                        old=f'{n}_symmetric_a0';new=f'{n}_symmetric_a{alpha:g}'
                        cv=lambda a:a[:52]+1j*a[52:]
                        ro=cv(bank[f'{old}_L{L}_total_residual']);rn=cv(bank[f'{new}_L{L}_total_residual'])
                        eo=cv(np.polynomial.polynomial.polyval(1/L,bank[old+'_coefficient_order_change']))
                        en=cv(np.polynomial.polynomial.polyval(1/L,bank[new+'_coefficient_order_change']))
                        change=abs(rn)-abs(ro);threshold=1e-9+10*(abs(eo)+abs(en));worse=np.flatnonzero(change>threshold)
                        worst=int(np.argmax(change));before=sel(asy,name=n,L=L,alpha=0.);after=sel(asy,name=n,L=L,alpha=alpha)
                        tradeoffs.append(dict(name=n,L=L,alpha=alpha,increased_complex_coordinates=len(worse),
                            increased_indices=worse,absolute_residual_change=change,comparison_threshold=threshold,
                            largest_change_index=worst,largest_change_pattern=PATTERNS[worst//4],position_index=worst%4,
                            Ward_before=before['maximum_relative_Ward'],Ward_after=after['maximum_relative_Ward'],
                            translation_before=before['maximum_scaled_translation'],translation_after=after['maximum_scaled_translation']))
            jwrite(DATA/'alpha_tradeoffs.json',dict(source_sha256=sha(__file__),comparison='imported TT alpha versus alpha=0; current R3 broader-bank complex coordinate residual magnitudes',rows=tradeoffs))
            add(table(['R3 TT-selected point','L','alpha','Increased complex bank errors /52','Max relative Ward before→after','Max scaled translation before→after'],[[x['name'],str(x['L']),fmt(x['alpha']),str(x['increased_complex_coordinates']),fmt(x['Ward_before'])+' → '+fmt(x['Ward_after']),fmt(x['translation_before'])+' → '+fmt(x['translation_after'])] for x in tradeoffs]))
            add('An increased coordinate here means a larger **complex** total-residual magnitude than at alpha=0, beyond 10 times the summed order24/40 changes plus 10^−9. The full coordinate changes, thresholds and operator/position indices are in '+link('results/alpha_tradeoffs.json')+'. The table makes the aggregate-versus-component distinction explicit; it is not a validation-based alpha retuning.\n')
            add('## Short calibration, local dynamics and coordinate controls\n')
            add('These are calibrations of ensemble correlators, not end-to-end training of arbitrary network weights. The common target is the same independent continuum vector. The fit is 0.5(y−target)^T Omega(y−target)+0.5×10^−6||theta||², restricted to training coordinates without renormalizing Omega. The ported bounded local least-squares routine uses 24 iterations, |theta_i|≤0.3, a physical step cap of 0.02 and actual-loss backtracking. Canonical and two frozen perturbed starts are included; no post-outcome optimizer budget is selected.\n')
            fitrows=[]
            for r in protocol['regulators']:
                for L in (256,4096):
                    for n in ('W','C'):
                        x=sel(fits,name=n,regulator=r,L=L,start=0);f=sel(fresh,name=n,regulator=r,L=L,start=0)
                        fitrows.append([r,n,str(L),fmt(x['initial_aggregate_RMS']),fmt(x['initial_train_RMS'])+' → '+fmt(x['train_RMS']),fmt(x['initial_held_RMS'])+' → '+fmt(x['held_RMS']),fmt(f['canonical_RMS']),fmt(f['calibrated_RMS']),str(f['active_box_coordinates'])])
            add(table(['Profile','Model','L','Canonical full RMS','Fit RMS before→after','Held-coordinate RMS before→after','Canonical fresh RMS','Trained fresh RMS','Active bounds'],fitrows))
            rw=sel(fresh,name='W',regulator='symmetric',L=256,start=0);rc=sel(fresh,name='C',regulator='symmetric',L=256,start=0)
            add('For the representative common-continuum task, fresh-position C RMS changes by a factor '+fmt(rc['calibrated_RMS']/rc['canonical_RMS'])+' relative to its own canonical start, versus '+fmt(rw['calibrated_RMS']/rw['canonical_RMS'])+' for W. The final C/W fresh RMS ratio is '+fmt(rc['calibrated_RMS']/rw['calibrated_RMS'])+'. These are actual short-calibration outcomes at identical regulator/width/alpha, with unequal initial biases retained; they do not compare globally optimized presentations or isolate parameter dimension as a causal intervention.\n')
            add('At L=4096 the same canonical-start routine lowers C’s fitted error but worsens its fresh-position error for **all three profiles**. At R3 that error rises from about 1433 to 2054, while W falls from about 260 to 143. Thus C’s extra flexibility improves the declared R3 L=256 task relative to C’s own start, but supplies no uniform validation gain. Fresh response-kernel drift at the endpoint is '+fmt(sel(fresh,name='C',regulator='symmetric',L=4096,start=0)['relative_fresh_kernel_drift'])+' for C at R3 L=4096; a globally frozen-kernel interpretation is unsupported. The centered shrinking-displacement control below is the separate test where the local approximation is valid.\n')
            add(table(['R3 L256 fresh family','W canonical→trained RMS','C canonical→trained RMS'],[[family,*[fmt(v['canonical_families'][family]['absolute_RMS'])+' → '+fmt(v['calibrated_families'][family]['absolute_RMS']) for v in (rw,rc)]] for family in rw['canonical_families']]))
            add('Full trajectories and every start are in '+link('results/calibration/trajectories.npz')+' and '+link('results/calibration/fits.json')+'. Perturbed starts test this short routine’s local behavior; they do not establish a global optimum. The attempt to match initial error magnitudes uses the same target, metric and physical box. Feasibility is exported in '+link('results/calibration/matched_initial_attempts.json')+'; no comparison is silently forced when one presentation cannot attain the desired starting magnitude.\n')
            add('The matched-error attempt searches the frozen **uniform-gain line** within the physical box, targeting 1.05 times the larger canonical RMS. C reaches that magnitude in each tested setting; W does not reach it along that line. This is a failed matching attempt in the specified control family, not a proof of infeasibility throughout W’s full two-dimensional box. The additional C start is reported on its own; there is no claimed matched-error W/C trajectory comparison.\n')
            add(table(['Model (R3 L256)','Fresh RMS before→after','Excluded six-pattern RMS before→after','Max relative TJJ Ward before→after','Max scaled TJJ translation before→after'],[[n,fmt(f['canonical_RMS'])+' → '+fmt(f['calibrated_RMS']),fmt(e['canonical']['RMS'])+' → '+fmt(e['calibrated']['RMS']),fmt(s['canonical']['maximum_relative_TJJ_Ward'])+' → '+fmt(s['calibrated']['maximum_relative_TJJ_Ward']),fmt(s['canonical']['maximum_scaled_TJJ_translation'])+' → '+fmt(s['calibrated']['maximum_scaled_TJJ_translation'])] for n in ('W','C') for f in [sel(fresh,name=n,regulator='symmetric',L=256,start=0)] for e in [sel(excluded,name=n,regulator='symmetric',L=256,start=0)] for s in [sel(sym,name=n,regulator='symmetric',L=256,start=0)]]))
            add('Ward tests use each deformed model’s own JJ and analytic insertion derivatives at three T-spectator separations (0.075,0.027,0.012); translation tests shift every insertion by 0.17+0.11i. Absolute scaled and relative Ward residuals are both retained, including when denominators are small. The scope is one current component and these frozen positions, not every Ward identity. '+link('results/symmetry/fit_results.json')+' reports each residual; '+link('results/fresh_validation/results.json')+' and '+link('results/excluded/results.json')+' report families and excluded patterns individually.\n')
            wd=load('excluded/W_full_nine_results.json')
            add('The common six-pattern excluded RMS uses I_48/48; its W/C comparison shares the same fixed factors and metric. The additional three dense W quartics are evaluated at the representative R3 setting, yielding all nine W excluded patterns in a separate I_72/72 RMS. The latter is '+fmt(sel(wd,name='W',regulator='symmetric',L=256,start=0)['canonical']['all_nine_patterns_real_RMS'])+' before calibration and '+fmt(sel(wd,name='W',regulator='symmetric',L=256,start=0)['calibrated']['all_nine_patterns_real_RMS'])+' afterwards at L=256. '+link('results/excluded/W_full_nine_results.json')+' reports both widths and all starts. It supplies no result for the unresolved C quartics, and is not mixed into the 104-coordinate training metric.\n')
            add('Centered displacement tests instead target each model’s own canonical output plus a frozen tangent displacement. At parameter amplitudes 0.01,0.001,0.0001, 40 steps compare actual dynamics with the initial linear prediction and track ||H(theta)−H(0)||/||H(0)||. They are local geometric controls, not common-continuum training tasks.\n')
            add(table(['Model (R3 L256)','Amplitude','Max linear prediction error / initial RMS','Max kernel drift'],[[n,fmt(v['amplitude']),fmt(v['maximum_linear_prediction_error_relative_to_initial']),fmt(v['maximum_kernel_drift'])] for n in ('W','C') for x in [sel(controls,name=n,regulator='symmetric',L=256)] for v in x['local']]))
            add('The coordinate test uses theta=S zeta, S=diag(geomspace(0.2,5,p)), D_zeta=D_theta S and M_zeta=S^T M_theta S. Physical bounds and step caps are transformed through S; the quadratic penalty is ||S zeta||². With proper transport, H and physical trajectories agree up to floating-point arithmetic. Resetting the zeta metric to identity changes the optimizer. The gradient convention is D^T Omega(y−target)+lambda theta throughout.\n')
            add(table(['Model (R3 L256)','Transported max |delta theta|','Transported max output difference','Identity-reset final output difference'],[[n,fmt(x['transported_max_parameter_difference']),fmt(x['transported_max_output_difference']),fmt(x['identity_reset_final_output_difference'])] for n in ('W','C') for x in [sel(controls,name=n,regulator='symmetric',L=256)]]))
            add('## Calibration versus regulator extrapolation\n')
            add('The historical signed estimator 2y(epsilon/2)−y(epsilon) was executed as a separate five-arm ablation, not substituted for the main fixed-epsilon protocol. At fixed endpoints, epsilon→0 approaches an **undamped finite annulus**, not the continuum CFT. A first-order epsilon cancellation requires an asymptotic expansion about that reference and does not remove endpoint bias. Here epsilon p_plus is about 20 (10 at half epsilon), and epsilon/p_minus for R3 is about 2 (1 at half); these are not uniformly small expansion parameters. R2 also has a nonanalytic exp(−p/epsilon) factor. Therefore the historical cancellation argument is not established at these settings.\n')
            add(table(['Model','Arm (R3 L256 alpha0)','Training RMS','Held-coordinate RMS','Fresh-position RMS','Maximum relative Ward residual'],[[x['name'],x['arm'],fmt(x['train_RMS']),fmt(x['held_RMS']),fmt(x['fresh_RMS']),fmt(x['symmetry']['maximum_relative_TJJ_Ward'])] for x in extra]))
            add('At this finite setting the untrained signed estimator worsens fresh-position error in both presentations. Training through it also remains worse than the corresponding raw-trained arm. The especially large C deterioration shows that the historical extrapolation benefit does not transfer to this finite law and these endpoints; it is not evidence for a different canonical continuum theory.\n')
            add('The two trained signed arms use respectively the raw fit evaluated through the signed readout and a new bounded fit through that readout. The untrained signed arm isolates estimator change from calibration. All endpoints are retained; positive omitted-UV-tail envelopes are exported as bounds, not silently discarded, and are not full observable error bounds. Current Gaussian JJ/TT at epsilon fractions 1,1/2,1/4,0 identify the actual finite-annulus reference in '+link('results/extrapolation/epsilon_applicability.json')+'. Executed signed results describe an empirical control; they do not establish first-order cancellation or a superior regulator limit.\n')
            add('Sampling the signed control costs both evaluations. '+link('results/extrapolation_sampling/results.json')+' retains their joint real/imaginary covariance and checks Cov(2Y−X)=4Cov(Y)+Cov(X)−2(Cov(X,Y)+Cov(Y,X)); shared uniform inputs couple the full and half laws without changing their marginals. It is a canonical Cartan check, not a covariance estimate for the trained 104-coordinate bank.\n')
            add('## Estimator fluctuations, tails and accuracy gates\n')
            add('The sampling task is (z−w)^2 J3(z)J3(w), at z=1.3+0.1i,w=0.3+0.05i, with real/imaginary metric I_2/2. Literal products come from independent complete L-neuron networks. The amplitude-conditional estimator integrates the same Gaussian amplitudes while retaining common frequencies and scalar phases; its mean is unchanged, including repeated-index terms. Deterministic radial integration targets that same finite-law expectation. Neither conditional integration nor deterministic integration is an individual-network forward pass. Dropping repeated terms would define a different U-statistic and is not done.\n')
            add('Four independent repeats of 1024 complete networks/conditional banks are executed per frozen sampling cell (4096 total, batch16); deterministic order40/56 differences, real/imaginary means and covariances, repeat means and all seeds are saved in '+link('results/sampling/results.json')+' and the adjacent per-cell NPZ files. Raw ghost-stream product covariances and conditional scalar/ghost cross-covariances are retained. The nine active C ghost contributions share one conditional spectral kernel; they are not nine independent observations. Their conditional covariance has rank one in that stream index.\n')
            add('The generalized historical Hoeffding calculation uses the current jointly distributed S,G,H conditional kernels. For F=a S_bar+b(G_bar²+H_bar²), the diagonal terms remain in u=aS+(b/L)(G²+H²). The first projection is u−E[u]+2(1−1/L)b(mu_G delta G+mu_H delta H); the degenerate quadratic remainder supplies the other variance term. Means are anchored by current deterministic radial moments. Full-annulus, log-radius importance integration with four independent scrambled Sobol replicates at 2^16 and 2^18 points estimates the required one-neuron moments. This yields the **complete conditional Cartan variance**, not raw-network or full-bank variance. Exhaustive finite-distribution enumeration verifies the complex covariance formula.\n')
            add(table(['R3 model','L','alpha','Predicted conditional RMS SE, S4096','Empirical / integrated variance','Resolution relative change','p<0.02 first-order share of full variance','Estimated samples for SE≤0.03'],[[n,str(L),fmt(a),fmt(x['predicted_RMS_SE_for_executed_samples']),fmt(x['empirical_over_integrated_conditional_variance']),fmt(x['moment_resolution_relative_change']),fmt(x['low_radius_first_order_fraction_of_full_variance']),fmt(x['estimated_samples_for_SE_gate'])] for n in ('W','C') for L in (256,4096) for a in (0.,.5,1.) for x in [sel(noise,name=n,regulator='symmetric',L=L,alpha=a)]]))
            add('Moment-integration replicate ranges and resolution changes measure numerical stability; they are not rigorous confidence bounds. The p<0.02 entry is a positive first-order contribution divided by the full conditional variance, not a raw-output or whole-bank tail fraction. Literal samples have only empirical variance; finite moments alone do not establish that short runs resolve it. Compare independent repeat means, maximum samples, top-1% centered second-moment shares and the conditional tail calculation before interpreting an apparently small SE.\n')
            add('The more integrated historical Cartan task is also adapted to the current law. The **radius-conditional estimator** integrates Gaussian amplitudes, scalar phases and frequency angles with the unchanged current pair compiler, leaving one shared radius per neuron. Its diagonal is E_angle(G_i²+H_i²), not E_angle(G_i)²+E_angle(H_i)². Keeping that distinction preserves the finite-L expectation. A second **residual-radial estimator** adds the fixed zero-mean scalar control variate a(E[S]−sample E[S|p]); its scalar expectation is computed by current numerical integration, without a continuum target. These are estimators of the unchanged readout, not alternate readouts or U-statistics that drop repeated terms.\n')
            add('The radius-conditioned target is checked against the independent full-current moment compiler at L=1,256,4096 before its production variance/sampling run. Complete real/imaginary covariance uses the joint shared-radius Hoeffding formula and the current radial quadrature at orders 24,40,56. It has deterministic moment-integration uncertainty, unlike whole-network fluctuations. Four new independent repeats of 1024 at R3, L=256/4096 and alpha=0,0.5,1 use seeds disjoint from the amplitude study. '+link('results/radial_sampling/preflight.json')+', '+link('results/radial_sampling/variances.json')+' and '+link('results/radial_sampling/samples.json')+' retain targets, covariances, tails, replicates and numerical changes. This extension changes the estimator only; settings, readouts and accuracy gates stay fixed.\n')
            add(table(['R3 model','L','alpha','Estimator','Empirical RMS SE','Integrated-variance RMS SE','Finite-law SE gate','Continuum gate (integrated SE)'],[[x['name'],str(x['L']),fmt(x['alpha']),x['estimator'],fmt(x['RMS_sampling_SE']),fmt(x['predicted_RMS_SE']),fmt(x['finite_law_gate_pass']),fmt(x['integrated_variance_total_gate_pass'])] for x in radial_samples]))
            ratios=[]
            for rv in radial_variances:
                if rv['name']=='W' and rv['order']==56 and rv['estimator']=='residual radial':
                    cv=sel(radial_variances,name='C',regulator=rv['regulator'],L=rv['L'],alpha=rv['alpha'],order=56,estimator='residual radial')
                    ratios.append(cv['variance_complex']/rv['variance_complex'])
            coefficient_audit=load('radial_sampling/coefficient_audit.json')
            add('For this fixed scalar-control residual estimator, the observed C/W integrated variance ratio ranges from '+fmt(min(ratios))+' to '+fmt(max(ratios))+' over the frozen laws/widths. The actual current coefficients give b_C/b_W=9. The common radial ghost contribution therefore has nine times the centered amplitude, rather than nine-independent-pool averaging. Paired fresh residual draws verify that relation with maximum relative discrepancy '+fmt(max(x['relative_residual_norm'] for x in coefficient_audit['paired_checks']))+'; '+link('results/radial_sampling/coefficient_audit.json')+' exports the coefficients and checks. This is an estimator-specific current-law variance relation, not a reused historical timing ratio or a statement that C takes that many times the arithmetic work. The amplitude-only estimator has a different variance ratio because its scalar fluctuations and cross-covariances remain.\n')
            add('The scalar control changes practical precision sharply. At R3, alpha=0.5 and L=4096, the integrated RMS SE for 4096 estimates falls from about 3.11 to 0.00404 in W, and from 13.08 to 0.03637 in C, relative to amplitude-only conditioning. W passes both frozen gates in that executed residual-radial cell. C’s finite-law bias there is about 0.3215 in I_2/2, already above the 0.1 continuum gate even with unlimited samples. W at alpha=1 and L=4096 passes the integrated sampling-SE gate but fails the executed total-error gate. An estimator improvement must not be attributed to a changed architecture, regulator or readout.\n')
            add('For independent estimates, MSE against the continuum is ||mu−reference||²_(I2/2)+tr(Sigma)/(2S). The first term is finite-law bias; the second is estimation error. Sampling-uncertainty gate SE≤0.03 and total-error gate observed continuum RMS+1.96 SE≤0.1 were frozen before production. The latter is a descriptive gate, not guaranteed Gaussian coverage for heavy tails. Integrated conditional variance supplies a separate gate audit. Sample/time requirements projected from variance and observed throughput are explicitly **estimates**, not executed experiments or certified bounds. Tight continuum gates with excessive fixed bias remain unattainable by sampling alone.\n')
            add(table(['Estimator','Executed cells','Empirical SE gate passes','Empirical total-error gate passes'],[[est,str(len(q)),str(sum(x['finite_law_uncertainty_gate_pass'] for x in q)),str(sum(x['total_error_gate_pass'] for x in q))] for est in ['literal network products','amplitude-conditional shared-bank'] for q in [[x for x in samples if x['estimator']==est and x['L'] in (256,4096)]]]))
            add('## Measured computational workloads\n')
            add('Three fresh sequential workers per presentation use CPU only and OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=NUMEXPR_NUM_THREADS=1. Existing heatmap and study workers must be idle; unrelated user services are preserved. Each cold task constructs only its requested presentation, builds the explicit C denominator affine readout, compiles finite moments/gain dependence, sets up order40 radial coefficients, performs the 24-step calibration task and evaluates fresh positions. Persistent coefficient/graph storage is separately measured; warm population/Jacobian calls amortize that setup. The published timing record states memory, caches, precision and exclusions.\n')
            phases=list(times[0]['phase_seconds']);timingrows=[]
            for phase in phases+['production_task_seconds','production_including_startup_and_IO_seconds','including_interpreter_startup_seconds']:
                vals={n:np.array([x['phase_seconds'][phase] if phase in x['phase_seconds'] else x[phase] for x in times if x['name']==n]) for n in ('W','C')}
                timingrows.append([phase,*['not applicable' if phase=='denominator_affine_preprocessing' and n=='W' else fmt(np.median(vals[n]))+' ['+fmt(vals[n].min())+', '+fmt(vals[n].max())+']' for n in ('W','C')],
                    '—' if phase=='denominator_affine_preprocessing' else fmt(np.median(vals['C'])/np.median(vals['W']))])
            add(table(['Workload, seconds','W median [range]','C median [range]','C/W median ratio'],timingrows))
            hardware=load('benchmark/stage_protocol.json')
            add('Hardware/runtime record: '+hardware['platform']+'; '+hardware['processor']+'; '+str(hardware['hardware'])+' logical CPUs; Python '+hardware['Python']+'; NumPy '+hardware['numpy']+'. Float and long-double mantissa precisions are '+str(hardware['float_mantissa_bits'])+' and '+str(hardware['longdouble_mantissa_bits'])+' bits respectively on this host. Exact rational readout construction precedes numerical conversion; special-function evaluation and current floating-point reductions are unchanged.\n')
            add('A cold run means a fresh interpreter and empty process-local graph/coefficient caches. The operating-system file cache is not flushed; CPU affinity, boost frequency and unrelated background services are not controlled. The three-repeat ranges describe observed variation under those conditions, not confidence intervals or hardware-independent ratios.\n')
            add('The production-task total sums construction, denominator preprocessing, compilation, radial setup, optimizer and fresh-position work. Benchmark-only warm/Jacobian loops, coefficient-cache byte-count serialization and separate scientific validation are excluded. The startup-inclusive production estimate adds measured launch/label-load/result-IO overhead; raw launch-to-exit is also retained and includes the measurement loops. Warm-call counts are 1000 banks and 200 Jacobians, after three declared warmups. These are compiled population computations. No timing is called a raw neural forward or a universal complexity bound. Sampling is a separate alternative, not added to deterministic population computation.\n')
            add('The gain-dependent warm bank retains all species-resolved covariance gains. A separate canonical-coefficient collection phase freezes theta=0, followed by 1000 contractions of its exact inverse-width polynomial; that cheaper workload has no remaining covariance-gain freedom. Neither workload includes a new radial integration at each warm call. Their differing cache assumptions are explicit rather than combined into one evaluation ratio.\n')
            canonical_times=load('canonical_benchmark/results.json');ctrows=[]
            canonical_phases=list(canonical_times[0]['phase_seconds'])+['production_task_seconds','including_startup_and_check_label_load_seconds']
            for phase in canonical_phases:
                values={n:np.array([x['phase_seconds'][phase] if phase in x['phase_seconds'] else x[phase] for x in canonical_times if x['name']==n]) for n in ('W','C')}
                ctrows.append([phase,*['not applicable' if phase=='denominator_affine_preprocessing' and n=='W' else fmt(np.median(values[n]))+' ['+fmt(values[n].min())+', '+fmt(values[n].max())+']' for n in ('W','C')],
                    '—' if phase=='denominator_affine_preprocessing' else fmt(np.median(values['C'])/np.median(values['W']))])
            add('A separate set of three fresh workers per presentation compiles the **canonical-only** current readouts directly with the existing compiler, without a gain-response cache or optimizer. This measures the alternative one-off mean computation, followed by cached evaluation and fresh positions. Its outputs are cross-checked against the gain-dependent evaluator’s canonical finite mean; the comparison does not replace the explicit C stress readout by a continuum identity.\n')
            add(table(['Canonical-only workload, seconds','W median [range]','C median [range]','C/W median ratio'],ctrows))
            add('The largest canonical/current-gain relative mean cross-check discrepancy is '+fmt(max(max(x['finite_mean_crosscheck_relative_error'],x['fresh_mean_crosscheck_relative_error']) for x in canonical_times))+'. Canonical-only coefficient storage, graph sizes, memory and physical gate outcomes are in '+link('results/canonical_benchmark/results.json')+'. A cheap cached width contraction is not a fresh-position integral or an individual-network forward pass.\n')
            add(table(['Model','Compiled storage bytes (median)','Population coefficients bytes','Peak working set bytes (median)','Fresh bank 1% relative gate passes /3'],[[n,fmt(np.median([x['compiled_cache_bytes'] for x in times if x['name']==n])),str(next(x['population_component_bytes'] for x in times if x['name']==n)),fmt(np.median([x['peak_working_set_bytes'] for x in times if x['name']==n and x['peak_working_set_bytes'] is not None])),str(sum(x['bank_accuracy_gate_pass'] for x in times if x['name']==n))+'/3'] for n in ('W','C')]))
            add('A failed 1% fresh-bank gate has no measured time-to-accuracy. Increasing sample count does not repair deterministic regulator/width bias; the regulator is not retuned. TJJ symmetry acceptance is reported separately in the scientific diagnostics, whose preparation is excluded from these task clocks. There is no new epsilon or exhaustive alpha optimization campaign: compatible current epsilon/TT-alpha selections are reused. The six frozen alpha comparisons and their shared data generation are study overhead, separate from a production operating point; '+link('results/study_overhead.json')+' records those elapsed integration/analysis costs with their concurrency limitations. The imported current epsilon-search status records 141.3136 seconds; the imported heatmap renderer records 22.5756 seconds with zero new finite integrations. These are archived phase records, not newly measured costs or a complete account of earlier alpha-coefficient generation. That earlier complete search cost is not remeasured or silently charged as zero.\n')
            add(table(['Equal Gaussian-amplitude budget','L','Gaussian amplitudes','Shared spectral/phase coordinates','Gain coordinates','Canonical bank RMS'],[[n,str(x['supplement_equal_amplitude_budget']['L']),'13440',str(x['supplement_equal_amplitude_budget']['shared_frequency_phase_coordinates']),str(x['supplement_equal_amplitude_budget']['calibration_parameters']),fmt(x['supplement_equal_amplitude_budget']['canonical_RMS'])] for n in ('W','C') for x in [next(v for v in times if v['name']==n)]]))
            add('Equal-L comparisons use 3L Gaussian amplitudes for W and 35L for C. The supplementary equal-amplitude budget uses W L=4480 and C L=384, both 13440 amplitudes. Shared frequencies/phases cost 3L real spectral/phase coordinates separately; gains cost 2 versus 20 parameters. Equal amplitude count does not equate compilation, arithmetic, spectral draws, error or optimization effort. Supplementary warm timings and literal/conditional Cartan results are exported under their actual widths.\n')
            sb=load('sampling_benchmark/results.json');sbrows=[]
            for n in ('W','C'):
                for L in (256,4096):
                    q=[v for v in sb if v['name']==n and v['L']==L]
                    for estimator in ('literal','conditional','radius-conditional','residual radial'):
                        seconds=np.array([v['estimator_seconds'][estimator] for v in q])
                        if estimator=='conditional':
                            v=sel(noise,name=n,regulator='symmetric',L=L,alpha=.5)
                            estimate=v['estimated_samples_for_SE_gate']*np.median(seconds)/1024
                        elif estimator in ('radius-conditional','residual radial'):
                            v=sel(radial_variances,name=n,regulator='symmetric',L=L,alpha=.5,order=56,estimator=estimator)
                            estimate=v['variance_complex']/(2*protocol['sampling']['se_gate']**2)*np.median(seconds)/1024
                        else:estimate=None
                        sbrows.append([n,str(L),estimator,fmt(np.median(seconds))+' ['+fmt(seconds.min())+', '+fmt(seconds.max())+']',fmt(estimate)])
            add(table(['R3 alpha0.5 model','L','Estimator','1024 estimates, seconds median [range]','Projected estimator-loop seconds for finite-law SE≤0.03'],sbrows))
            setup_rows=[]
            for n in ('W','C'):
                q=[v for v in sb if v['name']==n and v['L']==4096]
                for key in list(q[0]['phases'])+['within_worker_seconds','including_startup_seconds']:
                    v=np.array([x['phases'][key] if key in x['phases'] else x[key] for x in q])
                    setup_rows.append([n,key,fmt(np.median(v))+' ['+fmt(v.min())+', '+fmt(v.max())+']'])
            add(table(['Sampling worker, R3 L=4096 alpha=0.5','Phase','Seconds median [range]'],setup_rows))
            add('These Cartan timings use three additional fresh sequential workers for each setting, plus the equal-amplitude-budget settings. They separate current/readout construction, shared-law CDF/normalizer setup, literal-network, amplitude-conditional, radius-conditional and residual-radial estimation, and a deterministic population alternative. Full worker/startup records are in '+link('results/sampling_benchmark/results.json')+'. Each displayed projection combines independently integrated estimator variance with measured estimator-loop throughput, excluding separately reported setup/startup. It is not an executed time-to-accuracy; the continuum gate can remain impossible despite a reachable sampling-SE gate. Raw-network matched-precision projections are not certified because their full variance is unresolved by the short raw sample.\n')
            add('The full sampling worker executes all four estimator loops for comparison; its launch-to-exit time is not the cost of any single estimator. A chosen residual-radial task requires its field/readout and spectral setup, scalar control setup and sampling loop, plus startup if requested; the separately timed deterministic current integral is an alternative, not a required extra stage of that task. Here the one-off deterministic Cartan integral is about a tenth of a second, whereas the residual-radial loop requires roughly one second for W’s projected SE gate. This narrow task therefore gives no reason to add sampled estimation to an already available deterministic expectation. These comparisons do not generalize to arbitrary observables.\n')
            add('## Higher-correlation negative control\n')
            add('The existing angle-0.1 parent-field current-mixing control is reconstructed using the current parent polynomials. Its continuum two-point maximum scaled discrepancy is '+fmt(physics['wrong_continuum_two_point_max_error'])+'; the existing affine-closure diagnostic refuses a nonconstant double pole. The old covariance argument is not assumed at finite parameters: the actual current two-point matrices are evaluated, and matching is not exact there. A finite mismatch alone does not identify whether orthogonality or variance matching is responsible. The differences are retained without refitting a basis or changing the law.\n')
            hc=load('physics_controls/wrong_continuum_higher.json')['results']
            add(table(['Continuum higher control','Canonical scaled value','Modified scaled value','Absolute difference'],[[' '.join(x['pattern']),str(x['canonical']),str(x['modified']),fmt(x['absolute_difference'])] for x in hc]))
            add(table(['R3 alpha0','Max scaled JJ difference','Complex scaled JJJ difference','Absolute scaled JJJJ difference'],[[str(x['L']),fmt(x['current_two_point_max_scaled_difference']),str([float(f'{v:.6g}') for v in x['JJJ_scaled_difference']]),fmt(x['JJJJ_scaled_absolute_difference'])] for x in physics['wrong_readout'] if x['regulator']=='symmetric' and x['alpha']==0.]))
            add('Thus similar continuum two-point data do not certify a correct affine construction. At the tested finite settings this control also has detectable JJ differences; it cannot be advertised as exactly covariance matched there. It is deliberately modified readout data, not a third candidate in the primary W/C comparison.\n')
            add('## Evidence, numerical limits and reproducibility\n')
            add('The run is identified by protocol SHA-256 `'+protocol['protocol_sha256']+'`. '+link('protocol.json')+' binds current numerical source hashes, full-precision epsilons, alpha imports/near-optimal sets, seeds, patterns, positions, gains, splits, metrics and stopping rules. '+link('README.md')+' gives runnable command order. '+link('SOURCE_MANIFEST.json')+' identifies published source; '+link('RESULT_INVENTORY.json')+' identifies retained local outputs. New code adapts historical drivers to current evaluators; it does not rebuild Wakimoto theory or modify correct normalization code.\n')
            add(table(['Central claim','Primary supporting local outputs'],[
                ['Continuum agreement and wrong-current test',link('results/physics_controls/results.json')+'; '+link('results/physics_controls/arrays.npz')],
                ['Actual response geometry',link('results/geometry/results.json')+'; '+link('results/geometry/arrays.npz')],
                ['TT selection compatibility',link('results/tt_diagnostic/results.json')+'; per-pair complex Q coefficients'],
                ['Bias and width powers',link('results/bias/results.json')+'; '+link('results/bias/arrays.npz')],
                ['Nonlinear calibration and coordinates',link('results/calibration/fits.json')+'; '+link('results/calibration/local_controls.json')+'; trajectories NPZ'],
                ['Fresh and excluded checks',link('results/fresh_validation/results.json')+'; '+link('results/excluded/results.json')],
                ['Ward/translation and signed ablation',link('results/symmetry/fit_results.json')+'; '+link('results/extrapolation/arms.json')],
                ['Estimator variance, tails and gates',link('results/sampling/results.json')+'; '+link('results/sampling/precision_audit.json')+'; '+link('results/conditional_noise/results.json')],
                ['Workload-resolved cost',link('results/benchmark/results.json')+'; '+link('results/sampling/timings.json')]]))
            add('All these numerical arrays and caches remain local under the user’s no-dataset-upload instruction. Reports, source, frozen configurations, provenance and final figures are pushed; a GitHub checkout regenerates the excluded datasets using the documented local inputs. Existing campaigns and heatmap work are preserved. Historical timing ratios 3.12,1.48,81.6, old alpha optima near 1.04/0.48 and old polynomial degrees are comparison history only; none is reused as a current result. The recovery report '+ '[recovered-results-20261021/REPORT.md](recovered-results-20261021/REPORT.md)'+' identifies that history.\n')
            add('Progress Relay uses the guide-specified wheel in the actual project virtual environment, one reporter per command, local tqdm and bounded shutdown. Live connection/flush, known/unknown totals, cancellation, worker failure and a safe actual finite-law script smoke were exercised; offline tests are separate. Lifecycle JSON files state connection and flush outcomes. These checks establish client-side connectivity and shutdown; only the user can confirm viewer display. Interrupted resource-limited exploratory workers are recorded as interrupted or failed, not successful physics tests.\n')
            add('Numerical rank is bank-, metric-, tolerance- and operating-point-dependent. Tiny singular values do not by themselves demonstrate useful calibration. The finite conditional-variance calculation has integration uncertainty and does not supply raw-network or dense bank covariance. Short bounded fits do not establish global optima. The signed estimator has no established leading-error cancellation at the current endpoints. Three excluded dense C quartics remain unresolved; all other completed tests are reported without requiring unrelated studies to finish.\n')
            add('## Figure captions and manuscript text\n')
            figures=json.loads((HERE/'figures/manifest.json').read_text())
            for fig in figures:
                add('**'+fig['file']+'.** '+fig['caption']+' '+link('figures/'+fig['file']+'.pdf','PDF')+' / '+link('figures/'+fig['file']+'.png','PNG')+'\n')
            add('Graphics have no titles, subtitles, legends or panel letters. The captions above and the LaTeX passages supply their interpretation. Manuscript-ready text is in '+link('SECTION4_CURRENT_DIRECT_COSET.tex')+'; technical details are in '+link('APPENDIX_RESPONSE_COST.tex')+'.\n')
            add('## What this rerun establishes\n\nFor these specified neural presentations, the tested limiting current/stress theory agrees, while finite approximation and computational behavior depend on the elementary neural presentation, the regulator, alpha, width, calibration metric and estimator. The response arrays demonstrate what each frozen calibration family can reach locally; trajectories test what the short nonlinear routine actually improves; independent position/component and Ward checks expose its limits. Sampling and cost records distinguish an expectation from a network realization and a failed accuracy gate from a successful task. This does not establish universal superiority of either presentation, an exact conformal modulus, equality of every finite Gaussian mean, or a global training/complexity theorem. The other rank/depth/sewing/transfer/compression studies remain outside this rerun.\n')
            (ROOT/'CURRENT_DIRECT_COSET_REANALYSIS.md').write_text('\n'.join(paragraphs),encoding='utf-8');task.advance()
            sec=r'''% Current direct/coset reanalysis, Section 4 passage (version 1).
\paragraph{Presentation-dependent finite approximation.}
We compare two neural presentations of the tested limiting $SU(2)_3$
current sector: the direct presentation $W$ and the bosonic
$SU(6)_1/SU(3)_2$ presentation $C$. The coset stress readout remains the
explicit parent-minus-denominator affine polynomial, with the same parent
fields. Current continuum contractions and low-grade regressions agree,
while fixed-regulator Gaussian correlators and finite-width corrections
remain presentation dependent. The spectral exponent $\alpha$ preserves
each Gaussian covariance but changes repeated-feature contributions at
finite feature width $L$; an optimum for the complex relative-RMS $TT$
diagnostic is therefore not an optimum for every current bank or estimator.

\paragraph{Local calibration geometry.}
For a realified observable bank $y_X$, a fixed positive metric $\Omega$,
and declared parameter metric $M_X$, define
\[
 D_X=\partial_\theta y_X,\qquad
 A_X=\Omega^{1/2}D_XM_X^{-1/2},\qquad H_X=A_XA_X^T.
\]
The log-covariance calibration families have two coordinates for $W$ and
twenty for $C$. Their continuum response ranks on the stated bank are
two and eight; finite-regulator and finite-width ranks must be checked
separately. Extra coset directions can enlarge accessible response space
while introducing very slow modes. Their practical value depends on
target alignment, inaccessible residuals, conditioning and the declared
optimizer, as tested by short nonlinear calibration and fresh-position
validation. These derivatives describe ensemble hyperparameters, not an
individual-network neural tangent kernel. Neither these covariance gains
nor $\alpha$ are claimed to be exact conformal moduli.

\paragraph{Accuracy and computation.}
We separate regulator bias, finite-width correction and estimation error.
Literal network products, conditional estimates (including the retained
same-neuron diagonal), residual radial estimation and deterministic
population integration target the same unchanged finite readout but have
different fluctuations and costs. Shared spectral variables require their
cross-covariances to be retained. Workload-resolved timings and frozen
accuracy gates are reported separately; failure of a gate is not assigned
a time-to-accuracy. Results concern these presentations, numerical settings
and tasks, and do not imply a universal complexity ordering.
'''
            sec+='\n\\paragraph{Representative frozen setting.}\nAt R3, $L=256$ and $\\alpha=0$, the declared $104$-coordinate bank\n'
            sec+=f"has resolved gain ranks ${rep['models']['W']['rank']}$ and ${rep['models']['C']['rank']}$ for $W$ and $C$.\n"
            sec+=f"The separately tested spectral direction extends these resolved ranges to ranks ${rep['models']['W']['alpha_response']['resolved_range_rank_after_alpha']}$ and ${rep['models']['C']['alpha_response']['resolved_range_rank_after_alpha']}$, respectively,\n"
            sec+='without adding neurons. These ranks are local, metric- and precision-qualified;\nGaussian spectral derivatives vanish. The detailed error and workload tables\nretain failures of the physical-accuracy gates rather than inferring a\nmatched-accuracy advantage from runtime alone.\n'
            (HERE/'SECTION4_CURRENT_DIRECT_COSET.tex').write_text(sec,encoding='utf-8');task.advance()
            app=r'''% Technical appendix passage; see the versioned protocol and local arrays.
\paragraph{Response protocol and coordinate transport.}
The response bank consists of thirteen ordered operator patterns at four
separated configurations, hence $52$ complex or $104$ real coordinates.
The fixed engineering factors precede $\Omega=I_{104}/104$. This metric
differs from the manuscript $TT$ diagnostic
$E_{TT}=\sqrt{\langle |(10/9)(z-w)^4\mu^{TT}-1|^2\rangle}$ on the
saved ordered disk pairs. No learned whitening or current renormalization
is used. Each elementary scalar and each ghost pair receives a
log-covariance gain, with field amplitudes and input derivatives multiplied
by $e^{\theta_i/2}$; canonical normalization and all readout coefficients
remain fixed. Full finite-neuron moment differentiation retains repeated
feature indices. The baseline parameter metric is $M=I$.
Under $\theta=S\zeta$, use $D_\zeta=D_\theta S$ and
$M_\zeta=S^TM_\theta S$, transporting the physical box, step cap and
penalty as well. Resetting the transformed metric to identity changes the
optimization problem. For loss $\frac12r^T\Omega r$ the gradient is
$D^T\Omega r$. The nonzero eigenvalues of $H$ are the squares of the
resolved singular values of $A$.

\paragraph{Precision and accessibility.}
The response threshold is the maximum of $10^{-9}$,
$10^{-9}\sigma_{\max}$ and ten times the observed spectral-norm
Jacobian difference between radial orders $24$ and $40$ after observable
metric scaling. Alternative relative thresholds, finite differences,
nearby frozen points, principal angles and both directional containment
residuals are exported. If $b=\Omega^{1/2}(y_{\rm target}-y_X)$ and
$A=U\Sigma V^T$ on the resolved range, the accessible target is $UU^Tb$,
the inaccessible part is $(I-UU^T)b$, and the minimum squared local
parameter cost of the accessible projection is
$\|\Sigma^{-1}U^Tb\|^2$. It is not a full-target cost when a perpendicular
residual remains. Shrinking perturbations and measured kernel drift test
the local linear approximation rather than assuming a globally frozen
kernel. The extra $\alpha$ coordinate has separately declared metric one.

\paragraph{Estimation, extrapolation and workload cost.}
Regulator bias is $y_X(\infty)-y_{\rm ref}$, width correction is
$y_X(L,\alpha)-y_X(\infty)$ and their sum is the total residual.
Gaussian covariance independence of $\alpha$ is checked within each
presentation, not by equating the two regulated Gaussian outputs.
For independent Cartan estimates in metric $I_2/2$,
$\operatorname{MSE}=|\mu-\mu_{\rm ref}|^2/2+
\operatorname{tr}(\Sigma)/(2S)$.
An exact degree-two Hoeffding decomposition for the joint shared-law
conditional kernels retains diagonal feature terms. Full-annulus moment
integration, independent repeats and explicit low-radius contributions
test variance stability. Its numerical uncertainty is separate from
whole-network fluctuation and does not provide dense bank covariance.
With $s_i,g_i,h_i$ the amplitude/angle/phase conditional kernels at radius
$p_i$, the same-neuron diagonal is
$q_i=\mathbb E[G_i^2+H_i^2\mid p_i]$, rather than $g_i^2+h_i^2$.
The unchanged finite mean has the unbiased radius-conditioned estimator
\[
 \widehat\mu_{\rm rad}=a\bar s+b\left[\bar g^2+\bar h^2+
 L^{-2}\sum_i(q_i-g_i^2-h_i^2)\right].
\]
A fixed scalar control variate replaces $\bar s$ by its current finite-annulus
expectation, evaluated numerically with an independent order check. It changes
the estimator variance, not the readout. Its complete variance is computed
from the joint shared-radius Hoeffding projections; its numerical integration
error is separate from literal-network fluctuations. Full-current compiler
checks include $L=1$, where discarding the diagonal is especially visible.
The signed control $2y(\epsilon/2)-y(\epsilon)$ costs both evaluations and
retains their covariance. At fixed finite endpoints its small-$\epsilon$
reference is the undamped annulus; dominant-error cancellation and removal
of endpoint bias are not assumed.

Fresh sequential single-thread CPU workers separate construction,
denominator/affine preprocessing, compilation, radial setup, warm
population evaluation, Jacobians, optimizer work, fresh positions and
interpreter startup. Sampling is a distinct alternative workload. Warm
calls amortize stored graph and coefficient setup; memory and storage are
reported. Equal feature width and the supplementary Gaussian-amplitude
budget ($3L$ versus $35L$) are different comparisons. Search cost is
separate from production cost. No time-to-accuracy is assigned when a
frozen physical-accuracy gate fails.
'''
            (HERE/'APPENDIX_RESPONSE_COST.tex').write_text(app,encoding='utf-8');task.advance()
    jwrite(DATA/'report_lifecycle.json',dict(source_sha256=sha(__file__),relay_connected=connected,relay_flush_ok=reporter.flush_ok))


if __name__=='__main__':main()

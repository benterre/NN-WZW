"""Render the sharing-study Markdown report from retained complex arrays."""
import csv
import json
from pathlib import Path
import shutil
import numpy as np
import sharing_study as s

def generate():
    output=s.OUT
    protocol=json.loads((output/'protocol.json').read_text())
    validations={r:json.loads((output/(r+'_validation.json')).read_text()) for r in s.REGULATORS}
    selected=[dict(regulator=r,**v) for r,d in validations.items() for v in d['selected']]
    matched=[dict(regulator=r,**v) for r,d in validations.items() for v in d['matched']]
    aux=[dict(regulator=r,**v) for r,d in validations.items() for v in d['auxiliary']]
    three={r:json.loads((output/(r+'_three_checks.json')).read_text()) for r in s.REGULATORS}
    continuum=json.loads((output/'continuum_checks.json').read_text())['records']
    def csvwrite(name,rows):
        with (output/name).open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    csvwrite('selected_all.csv',selected);csvwrite('matched_all.csv',matched);csvwrite('auxiliary_all.csv',aux)
    csvwrite('three_all.csv',[dict(regulator=r,**v) for r,d in three.items() for v in d['records']])
    prediction_arrays={};counts=[]
    for regulator,d in validations.items():
        with np.load(output/(regulator+'_selected_predictions.npz')) as bank:
            positions=bank['positions'];prediction_arrays[regulator+'_positions']=positions
            for row in d['selected']:
                side,law,width,ci=(row[k] for k in ('side','law','L','configuration_index'))
                for name in (n for n in s.PATTERNS if len(s.PATTERNS[n])==2):
                    coefficients=bank[f'{side}_{name}_{law}_coefficients'][:,ci]
                    prediction_arrays[f'{regulator}_{side}_{law}_L{width}_{name}']=np.polynomial.polynomial.polyval(1/width,coefficients)
            for name in (n for n in s.PATTERNS if len(s.PATTERNS[n])==2):prediction_arrays[regulator+'_'+name+'_reference']=bank[name+'_reference']
        with np.load(output/(regulator+'_three_predictions.npz')) as bank:
            configs=bank['configs'];prediction_arrays[regulator+'_three_positions']=bank['positions']
            for row in d['selected']:
                ci=np.where((configs[:,0]==row['alpha'])&(configs[:,1]==row['epsilon_B']))[0].item()
                for name in ('TTT','J1J2J3'):
                    key=f"{row['side']}_{name}_{row['law']}"
                    prediction_arrays[f"{regulator}_{row['side']}_{row['law']}_L{row['L']}_{name}"]=np.polynomial.polynomial.polyval(1/row['L'],bank[key][:,ci])
            for name in ('TTT','J1J2J3'):prediction_arrays[regulator+'_'+name+'_reference']=bank[name+'_reference']
    np.savez_compressed(output/'per_position_selected_values.npz',**prediction_arrays)
    for side in ('W','C'):
        for law in s.laws(side):
            record=s.load(s.graph_path(side,'TT',law));graph=record['graph']
            radial=[node[1] for node in graph.nodes if node[0]=='radial' and node[1][0]!='sqrt']
            counts.append(dict(side=side,law=law.id,independent_real_per_neuron=law.counts(*((1,1) if side=='W' else (5,15)))['total'],
                original_radial_variables_per_neuron=law.counts(*((1,1) if side=='W' else (5,15)))['radii'],
                graph_nodes=len(graph.nodes),distinct_radial_integrals=len(set(radial)),
                inverse_width_degree=len(graph.outputs)-1,
                raw_elementary_fields_per_neuron=3 if side=='W' else 35,
                distinct_frequency_wave_arguments=law.counts(*((1,1) if side=='W' else (5,15)))['radii']))
    s.jwrite(output/'integration_and_feature_counts.json',dict(records=counts,
        scope='Reachable symbols of the exact TT graph; one symbol is a one-dimensional radial integral. No timings or equal-runtime claim. Counting raw fields differs from counting reusable phase arguments.'))
    compact=[r for r in selected if r['regulator']=='R3' and r['L']==4096]
    table=['| Model | F / delta / a | Class | real / neuron | alpha | epsilon_B | TT selection | TT validation |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in compact:
        flags=(r['law'][0]+' / – / –') if r['side']=='W' else ' / '.join(r['law'])
        count=s.BYID[r['law']].counts(*((1,1) if r['side']=='W' else (5,15)))['total']
        table.append(f"| {r['side']} | {flags} | {r['category']} | {count} | {r['alpha']:.6f} | {r['epsilon_B']:.6f} | {r['selection_error_order40']:.6f} | {r['validation_error']:.6f} |")
    table.append('| C | S / S / S | C | 34 | – | – | excluded: rank loss | – |')
    best=[]
    for regulator in s.REGULATORS:
        for width in s.WIDTHS[regulator]:
            choices=[r for r in selected if r['regulator']==regulator and r['side']=='C' and r['L']==width]
            row=min(choices,key=lambda x:x['selection_error_order40'])
            best.append(f"| {regulator} | {width} | {row['law']} | {row['selection_error_order40']:.6f} | {row['validation_error']:.6f} |")
    matched_table=[]
    for side in ('W','C'):
        for law in s.laws(side):
            values=[next(r for r in matched if r['regulator']=='R3' and r['side']==side and r['law']==law.id and r['L']==4096 and r['alpha']==a)['selection_error'] for a in (0,.5,1)]
            matched_table.append(f"| {side} | {law.id if side=='C' else law.id[0]+'––'} | "+' | '.join(f'{v:.6g}' for v in values)+' |')
    auxiliary_table=[]
    for side,law in (('W','SSI'),('W','III'),('C','SSI'),('C','SIS'),('C','III')):
        values=[next(r for r in aux if r['regulator']=='R3' and r['side']==side and r['law']==law and r['L']==4096 and r['name']==n)['validation_scaled_rms'] for n in ('J1J1','J3J3','TJ3')]
        values += [next(r for r in three['R3']['records'] if r['side']==side and r['law']==law and r['L']==4096 and r['name']==n)['scaled_rms'] for n in ('TTT','J1J2J3')]
        auxiliary_table.append(f"| {side} | {law if side=='C' else law[0]+'––'} | "+' | '.join(f'{v:.6g}' for v in values)+' |')
    limits=[]
    for eps in (.08,.02,.005,.001):
        for law in ('SSI','ISS','SSS'):
            records=[r for r in continuum if r['side']=='C' and r['law']==law and r['epsilon_B']==eps and r['alpha']==0.]
            errors=np.max([r['scaled_error'] for r in records],axis=0)
            limits.append(f"| {eps:g} | {law} | "+' | '.join(f'{errors[i]:.5g}' for i in (0,1,3,6,7))+' |')
    maximum_sensitivity=max(r['sensitivity_selection'] for r in selected)
    baseline=next(r for r in compact if r['side']=='C' and r['law']=='SSI')
    alternative=next(r for r in compact if r['side']=='C' and r['law']=='SIS')
    phase=json.loads((output/'phase_and_independent_checks.json').read_text())
    max_phase=max(r['relative_difference'] for r in phase['phase_correction'])
    max_ind=max(r['scaled_change'] for r in phase['independent_readout_quadrature'])
    s.jwrite(output/'verification_summary.json',dict(max_selected_TT_quadrature_change=maximum_sensitivity,
        max_parent_phase_relative_difference=max_phase,max_baseline_independent_scaled_change=max_ind,
        max_continuum_endpoint_change=max(max(r['scaled_endpoint_change']) for r in continuum),
        max_continuum_order_change=max(max(r['scaled_quadrature_change']) for r in continuum)))
    report=rf'''# Parameter sharing for finite-width NN-WZW readouts

This is a new Appendix B study of W = direct SU(2)_3 and C = SU(6)_1/SU(3)_2, with the existing fixed currents, affine derivative corrections, and same-parent subtraction. S and I mean shared and independent; delta is the additive scalar phase. At fixed regulator, all independent-amplitude laws and both independent-phase/common-amplitude laws have the manuscript's complete elementary covariance (A). Common amplitudes with independent frequencies and a common phase have a different regulated covariance but the same ordered continuum current/stress sector on the declared alpha interval (B). Sharing all three scalar families collapses C's five scalar outputs to one direction and fails (C). W has only two distinct laws.

The manuscript convention SSI reduces C from 80 to 38 independent real variables per neuron, and W from 8 to 6. It minimizes frequency and phase variables while retaining independent scalar amplitudes. It is not the unique economical valid law: SIS exchanges four amplitude variables for four phases and also uses 38. No valid common-amplitude law uses fewer. Counts multiply by L.

Accuracy depends on the setting and observable. With R3 at the saved epsilon_B and alpha=.5, C's baseline TT selection RMS at L=4096 is 368.674, compared with 306.043 for III; SIS gives 368.681. Joint selection changes that ordering: SIS gives the smallest C TT error found at L=4096 and improves its reserved-pair TT error, while IIS wins at L=64,256,1024. R1 and R2 favor IIS at both checked widths, including 4096. W's frequency choices tie exactly in TT. SIS also improves C's scaled TTT error, 4.18 to 2.18, but worsens JJJ, .374 to .667. The optimized errors remain substantial; TT selection is not a general observable optimum.

The compact table uses R3 and L=4096. Every law selects its own parameters from alpha in [-1.5,1.5], epsilon_B in [0.0001,0.2]; the original 64 pairs select and the untouched reserved 16 validate. The complex fourth power is retained. These are best values found by the declared search, not certified global optima.

{chr(10).join(table)}

## Covariance mechanism and scope

Write $I_{{\alpha}}=\int R(p)p^{{2\alpha-1}}dp$ and $M_{{\alpha}}(z)=\int R(p)p^{{\alpha-1}}J_0(2p|z|)dp$, with both saved annulus endpoints. For different scalar species the mixed undifferentiated kernel is zero if amplitudes or phases are independent. With common amplitudes, frequencies and phases it equals the diagonal scalar kernel; the scalar outputs themselves are identical. With common amplitudes and phases but independent frequencies it is

```math
K_{{AB}}(z,w)=2 M_{{\alpha}}(z)M_{{\alpha}}(w)/I_{{\alpha}},\qquad A\ne B.
```

All differentiated kernels follow by differentiating both factors. In particular $\langle\partial\phi^A\partial\phi^B\rangle=2M'_\alpha(z)M'_\alpha(w)/I_\alpha$. In the compiler variable $s=-i\partial\phi$ this has the opposite sign. It is not a Kronecker-delta contraction, and odd counts in an individual scalar species survive the common-amplitude Gaussian integral.

For R3 after annulus removal, $I_\alpha=2K_{{2\alpha}}(2\epsilon_B)$ diverges as epsilon_B tends to zero. For generic nonzero insertion positions, differentiated M has a finite Abel limit throughout [-1.5,1.5]; consequently the mixed gradient/gradient kernels vanish. Thus the regulated Gaussian limit of ISS depends on alpha, while its required ordered continuum limit does not. At alpha=0 convergence is logarithmic. Undifferentiated scalar constants and additive one-insertion terms are a separate infrared zero-mode issue; independence of full undifferentiated scalar fields is not claimed.

The diagonal differentiated scalar kernel, beta-gamma and reversed ghost kernels are unchanged. Ghost cross-pair, beta-beta, gamma-gamma, and scalar-gradient/ghost covariances vanish. Full joint matrices, including first further holomorphic derivatives and coincident values, are saved. ISS has nonzero coincident mixed scalar contractions at fixed regulator. The prescribed full-ensemble elementary Wick ordering subtracts them; it does not discard the fluctuating same-insertion conditional contractions. The fixed affine coefficients and parent subtraction are retained.

The Gaussian limit follows from the multivariate finite-regulator central limit theorem and the fixed polynomial readouts, after the normal-order subtraction. The numerical paths test TT, all three diagonal JJ, TJ3, J1J2, J1J2J3 and TTT at two generic configurations. They use L=infinity analytically; at each epsilon compare (p_minus=epsilon/100,p_plus=60/epsilon) with (epsilon/200,80/epsilon), and orders 24/40, before decreasing epsilon. They do not shrink epsilon at fixed p_plus=1000. The negative control SSS remains far from the target. No full primary-field, screening or nonchiral WZW construction follows.

| epsilon_B | C law, alpha=0 | TT | J1J1 | J3J3 | J1J2J3 | TTT |
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(limits)}

Entries use the maximum over the two saved configurations of the existing engineering-scaled absolute error divided by sqrt(2); different observables are not combined. The complete alpha/endpoints/order records and complex values are in continuum_checks.json and continuum_values.npz. Category A covariance equality is an exact identity, rather than an inference from these few positions. The category B limit is analytically established under the stated position/alpha assumptions and numerically supported, with its slow alpha=0 convergence visible.

## Finite-width calculation and selection

The existing exact rational current circuits, Gaussian elimination, pair-index partitions, finite-endpoint radial quadrature and inverse-width polynomials are reused. Scalar phase, frequency and amplitude controls are separate. Common scalar amplitudes are integrated as one Gaussian family; scalar normalization radicals remain explicit. Phase charges are constrained in the selected additive-phase pools and angular integrals in the selected frequency pools. Beta and gamma in one pair always keep their original coupled b,c amplitudes and frequency. Different neuron indices remain independent. Exact exchangeable-pool relabelling reduces the three-point storage without deleting any terms.

All repeated-neuron terms are retained. The original primary and validation coordinates are loaded from surviving protocol JSON, checked against the archived byte hashes, and saved with their original identities in positions.npz. No point regeneration or separation cut occurs. Three separated three-point configurations are explicitly saved before evaluation. All new results live in sharing-choices-20261031-v1; prior campaigns and the manuscript are preserved.

The common initial grid has 13 alpha nodes and 13 positive logarithmic epsilon nodes, plus the matched manuscript epsilon and the zero boundary. Three pooled local 5-by-5 refinements resolve alpha to 0.00390625 and log(epsilon) to about 0.00990; candidates are evaluated for every law and all selected widths. Boundary minima and numerical ties are recorded. Selected settings are checked at quadrature orders 24 and 40, and frozen files are hash-checked before and after validation. No auxiliary observable is retuned. The zero-epsilon boundary is a finite-annulus check and is not a continuum test.

At matched R3 epsilon_B=0.019802957858766932 and L=4096, the TT selection errors are:

| Model | law | alpha=0 | alpha=.5 | alpha=1 |
|---|---|---:|---:|---:|
{chr(10).join(matched_table)}

| Regulator | L | smallest C TT law found | TT selection | TT validation |
|---|---:|---|---:|---:|
{chr(10).join(best)}

The maximum selected TT dimensionless order-24/order-40 change is {maximum_sensitivity:.3g}. This is empirical integration sensitivity, not a rigorous bound. Search resolution is separate from quadrature sensitivity. Selected, matched and all auxiliary errors are in selected_all.csv, matched_all.csv, auxiliary_all.csv and three_all.csv. The full per-position predictions/references and coefficient banks are retained. Exact W TT equality does not make its two frequency laws identical for other observables. The competing coarse basins and their pooled local refinements are recorded in search_basin_audit.json. zero_boundary_checks.json separately refines alpha at epsilon=0 with orders 24/40; the best zero-boundary error exceeds 1.9 million, so it does not compete with any selected minimum.

At the frozen R3,L=4096 TT-selected settings, the auxiliary errors are:

| Model | law | J1J1 validation | J3J3 validation | TJ3 validation | TTT, 3 configurations | J1J2J3, 3 configurations |
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(auxiliary_table)}

Every column uses its own existing complex coordinate rescaling and is reported separately; zero continuum references are never used as divisors. SIS's TT/TTT improvement is therefore accompanied by a current trade-off. Off-diagonal J1J2 is also checked: at these settings C's scaled validation error is .87227 for SSI, .625094 for SIS and .00450228 for III. J1J3 and J2J3 remain exact zeros in these readouts. The different W three-point errors explicitly distinguish its TT-tied frequency laws.

For C at R3,L=4096 the baseline Gaussian continuum-bias RMS at its selected regulator is {baseline['gaussian_bias_selection']:.6g}, and its finite-width departure from that Gaussian mean is {baseline['finite_width_departure_selection']:.6g}; the total error is {baseline['selection_error_order40']:.6g}. For SIS these are {alternative['gaussian_bias_selection']:.6g}, {alternative['finite_width_departure_selection']:.6g}, and {alternative['selection_error_order40']:.6g}. These norms do not add: the complex contributions can cancel. A lower total error is therefore not evidence of a uniformly smaller finite-width correction.

The old scalar-phase TT identity was translated and checked on the direct SU(6)_1 parent quadratic stress, with s=5:

```math
\Delta\langle TT\rangle=\frac{{s(s-1)I_\alpha}}{{2L}}e^{{-4i\arg(z-w)}}
\int R(p)p^{{3-2\alpha}}J_4(4p|z-w|)\,dp.
```

Its maximum checked relative discrepancy (scaled by max(1,|prediction|)) is {max_phase:.3g}. It is not substituted for the complete C stress correction. Baseline TT, J3J3, J1J2J3 and TTT also agree with the retained independent quadrature implementation at three finite-annulus settings; the maximum engineering-scaled discrepancy is {max_ind:.3g}. Literal angular/phase feature integration and explicit L=1,2 neuron assignments test all eight scalar laws, including common amplitudes. These deterministic checks have no statistical sampling uncertainty; no raw-network sampling campaign is used.

## Independent variables and integration work

Per neuron the five counts (radii, angles, additive phases, scalar Gaussians, ghost Gaussians) are SSI=(1,1,1,5,30), SII=(1,1,5,5,30), ISI=(20,20,1,5,30), III=(20,20,5,5,30), SIS=(1,1,5,1,30), ISS=(20,20,1,1,30), IIS=(20,20,5,1,30), SSS=(1,1,1,1,30) for C. The corresponding totals are 38,42,76,80,38,72,76,34. For W they are (1,1,1,1,2)=6 and (2,2,1,1,2)=8. All totals equal 2 n_F+n_delta+n_a+2g and multiply by L.

Analytic integration removes the Gaussian, scalar-phase and angular variables, leaving n_F radial variables per original neuron in that bookkeeping. The implemented finite-law reduction goes further: neuron partitions and frequency-pool factorization leave products of one-dimensional radial integrals for the active pools of each block. They do not numerically integrate an n_random*L dimensional array. Graph node and radial-symbol counts are saved in integration_and_feature_counts.json. Independent pools can factorize and simplify a graph despite their larger original parameter count. The 3 W and 35 C elementary field outputs per neuron are separate from the number of reusable frequency/phase feature evaluations. No proportional runtime saving is inferred and no runtime ranking is claimed.

parameter_budget_comparison.json compares SSI and III at exactly equal original real-variable budgets, using L=(320,152) and (4000,1900), fixed alpha=0,.5,1 and the saved R3 epsilon. At alpha=.5 and budget 152000, the larger-width baseline has TT selection/validation errors 377.316/76.9065, versus 660.006/133.891 for III. This is parameter-count matching, not equal runtime. The exact retained width polynomials supply those predictions without another sampling campaign or retuning. C's SSI and III TT graphs have respectively 86 and 30 radial symbols, despite the opposite ordering of original parameter counts.

## Reproduction and verification

From this workspace, use the project environment:

```powershell
.venv/Scripts/python.exe sharing_study.py all --workers 4
```

Individual stages and offline verification:

```powershell
.venv/Scripts/python.exe -m pytest -q test_sharing_study.py
.venv/Scripts/python.exe sharing_study.py search --regulators R3 R1 R2 --workers 4
.venv/Scripts/python.exe sharing_study.py validate --regulators R3 R1 R2 --workers 4
.venv/Scripts/python.exe sharing_study.py three --regulators R3 R1 R2 --workers 3
.venv/Scripts/python.exe sharing_study.py continuum
.venv/Scripts/python.exe sharing_study.py elementary
.venv/Scripts/python.exe sharing_study.py checks
.venv/Scripts/python.exe sharing_study.py boundary --workers 4
.venv/Scripts/python.exe sharing_study.py report
```

Completed position batches are reused only when their configuration, positions, integration order, compiler and numerical-execution fingerprints agree. Numerical definitions, NumPy/SciPy versions, native arithmetic sources and the sharing reduction are now fingerprinted. Earlier unfingerprinted position batches remain archived; a future rerun conservatively recomputes them. Byte-identical three-point graph source bindings are recorded in cache_source_bindings.json. Frozen physical readout changes require a new output directory. Conditional and graph records remain available; protocol_versions preserves successive source-hash records. source_snapshot and the final file manifest identify the delivered code and arrays. The selected-parameter files are preserved and hashed. PROTOCOL_CORRECTION.json records an initial optimizer-label correction: no Nelder–Mead run occurred; the executed algorithm was the pooled local-grid method above. No selected parameter or held-out prediction was changed by this metadata repair. The source uses CPU only and imports no benchmark into the forward estimator; continuum references enter separately in the declared comparisons.

'''
    (s.ROOT/'SHARING_CHOICES_RESULTS.md').write_text(report,encoding='utf-8')
    (output/'SHARING_CHOICES_RESULTS.md').write_text(report,encoding='utf-8')
    snapshot=output/'source_snapshot';snapshot.mkdir(exist_ok=True)
    for name in ('sharing_study.py','sharing_checks.py','sharing_report.py','sharing_label_reduction.py','test_sharing_study.py'):
        shutil.copy2(s.ROOT/name,snapshot/name)
    files=[p for p in output.rglob('*') if p.is_file() and p.name!='manifest.json']
    s.jwrite(output/'manifest.json',dict(files=[dict(path=str(p.relative_to(output)),bytes=p.stat().st_size,sha256=s.sha(p)) for p in files],
        scope='All new raw arrays, search grids, predictions, references, sharing definitions, compiled readouts and sensitivity checks retained. No Appendix B edit.'))

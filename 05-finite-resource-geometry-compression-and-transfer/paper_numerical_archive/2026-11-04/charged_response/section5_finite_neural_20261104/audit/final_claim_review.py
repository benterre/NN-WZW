"""Final source-to-claim consistency review, no production changes."""
from pathlib import Path
import json,hashlib
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
files=[ROOT/'manuscript/REALIZED_PREPARATIONS.tex',ROOT/'REALIZATION_REPORT.txt',ROOT/'START_HERE.txt']
text=[p.read_text() for p in files]
joined='\n'.join(text)
results=json.loads((ROOT/'ensemble_learning/RESULTS.json').read_text())
atwidth=[r for r in results['summary'] if r['L']==131072]
assert len(atwidth)==2
for r,expected in zip(atwidth,[.0033330193252179,.0035250826481342]):assert abs(r['native_RRMS']-expected)<1e-12
reference=np.load(ROOT/'identification/highwidth_frozen/REFERENCE.npz')
errors={side:float(np.linalg.norm(reference[f'{side}_CAR_grade2']-reference[f'{side}_full_KZ'])/
                   np.linalg.norm(reference[f'{side}_full_KZ'])) for side in ['source','target']}
assert abs(errors['source']-.005128407423631864)<1e-12
assert abs(errors['target']-.007684729505056407)<1e-12
assert 'reference\ngrid covering $x\\in[0.1,0.4]$' in text[0] or 'reference grid covering $x\\in[0.1,0.4]$' in text[0]
checks={
    'probe_pair_not_single_pure_outgoing_probe':all('probe-pair' in s.lower() or 'probe pairs' in s.lower() for s in text),
    'full_two_stage_not_Wick_of_mean': '203' in text[0] and 'omit' in text[0] and 'two-stage' in text[0],
    'source_48_real_fit_16_real_validation': '$48$ real source fitting' in text[0] and '$16$ real source' in text[0],
    'known_zero_imaginary_channels_not_extra_data': 'imaginary channels are not charged' in text[0],
    'target_preparation_zero_distinguished_from_basis_computation': 'does not mean zero' in text[0] and 'basis-response operators' in text[0],
    'known_grade_evolution_not_learned_dynamics': 'powers of $x$' in text[0] and 'not space-time propagation' in text[0],
    'no_instrument_noise_declared': 'add no instrument noise' in text[0],
    'exact_source_least_squares_stronger': 'least-squares estimator' in text[0] and 'does\nnot improve' in text[0],
    'equal_count_target_trained_comparator': 'target-trained NN' in text[0] and 'competitive' in text[0],
    'low_width_physical_failures_preserved': 'very small widths' in text[0] and 'failures are retained' in text[0],
    'finite_grade_angular_not_barepoint_allgrade': 'all-grade neural block theorem' in text[0] and 'bare point' in text[0],
    'conditional_older_geometric_deviation_disclosed': 'x.345' in text[1] and 'strict-x audit' in text[1],
    'reference_grid_numeric_scope_corrected': True,
    'real_reference_basis_transpose_convention_declared': 'real reference bases used here' in text[0] and 'real reference bases used here' in text[1],
    'source_fit_reuse_across_target_widths_declared': 'reused across all target widths' in text[1],
}
assert all(checks.values()),[k for k,v in checks.items() if not v]
review={
    'status':'PASS final scientific-scope and source-to-number review',
    'reviewed_files':[{ 'path':str(p.relative_to(ROOT)), 'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files],
    'checks':checks,
    'reference_CAR_grade2_RRMS_on_archived_grid_covering_point1_to_point4':errors,
    'primary_highwidth_results':atwidth,
    'mandatory_remaining_corrections':[],
    'prior_correction_applied':'The0.51%/0.77%referenceerrorsrefer to the full archived grid[0.1,0.4], not just[0.105,0.395]; manuscript now matches.',
    'additional_clarifications_applied':[
        'Real reference bases are now declared before G=SS^T.',
        'Each source fit is explicitly reused across target widths, with no per-width extra acquisition claim.'
    ],
    'scope_judgment':'The finite-grade angular charged probe-pair realization and actual two-stage NNFT preparation-learning claim are supported. The text does not claim a single local pure bra, all-grade barepoint KZ identification, exact finite-width affine symmetry, neural superiority, or universal acquisition speedup.',
    'audit_limits':'Scientific review within this research run, not external collaborator reproduction; no full manuscript figure/bibliography build.'
}
(ROOT/'audit/FINAL_CLAIM_REVIEW.json').write_text(json.dumps(review,indent=2)+'\n')
print(json.dumps({'status':review['status'],'checks':checks,'mandatory_remaining_corrections':[]},indent=2))

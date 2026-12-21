"""Package-relative crown replay without fitting or historical workspace reads.

Run in a fresh copy. The prior finite-neural release is an unchanged sibling.
Rebuilds actual primary finite-L moments, physical determinant fixtures, public
KZ references, selected-state predictions and patch composition. Historical
path strings in preserved generators are not treated as runtime dependencies.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent/'section5_finite_neural_20261104'
sys.dont_write_bytecode = True


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def manifest(folder, *, optional=False):
    path = folder/'SHA256SUMS'
    if optional and not path.exists():
        return {'status': 'PROVISIONAL: manifest not frozen'}
    entries = {}
    for line in path.read_text().splitlines():
        expected, name = line.split('  ', 1)
        target = (folder/name).resolve()
        assert target.is_relative_to(folder.resolve()), name
        assert name not in entries and target.is_file(), name
        assert sha(target) == expected, str(target)
        entries[name] = expected
    return {'status': 'PASS', 'files': len(entries), 'manifest_sha256': sha(path)}


def provenance(old_verifier):
    previous = old_verifier.check_input_provenance()
    spec = json.loads((ROOT/'audit/source_dependencies/SOURCE_PROVENANCE.json').read_text())
    for item in spec['files']:
        assert sha(ROOT.parent/item['local']) == item['sha256']
    return {'status': 'PASS', 'prior_inputs': previous,
            'unchanged_physical_setup_sources': len(spec['files']),
            'runtime_paths': 'Packaged local paths.py and sibling vendor; original source paths are provenance only'}


def final_claim_review(optional=False):
    path = ROOT/'audit/FINAL_CLAIM_REVIEW.json'
    if optional and not path.exists():
        return {'status': 'PROVISIONAL: final scientific claim review pending'}
    spec = json.loads(path.read_text())
    assert spec['status'].startswith('PASS') and not spec['mandatory_corrections']
    for relative, expected in spec['reviewed_sha256'].items():
        target = (ROOT/relative).resolve()
        assert target.is_relative_to(ROOT.resolve())
        assert sha(target) == expected, ('final claim review hash drift', relative)
    integrity = json.loads((ROOT/'PRIOR_RELEASE_INTEGRITY.json').read_text())
    assert integrity['status'] == 'PASS'
    assert integrity['previous_finite_neural_files'] == 536
    assert 'All 8873 release hashes match (read-only).' == integrity['original_upgrade_verifier_stdout']
    return {'status': 'PASS current final scientific claim-review hashes and included prior-integrity record',
            'review_sha256': sha(path), 'reviewed_files': len(spec['reviewed_sha256']),
            'mandatory_corrections': 0, 'scientific_checks': len(spec['checks']),
            'candidate_sha256': sha(ROOT/'manuscript/CANONICAL_CROWN_CANDIDATE.tex'),
            'prior_integrity_record_sha256': sha(ROOT/'PRIOR_RELEASE_INTEGRITY.json'),
            'previous_536_files': 'Rehashed in this fresh portable replay',
            'original_8873_files': 'Included record of prior read-only source audit; full original upgrade tree is not bundled or freshly rebuilt'}


def public_kz(old_verifier):
    sys.path.insert(0, str(OLD/'inputs/vendor'))
    from nnwzw.blocks import kz, transport
    a = kz.kz_system([kz.su2_generators(1)]*2+[kz.su2_generators(2)]*2,
                     [2, 2, 3, 3], 5)
    b = kz.kz_system([kz.su3_generators(False)]*2+[kz.su3_generators(True)]*2,
                     [3, 3, 3, 3], 5)
    z = np.load(ROOT/'continuum/GRADE3_RESPONSES.npz')
    pairing = transport.solve_pairing(a, b)['P']
    if np.vdot(z['P'], pairing).real < 0:
        pairing = -pairing
    assert abs(pairing-z['P']).max() < 1e-10
    assert abs(.2**(1/6)*.8**(1/3)*pairing-z['P0']).max() < 1e-10
    systems = {'su2_3': a, 'su3_2': b}
    errors = {}
    for side, system in systems.items():
        actual = old_verifier.transports(system, z['x'])
        error = float(abs(actual-z[side+'_KZ']).max())
        assert error < 1e-10
        errors[side] = error
    pure = np.load(ROOT/'pure_probe/mean_frozen/PURE_ENSEMBLE_DESIGNS.npz')
    means = json.loads((ROOT/'pure_probe/mean_frozen/RESULTS.json').read_text())
    pure_error = 0.
    for item in means['metadata']:
        direction = item['direction']
        source, target = ('su2_3', 'su3_2') if direction == 'A_to_B' else ('su3_2', 'su2_3')
        source_u = old_verifier.transports(systems[source], pure['x'])
        target_u = old_verifier.transports(systems[target], pure['x'])
        source_h = np.einsum('nij,j->ni', source_u, np.array(item['source_v']))
        target_h = np.einsum('i,nij,jk->nk', np.array(item['target_w']), target_u,
                             np.linalg.inv(pure[direction+'_P0']))
        for role, expected in [('source', source_h), ('target', target_h)]:
            error = float(abs(expected-pure[f'{direction}_{role}_KZ_design']).max())
            assert error < 1e-10
            pure_error = max(pure_error, error)
    return {'status': 'PASS rebuilt generators, residues, pairing and independent DOP853 transports',
            'crown_transport_max_error': errors,
            'pure_KZ_design_max_error': pure_error,
            'original_finite_neural_references': old_verifier.check_public_kz()}, systems


def determinant_fixtures():
    extractor = module('_crown_determinant_fixtures', ROOT/'audit/extract_grade_polynomials.py')
    records = []
    for D in [3, 4]:
        spec = json.loads((ROOT/f'audit/GRADE{D}_POLYNOMIAL_EXTRACTION.json').read_text())
        variables = tuple(tuple(p) for p in spec['variables'])
        poly = np.load(ROOT/f'audit/GRADE{D}_MODE_POLYNOMIALS.npz')
        rng = np.random.default_rng(20261104+D)
        gamma = np.zeros((D+1, D+1), complex)
        for i, j in variables:
            gamma[i, j] = rng.normal()+1j*rng.normal()
        for side in ['su2_3', 'su3_2']:
            cap = np.load(ROOT/f'audit/{side}_grade{D}_physical_capability.npz')
            sectors = json.loads(str(cap['sectors_json']))
            assert all(len(p)-len(h) == 2 for h, p, *_ in sectors)
            groups = extractor.groups_of(sectors)
            largest = 0.
            for ci in range(2):
                for n in range(D+1):
                    ex = poly[f'{side}_c{ci}_n{n}_exponents']
                    co = poly[f'{side}_c{ci}_n{n}_coefficients']
                    assert all(sum(e*(j-i) for e, (i, j) in zip(row, variables)) == 0 for row in ex)
                    for g in [np.eye(D+1), gamma]:
                        values = np.array([g[i, j] for i, j in variables])
                        actual = np.prod(values[None, :]**ex, axis=1)@co
                        direct = extractor.direct_coeff(cap, sectors, groups, g, ci, n)
                        error = float(abs(actual-direct).max()/max(1., float(abs(direct).max())))
                        largest = max(largest, error)
                        assert error < 1e-10, (D, side, ci, n, error)
            records.append({'grade': D, 'side': side, 'charge': 2,
                            'fixture_matrices': ['identity', f'new complex equal-parity matrix seed {20261104+D}'],
                            'largest_scaled_determinant_error': largest})
    return {'status': 'PASS actual packaged charged Fock arrays versus polynomial coefficients',
            'records': records, 'polynomial_interpolation': False}


def primary_moments(old_verifier, systems):
    sys.path.insert(0, str(ROOT/'continuum'))
    engine = module('_crown_primary_moment_replay', ROOT/'continuum/grade4_precision_cell.py')
    meta = json.loads((ROOT/'audit/GRADE4_POLYNOMIAL_EXTRACTION.json').read_text())
    variables = tuple(tuple(p) for p in meta['variables'])
    frozen = json.loads((ROOT/'continuum/GRADE4_PROTOCOL.json').read_text())
    poly = np.load(ROOT/'audit/GRADE4_MODE_POLYNOMIALS.npz')
    provider = engine.MultisetMoments(variables, epsilon=frozen['epsilon'],
                                    lower=frozen['lower'], upper=frozen['upper'],
                                    R=frozen['R'], S=frozen['S'], order=20)
    co = engine.coefficients(poly, moments=provider, L=frozen['L'])
    car = engine.coefficients(poly, means=np.array([float(i == j) for i, j in variables]))
    saved = np.load(ROOT/'continuum/GRADE4_RESPONSES.npz')
    d3 = np.load(ROOT/'continuum/GRADE3_RESPONSES.npz')
    spec = json.loads((ROOT/'continuum/GRADE4_RESULTS.json').read_text())
    indexed = {(r['side'], r['depth']): r for r in spec['rows']}
    maximum = metrics = 0.
    for side in ['su2_3', 'su3_2']:
        exact = old_verifier.transports(systems[side], saved['x'])
        for D in [2, 3, 4]:
            norm = np.linalg.inv(engine.response(poly, side, car[side], [.2], D)[0])
            actual = engine.response(poly, side, co[side], saved['x'], D)@norm
            canonical = engine.response(poly, side, car[side], saved['x'], D)@norm
            error = float(abs(actual-saved[f'{side}_D{D}_response']).max())
            maximum = max(maximum, error)
            assert error < 1e-10
            assert abs(canonical-saved[f'{side}_D{D}_CAR']).max() < 1e-11
            if D == 3:
                error = float(abs(actual-d3[f'eps0.001_L{frozen["L"]}_{side}']).max())
                maximum = max(maximum, error)
                assert error < 1e-10
            observed = {'total_RRMS': float(np.linalg.norm(actual-exact)/np.linalg.norm(exact)),
                        'max_node_relative': max(float(np.linalg.norm(u-v)/np.linalg.norm(v))
                                                 for u, v in zip(actual, exact)),
                        'grade_RRMS': float(np.linalg.norm(canonical-exact)/np.linalg.norm(exact))}
            for key, value in observed.items():
                delta = abs(value-indexed[side, D][key])
                metrics = max(metrics, delta)
                assert delta < 1e-10, (side, D, key, delta)
    return {'status': 'PASS exact original-law finite-L multiset replay at primary epsilon=.001,L=2^21',
            'replay_quadrature_order': 20, 'original_refinement_orders': [16, 24],
            'grades': [2, 3, 4], 'maximum_response_error': maximum,
            'maximum_public_KZ_metric_error': metrics,
            'one_feature_moments_rebuilt': len(provider.cache),
            'no_mean_covariance_substitution': True}


def fock_rebuild():
    extractor = sys.modules['_crown_determinant_fixtures']
    records = []
    with tempfile.TemporaryDirectory(prefix='crown_fock_replay_') as temp:
        target = Path(temp)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        process = subprocess.run([sys.executable, str(ROOT/'audit/build_physical_portable.py'),
                                  '3', '--output', str(target)], env=env,
                                 cwd=ROOT, capture_output=True, text=True)
        assert process.returncode == 0, process.stdout+process.stderr
        for side in ['su2_3', 'su3_2']:
            rebuilt = np.load(target/f'{side}_grade3_physical_capability.npz')
            saved = np.load(ROOT/f'audit/{side}_grade3_physical_capability.npz')
            sectors = json.loads(str(rebuilt['sectors_json']))
            groups = extractor.groups_of(sectors)
            rng = np.random.default_rng(481104)
            gamma = np.zeros((4, 4), complex)
            for i in range(4):
                for j in range(4):
                    if (i-j) % 2 == 0:
                        gamma[i, j] = rng.normal()+1j*rng.normal()
            maximum = 0.
            for ci in range(2):
                for n in range(4):
                    maximum = max(maximum, float(abs(rebuilt[f'c{ci}_n{n}_CAR_coefficient']
                                                     -saved[f'c{ci}_n{n}_CAR_coefficient']).max()))
                    a = extractor.direct_coeff(rebuilt, sectors, groups, gamma, ci, n)
                    b = extractor.direct_coeff(saved, sectors, groups, gamma, ci, n)
                    maximum = max(maximum, float(abs(a-b).max()/max(1., float(abs(b).max()))))
            assert maximum < 1e-10
            records.append({'side': side, 'largest_invariant_rebuild_error': maximum})
    return {'status': 'PASS portable original CAR/PBW/Gram/null/Riesz builder at grade 3',
            'records': records,
            'scope': 'Grade-3 actual physical states rebuilt; grade-4 packaged physical arrays separately checked by determinant fixtures. Entire historical campaign is not rebuilt.',
            'gauge': 'Compare invariant contractions; harmless paired SVD sign flips are not errors'}


def grade4_learning():
    saved = np.load(ROOT/'continuum/GRADE4_RESPONSES.npz')
    report = json.loads((ROOT/'learning/GRADE4_NO_REFIT_RESULTS.json').read_text())
    index = {(r['direction'], r['family']): r for r in report['rows']}
    errors = []
    for file in sorted((ROOT/'learning').glob('PRIMARY_*.npz')):
        direction = 'B_to_A' if 'B_to_A' in file.name else 'A_to_B'
        family = int(file.stem.split('family')[1])
        data = np.load(file)
        prior = np.load(OLD/'ensemble_learning'/direction/f'family{family}'/'source_data.npz')
        side = 'su2_3' if direction == 'B_to_A' else 'su3_2'
        keep = [int(np.flatnonzero(np.isclose(saved['x'], x))[0]) for x in data['x']]
        h = saved[f'{side}_D4_response'][keep]@np.linalg.inv(prior['P0'])
        truth = np.einsum('xij,sj->sxi', h, data['true_preparation'])
        prediction = np.einsum('xij,sj->sxi', h, data['source_preparation_estimate'])
        metric = {'native_RRMS': np.linalg.norm(prediction-truth)/np.linalg.norm(truth),
                  'prediction_KZ_RRMS': np.linalg.norm(prediction-data['KZ_target'])/np.linalg.norm(data['KZ_target']),
                  'physical_native_KZ_RRMS': np.linalg.norm(truth-data['KZ_target'])/np.linalg.norm(data['KZ_target'])}
        errors += [abs(value-index[direction, family][key]) for key, value in metric.items()]
    assert len(index) == 10 and max(errors) < 1e-11
    return {'status': 'PASS all ten supplementary D4 prepared-target metrics',
            'maximum_metric_absolute_error': float(max(errors)), 'additional_fits': 0,
            'D3_remains_primary': True}


def pure_primary_moments():
    """Re-integrate all 34 original-law pure radial designs, not cached means."""
    sys.path.insert(0, str(ROOT/'pure_probe'))
    replay = module('_pure_original_law_primary_replay', ROOT/'pure_probe/export_pure_mean.py')
    poly = np.load(ROOT/'pure_probe/PURE_MODE_POLYNOMIALS.npz')
    saved = np.load(ROOT/'pure_probe/mean_frozen/PURE_ENSEMBLE_DESIGNS.npz')
    report = json.loads((ROOT/'pure_probe/mean_frozen/RESULTS.json').read_text())
    spec = report['protocol']
    probes = {side: replay.PureProbe(side) for side in ['su2_3', 'su3_2']}
    maximum_norm = maximum_design = 0.
    for i, x in enumerate(saved['x']):
        provider = replay.AngularModeMoments(
            eps=spec['regulator']['epsilon'], lower=spec['regulator']['lower'],
            upper=spec['regulator']['upper'], order=24, R=1., S=float(x))
        norms = {}
        for side in probes:
            for kind in ['ket', 'bra']:
                means = replay.polynomial_expectations(poly, provider, spec['width'], side, kind)
                error = float(abs(means-saved[f'{side}_{kind}_mean_norm_polynomials'][i]).max())
                maximum_norm = max(maximum_norm, error)
                assert error < 1e-10
                norms[side, kind] = means
        for item in report['metadata']:
            direction = item['direction']
            source, target = ('su2_3', 'su3_2') if direction == 'A_to_B' else ('su3_2', 'su2_3')
            cases = [('source', source, 'ket', item['source_v'], None),
                     ('target', target, 'bra', item['target_w'], saved[direction+'_P0'])]
            for role, side, kind, sensor, pair in cases:
                result = replay.design(probes[side], norms[side, kind], float(x),
                                       role, np.asarray(sensor), pair)
                error = float(abs(result-saved[f'{direction}_{role}_design'][i]).max())
                maximum_design = max(maximum_design, error)
                assert error < 1e-10
    return {'status': 'PASS all 34 pure charged radial finite-L ensemble designs re-integrated',
            'replay_quadrature_order': 24, 'original_refinement_orders': [20, 28],
            'L': spec['width'], 'radius': 'R=1,S=x',
            'maximum_scalar_norm_error': maximum_norm,
            'maximum_design_error': maximum_design,
            'conditional_frequency_collision_terms': 'All retained; no mean-covariance replacement'}


def manuscript_patches(optional=False):
    path = ROOT/'manuscript/INTEGRATION_VERIFICATION.json'
    if optional and not path.exists():
        return {'status': 'PROVISIONAL: manuscript integration pending'}
    spec = json.loads(path.read_text())
    candidate = spec.get('candidate') or spec.get('target') or 'CANONICAL_CROWN_CANDIDATE.tex'
    target = ROOT/'manuscript'/Path(candidate).name
    assert target.exists(), str(target)
    checked = []
    for item in spec['patches']:
        candidates = [ROOT/'manuscript/baselines'/Path(item['baseline']).name,
                      ROOT/'manuscript'/item['baseline'],
                      OLD/'inputs/manuscript_baselines'/Path(item['baseline']).name,
                      OLD/'manuscript'/Path(item['baseline']).name]
        baseline = next((p for p in candidates if p.is_file()
                         and sha(p) == item['baseline_sha256']), None)
        assert baseline is not None, item['baseline']
        with tempfile.TemporaryDirectory(prefix='crown_patch_replay_') as temp:
            copy = Path(temp)/Path(item['baseline']).name
            copy.write_bytes(baseline.read_bytes())
            result = subprocess.run(['patch', '-s', '-p1', '-i',
                                     str(ROOT/'manuscript'/item['patch'])],
                                    cwd=temp, capture_output=True, text=True)
            assert result.returncode == 0, result.stdout+result.stderr
            assert copy.read_bytes() == target.read_bytes(), item['patch']
        checked.append({'patch': item['patch'], 'baseline_sha256': sha(baseline)})
    return {'status': 'PASS byte-identical patch composition from included baselines',
            'candidate_sha256': sha(target), 'patches': checked,
            'section_syntax_returncode': spec.get('section_syntax_returncode'),
            'full_manuscript_build': spec.get('full_manuscript_build', 'Not asserted by this verifier')}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--provisional', action='store_true',
                        help='Allow pending new manifest/manuscript/pure replayer; status stays PROVISIONAL')
    parser.add_argument('--output', type=Path, default=ROOT/'RELEASE_VERIFICATION.json')
    args = parser.parse_args()
    started = time.perf_counter()
    record = {'status': 'RUNNING', 'new_training_fits': 0,
              'environment': {'python': platform.python_version(),
                              **{n: importlib.metadata.version(n) for n in ['numpy', 'scipy', 'torch']}},
              'scope': 'Portable replay of saved charged probes, original-law finite-L moments, selected learners and publication artifacts; no complete historical optimization rebuild claimed'}
    def stage(name, function):
        print('VERIFY '+name, flush=True)
        t = time.perf_counter()
        record[name] = function()
        record[name]['elapsed_seconds'] = time.perf_counter()-t
    try:
        stage('previous_manifest', lambda: manifest(OLD))
        assert record['previous_manifest']['files'] == 536
        stage('crown_manifest', lambda: manifest(ROOT, optional=args.provisional))
        stage('final_scientific_claim_review', lambda: final_claim_review(optional=args.provisional))
        old_verifier = module('_original_finite_release_verifier', OLD/'verify_release.py')
        stage('input_provenance', lambda: provenance(old_verifier))
        stage('prior_physical_polynomials', old_verifier.check_polynomials)
        public, systems = public_kz(old_verifier)
        record['public_KZ'] = public
        stage('D3_D4_physical_determinants', determinant_fixtures)
        stage('primary_original_law_moments', lambda: primary_moments(old_verifier, systems))
        stage('portable_D3_physical_rebuild', fock_rebuild)
        reviewer = module('_independent_crown_release_review', ROOT/'audit/independent_crown_review.py')
        stage('no_refit_all_200_cells_and_10_states', reviewer.audit_learning)
        stage('D4_supplementary_learning', grade4_learning)
        stage('shared_bank_pairing_and_covariance', reviewer.audit_moments)
        stage('pure_all_34_original_law_moment_designs', pure_primary_moments)
        pure_path = ROOT/'audit/replay_pure_learning.py'
        if pure_path.exists():
            replay = module('_independent_pure_release_replay', pure_path)
            if hasattr(replay, 'run'):
                stage('pure_40_selected_models', replay.run)
            elif hasattr(replay, 'replay'):
                stage('pure_40_selected_models', replay.replay)
            elif hasattr(replay, 'main'):
                stage('pure_40_selected_models', replay.main)
            else:
                raise RuntimeError('Pure replay module needs return-valued run() or replay() API')
        elif args.provisional:
            record['pure_40_selected_models'] = {'status': 'PROVISIONAL: independent replayer pending'}
        else:
            raise FileNotFoundError(pure_path)
        stage('manuscript', lambda: manuscript_patches(optional=args.provisional))
        stage('prior_manuscript_composition', old_verifier.check_manuscript_patches)
        provenance_file = json.loads((ROOT/'figures/PLOT_PROVENANCE.json').read_text())
        for absolute, expected in provenance_file['source_sha256'].items():
            relative = Path(absolute).parts
            i = relative.index(ROOT.name)
            assert sha(ROOT/Path(*relative[i+1:])) == expected
        record['figure_sources'] = {'status': 'PASS figure input hashes',
                                     'inputs': len(provenance_file['source_sha256'])}
        record['status'] = ('PROVISIONAL' if args.provisional else 'PASS')
    except Exception as exc:
        record['status'] = 'FAIL'
        record['error'] = repr(exc)
        raise
    finally:
        record['elapsed_seconds'] = time.perf_counter()-started
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(record, indent=2)+'\n')
        print(json.dumps({'status': record['status'], 'output': str(args.output),
                          'elapsed_seconds': record['elapsed_seconds']}, indent=2), flush=True)


if __name__ == '__main__':
    main()

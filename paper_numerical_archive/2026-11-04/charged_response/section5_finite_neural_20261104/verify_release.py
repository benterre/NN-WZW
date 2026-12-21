"""Package-relative verification without fitting; run in a working copy.

Frozen generators retain historical paths. This verifier only relocates their
fixed input arrays in memory, then checks physical polynomials, public KZ
references, all twenty primary selected models and every primary score.
"""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
START = time.perf_counter()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_manifest():
    path = ROOT / 'SHA256SUMS'
    if not path.exists():
        return {'status': 'NOT_PRESENT during pre-packaging verification'}
    count = 0
    for line in path.read_text().splitlines():
        expected, name = line.split('  ', 1)
        target = (ROOT / name).resolve()
        assert target.is_relative_to(ROOT), name
        assert digest(target) == expected, name
        count += 1
    return {'status': 'PASS', 'files': count}


def response(coefficients, alphas, normalizer, xs):
    curves = []
    for channel, alpha in enumerate(alphas):
        powers = np.asarray([[x ** (alpha + n) for n in range(3)] for x in xs])
        curves.append(powers @ coefficients[channel])
    return np.stack(curves).transpose(1, 2, 0) @ normalizer


def check_input_provenance():
    spec = json.loads((ROOT / 'inputs/INPUT_PROVENANCE.json').read_text())
    count = 0
    for item in spec['polynomial_input_arrays']:
        path = ROOT / 'inputs' / item['path']
        assert digest(path) == item['sha256']
        data = np.load(path, allow_pickle=False)
        for array in item['selected_arrays']:
            value = data[array['key']]
            assert list(value.shape) == array['shape'] and value.dtype.str == array['dtype']
            assert hashlib.sha256(value.tobytes(order='C')).hexdigest() == array['sha256_C_order_array_bytes']
            count += 1
    for item in spec['vendor_files'] + spec['manuscript_baselines']:
        assert digest(ROOT / 'inputs' / item['path']) == item['sha256']
    return {'status': 'PASS', 'fixed_arrays': count, 'vendor_files': len(spec['vendor_files']),
            'manuscript_baselines': len(spec['manuscript_baselines'])}


def check_polynomials():
    sys.path.insert(0, str(ROOT / 'identification'))
    import neural_mode_substitution as substitution
    substitution.REFERENCE = ROOT / 'inputs'
    polynomials = np.load(ROOT / 'ensemble_mode/MODE_POLYNOMIALS.npz')
    reference = np.load(ROOT / 'identification/highwidth_frozen/REFERENCE.npz')
    bank = np.load(ROOT / 'identification/highwidth_frozen/L524288_seed940331.npz')
    variables = ((0, 0), (0, 2), (1, 1), (2, 0), (2, 2))
    errors = []
    rng = np.random.default_rng(20261104)
    gammas = [np.eye(3, dtype=complex), bank['Gamma']]
    # Deterministic new complex matrices test the polynomial identity away
    # from sampled banks. These checks do not define or tune any coefficients.
    for _ in range(3):
        g = np.zeros((3, 3), complex)
        for i, j in variables:
            g[i, j] = rng.normal() + 1j * rng.normal()
        gammas.append(g)
    for name, side in [('su2_3', 'source'), ('su3_2', 'target')]:
        probe = substitution.SubstitutedPhysicalProbe(name)
        assert probe.D == 2 and probe.W == 3
        ref = np.stack([probe.reference[label] for label, *_ in probe.channels])
        delta = float(abs(ref - reference[f'{side}_reference_coefficients']).max())
        assert delta < 1e-11
        for trial, gamma in enumerate(gammas):
            actual = probe.coefficients(gamma)
            values = np.array([gamma[i, j] for i, j in variables])
            largest = 0.
            scale = 1.
            for c, (label, *_) in enumerate(probe.channels):
                for grade in range(3):
                    e = polynomials[f'{name}_c{c}_n{grade}_exponents']
                    weights = polynomials[f'{name}_c{c}_n{grade}_coefficients']
                    polynomial = np.prod(values[None, :] ** e, axis=1) @ weights
                    largest = max(largest, float(abs(polynomial - actual[label][grade]).max()))
                    scale = max(scale, float(abs(actual[label][grade]).max()))
            assert largest / scale < 1e-11
            errors.append({'side': name, 'trial': trial,
                           'polynomial_relative_scaled_error': largest / scale})
        coefficients = np.stack([probe.coefficients(bank['Gamma'])[label]
                                 for label, *_ in probe.channels])
        assert np.max(abs(coefficients - bank[f'{side}_coefficients'])) < 1e-11
        replay = response(coefficients, reference[f'{side}_alphas'],
                          reference[f'{side}_normalizer'], bank['x'])
        assert np.max(abs(replay - bank[f'{side}_native'])) < 1e-11
    return {'status': 'PASS', 'fixed_probe_inputs': 'included package-relative arrays',
            'empirical_whitening_or_KZ_imputation': False, 'checks': errors}


def transports(system, xs, x0=.2):
    r0, r1 = system['residue_0'], system['residue_1']
    assert max(float(abs(np.asarray(r).imag).max()) for r in [r0, r1]) < 1e-12
    r0, r1 = np.asarray(r0).real, np.asarray(r1).real
    def rhs(x, y):
        return ((r0 / x + r1 / (x - 1)) @ y.reshape(2, 2)).ravel()
    low, high = min(float(min(xs)), x0), max(float(max(xs)), x0)
    left = solve_ivp(rhs, (x0, low), np.eye(2).ravel(), method='DOP853',
                     rtol=2e-12, atol=2e-14, dense_output=True) if low < x0 else None
    right = solve_ivp(rhs, (x0, high), np.eye(2).ravel(), method='DOP853',
                      rtol=2e-12, atol=2e-14, dense_output=True) if high > x0 else None
    assert (left is None or left.success) and (right is None or right.success)
    return np.stack([(left.sol(x) if x < x0 else right.sol(x) if x > x0
                      else np.eye(2).ravel()).reshape(2, 2) for x in xs])


def check_public_kz():
    sys.path.insert(0, str(ROOT / 'inputs/vendor'))
    from nnwzw.blocks import kz, transport
    ga = [kz.su2_generators(1)] * 2 + [kz.su2_generators(2)] * 2
    gb = [kz.su3_generators(False)] * 2 + [kz.su3_generators(True)] * 2
    a = kz.kz_system(ga, [2, 2, 3, 3], 5)
    b = kz.kz_system(gb, [3, 3, 3, 3], 5)
    pairing = transport.solve_pairing(a, b)['P']
    reference = np.load(ROOT / 'identification/highwidth_frozen/REFERENCE.npz')
    # The public pairing has an arbitrary overall sign. Align only that sign,
    # never an observed preparation or a fitted response.
    if np.vdot(reference['P'], pairing).real < 0:
        pairing = -pairing
    delta_p = float(abs(pairing - reference['P']).max())
    assert delta_p < 1e-10
    expected_p0 = .2 ** (1/6) * .8 ** (1/3) * pairing
    assert abs(expected_p0 - reference['P0']).max() < 1e-10
    systems = {'source': a, 'target': b}
    errors = {}
    for side, system in systems.items():
        computed = transports(system, reference['x'])
        delta = float(abs(computed - reference[f'{side}_full_KZ']).max())
        assert delta < 1e-10
        errors[side] = delta
    # Independently rebuild every stored KZ target used for scoring the unknown
    # preparations; these public references never enter the model fit.
    report = json.loads((ROOT / 'ensemble_learning/RESULTS.json').read_text())
    target_delta = 0.
    for family in report['results']:
        path = ROOT / 'ensemble_learning' / family['direction'] / f"family{family['family']}"
        data = np.load(path / 'source_data.npz')
        s = data['s_test']
        phase = s[:, None] * np.array([.7, 1.4, 2.1])
        phi = np.column_stack([np.ones(len(s)), np.sin(phase), np.cos(phase)])
        beta = phi @ data['hidden_preparation_coefficients']
        other = 'source' if family['direction'] == 'B_to_A' else 'target'
        for row in family['rows']:
            saved = np.load(path / f"target_L{row['L']}.npz")
            op = transports(systems[other], saved['x']) @ np.linalg.inv(data['P0'])
            actual = np.einsum('nij,nj->ni', op, beta)
            delta = float(abs(actual - saved['full_KZ_reference']).max())
            target_delta = max(target_delta, delta)
            assert delta < 1e-9
    return {'status': 'PASS', 'pairing_max_error': delta_p,
            'public_transport_max_error': errors, 'all_KZ_scoring_targets_max_error': target_delta}


def check_manuscript_patches():
    spec = json.loads((ROOT / 'manuscript/INTEGRATION_VERIFICATION.json').read_text())
    target = (ROOT / 'manuscript/CANONICAL_FINITE_NEURAL_CANDIDATE.tex').read_bytes()
    checked = []
    for item in spec['patches']:
        name = Path(item['baseline']).name
        baseline = ROOT / 'inputs/manuscript_baselines' / name
        assert digest(baseline) == item['baseline_sha256']
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / name
            p.write_bytes(baseline.read_bytes())
            result = subprocess.run(['patch', '-s', '-p1', '-i',
                                     str(ROOT / 'manuscript' / item['patch'])],
                                    cwd=tmp, capture_output=True, text=True)
            assert result.returncode == 0, result.stderr
            assert p.read_bytes() == target
        checked.append(item['patch'])
    return {'status': 'PASS byte-identical composition', 'patches': checked,
            'section_syntax': spec['section_syntax_returncode'],
            'full_manuscript_build': spec['full_manuscript_build']}


def main():
    record = {'status': 'RUNNING', 'new_training_fits': 0,
              'scope': 'Fixed-grade actual finite-neural charged angular probe-pair readouts; not an all-grade bare-point theorem',
              'environment': {'python': platform.python_version(),
                              **{name: importlib.metadata.version(name) for name in ['numpy', 'scipy', 'torch']}}}
    record['manifest'] = verify_manifest()
    record['input_provenance'] = check_input_provenance()
    record['physical_polynomials'] = check_polynomials()
    record['public_KZ_references'] = check_public_kz()
    record['manuscript'] = check_manuscript_patches()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    replay = subprocess.run([sys.executable, str(ROOT / 'audit/replay_ensemble_learning.py')],
                            cwd=ROOT, env=env, capture_output=True, text=True)
    assert replay.returncode == 0, replay.stdout + replay.stderr
    audited = json.loads((ROOT / 'audit/ENSEMBLE_LEARNING_REPLAY.json').read_text())
    record['independent_primary_study_replay'] = {k: v for k, v in audited.items()
                                               if k not in ['records', 'summaries']}
    record['primary_results_at_L131072'] = [v for v in audited['summaries'] if v['L'] == 131072]
    record['all_80_native_prediction_gates_pass'] = all(
        v['all_five_primary_native_cells_pass'] for v in audited['summaries'])
    assert record['all_80_native_prediction_gates_pass']
    record['status'] = 'PASS'
    record['elapsed_seconds'] = time.perf_counter() - START
    (ROOT / 'RELEASE_VERIFICATION.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()

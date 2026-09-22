"""Independent verification of all saved finite-annulus descendant arrays.

No production grid helpers are imported. Recipes, quadrature and full complex
polynomials are replayed independently; all 301-by-301 A/B cells are checked.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ATLAS = HERE.parent
MULTIRANK = ATLAS.parent
ROOT = MULTIRANK.parents[2]
ALPHA = MULTIRANK.parent / 'alpha_finite_width'
sys.path[:0] = [str(ALPHA), str(ROOT)]
from alpha_law import Law
from coefficients import Engine
from direct_wzw_progress import progress_run


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fraction_scale(recipe, factor):
    return {key: (factor * value[0], factor * value[1]) for key, value in recipe.items() if factor}


def independent_map(coeff, coefficient_error, widths):
    """Reverse-order, complete complex polynomial and its propagated floor."""
    inverse = 1. / widths.astype(float)
    value = np.zeros((len(coeff), len(widths)), dtype=complex)
    absolute_sum = np.zeros(value.shape, dtype=float)
    floor = np.zeros(value.shape, dtype=float)
    eps = np.finfo(float).eps
    for degree in range(coeff.shape[1] - 1, 0, -1):
        power = inverse ** degree
        term = coeff[:, degree, None] * power
        value += term
        absolute_sum += np.abs(term)
        floor += (coefficient_error[:, degree, None] + 8 * eps * np.abs(coeff[:, degree, None])) * power
    return np.abs(value), floor, absolute_sum


def independent_status(alphas, error, floor, zeros):
    # The validity and tie conventions are checked separately from minimization.
    assert np.isfinite(error).all() and np.isfinite(floor).all()
    assert (error >= 0).all() and (floor >= 0).all()
    indices = np.argmin(error, axis=0)
    columns = np.arange(error.shape[1])
    minima = error[indices, columns]
    minimum_floor = floor[indices, columns]
    spread = np.ptp(error, axis=0)
    status = np.array(['resolved'] * len(columns), dtype='U16')
    status[np.isin(indices, (0, len(alphas) - 1))] = 'boundary'
    status[minima <= minimum_floor] = 'unresolved'
    status[spread <= floor.max(axis=0) + minimum_floor] = 'flat'
    status[zeros.all(axis=0)] = 'exact_zero'
    alpha = alphas[indices].copy()
    alpha[np.isin(status, ['flat', 'exact_zero', 'failed'])] = np.nan
    cells = np.where(zeros, 1, np.where(error <= floor, 2, 0)).astype(np.uint8)
    near = error <= 1.05 * minima[None, :] + floor + minimum_floor[None, :]
    return {'alpha_star': alpha, 'minimum_error': minima, 'minimum_status': status,
            'cell_status': cells, 'near_optimal': near}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = args.input.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    manifest = json.loads((source / 'data/manifest.json').read_text(encoding='utf-8'))
    protocol = json.loads((source / 'PROTOCOL.json').read_text(encoding='utf-8'))
    metadata = json.loads((source / 'coefficients/metadata.json').read_text(encoding='utf-8'))
    with (source / 'recipes.pkl').open('rb') as stream:
        banks = pickle.load(stream)
    q = protocol['Q']
    alphas, widths = np.asarray(protocol['alphas']), np.asarray(protocol['widths'])
    assert q == 301 and len(alphas) == len(widths) == q
    assert len(np.unique(alphas)) == len(np.unique(widths)) == q
    assert (widths > 0).all() and np.issubdtype(widths.dtype, np.integer)
    assert (np.diff(widths) > 0).all() and (np.diff(alphas) > 0).all()
    assert widths[0] == 1 and widths[-1] >= 2 ** 18
    assert set(2 ** j for j in range(19)).issubset(set(widths))
    assert 0 in alphas and alphas[0] == -2 and alphas[-1] == 2
    assert np.array_equal(manifest['alphas'], alphas) and np.array_equal(manifest['widths'], widths)
    assert protocol['recipe_sha256'] == digest(source / 'recipes.pkl')
    assert manifest['protocol_sha256'] == digest(source / 'PROTOCOL.json') == metadata['protocol_sha256']
    degree_count = 1 + max(j for bank in banks.values() for rep in bank.values() for recipe in rep.values() for j, factors in recipe)
    assert degree_count == protocol['degree_count'] == metadata['degree_count']
    observed_specs = {label: len(bank['A']) for label, bank in banks.items()}
    assert len(manifest['maps']) == 2 * sum(observed_specs.values())
    assert set(observed_specs.values()).issubset({4, 6})
    with (MULTIRANK / 'algebra/results/recipes.pkl').open('rb') as stream:
        original = pickle.load(stream)
    mandatory = {'dJH_dJH', 'd2JH_d2JH', 'dT_dT', 'd2T_d2T'}
    for label, bank in banks.items():
        expected = mandatory | ({'dJE_dJF', 'd2JE_d2JF'} if 'EF' in original[label]['A'] else set())
        assert set(bank['A']) == set(bank['B']) == expected
    expected_ids = {f'{label}_{key}_config{cfg}' for label, bank in banks.items()
                    for key in bank['A'] for cfg in (1, 2)}
    assert expected_ids == {row['id'] for row in manifest['maps']}
    assert len(expected_ids) == len(manifest['maps'])
    if len(banks) == 29:
        assert set(banks) == set(original) and len(manifest['maps']) == 288
    eps = np.finfo(float).eps
    coefficient_files = {}
    by_pair = {p['pair']: p for p in metadata['pairs']}
    engines = []
    for zs in protocol['positions']:
        engine = Engine(Law(**protocol['law']), alphas, [complex(*p) for p in zs], order=48)
        engine.p, engine.w = engine.law.quadrature(order=48, step=.175)
        engine.logs = np.log(engine.p / engine.law.p0)
        engines.append(engine)
    result = {'Q': q, 'map_count': len(manifest['maps']), 'pair_count': len(banks),
              'degree_count': degree_count, 'cpu_only': True,
              'covers_all_29_original_pairs': set(banks) == set(original),
              'reference': protocol['reference'], 'status': 'running',
              'source_sha256': {'verification_arrays.py': digest(__file__),
                                'PROTOCOL.json': digest(source / 'PROTOCOL.json'),
                                'recipes.pkl': digest(source / 'recipes.pkl'),
                                'data/manifest.json': digest(source / 'data/manifest.json')},
              'coefficient_checks': [], 'optimum_summary': [],
              'cell_counts_A': Counter(), 'cell_counts_B': Counter(),
              'minimum_status_counts_A': Counter(), 'minimum_status_counts_B': Counter(),
              'complex_error_cells_recomputed': 0,
              'maximum_scaled_coefficient_replay_difference': 0.,
              'maximum_scaled_saved_error_difference': 0.,
              'maximum_floor_relative_difference': 0.,
              'all_expected_degrees_retained': True, 'all_identity_arrays_equal': True,
              'all_exact_cartan_k_squared_controls_pass': True}
    all_indicators, all_quad_coarse, all_quad_fine, all_conditions = [], [], [], []
    with progress_run('Independent derivative array validation', 'Replay all exact coefficients, all square error cells, and grid optima') as run:
        result['relay_connected'] = run.wait_connected(timeout=10)
        with run.task('Recipe and coefficient replay', total=len(banks), unit='pairs') as task:
            for label, bank in banks.items():
                path = source / 'coefficients' / (label + '.npz')
                data = dict(np.load(path))
                coefficient_files[label] = data
                pair = by_pair[label]
                keys = pair['component_keys']
                assert keys == list(bank['A']) == list(bank['B'])
                assert np.array_equal(data['alpha'], alphas)
                local_worst = 0.
                for rep in 'AB':
                    coeff = data['coeff_' + rep]
                    absolute = data['absolute_term_sum_' + rep]
                    errors = data['coeff_error_' + rep]
                    assert coeff.shape == errors.shape == absolute.shape == (2, len(keys), q, degree_count)
                    assert np.isfinite(coeff).all() and np.isfinite(errors).all()
                    expected_zero = np.array([[all(j != degree for j, factors in bank[rep][key]) for degree in range(degree_count)] for key in keys])
                    assert np.array_equal(data['exact_zero_' + rep], expected_zero)
                    for cfg in range(2):
                        for index, key in enumerate(keys):
                            replay, _ = engines[cfg].expression({'__radial__': bank[rep][key]})
                            replay = np.pad(replay, ((0, 0), (0, degree_count - replay.shape[1])))
                            difference = abs(replay - coeff[cfg, index])
                            rounding_budget = 128 * eps * absolute[cfg, index] + 1e-280
                            assert np.all(difference <= rounding_budget), (label, rep, key, cfg, float(np.max(difference - rounding_budget)))
                            assert np.all(coeff[cfg, index, :, expected_zero[index]] == 0)
                            local_worst = max(local_worst, float(np.max(difference / np.maximum(1., abs(replay)))))
                    coarse = data['quadrature_delta_32_40_' + rep]
                    fine = data['quadrature_delta_40_48_halfstep_' + rep]
                    assert np.array_equal(errors, np.maximum(coarse, fine) + 32 * eps * absolute)
                    scale = np.maximum(1., abs(coeff))
                    all_indicators.append((errors / scale).ravel())
                    all_quad_coarse.append((coarse / scale).ravel())
                    all_quad_fine.append((fine / scale).ravel())
                    all_conditions.append(np.divide(absolute, abs(coeff), out=np.zeros_like(absolute), where=abs(coeff) > 0).ravel())
                level = int(label.split('_k')[1])
                for key in ('dJH_dJH', 'd2JH_d2JH'):
                    a = {key2: value for key2, value in bank['A'][key].items() if key2[0] == 1}
                    b = {key2: value for key2, value in bank['B'][key].items() if key2[0] == 1}
                    assert fraction_scale(a, level ** 2) == b
                if level == 1:
                    assert bank['A'] == bank['B']
                    assert np.array_equal(data['coeff_A'], data['coeff_B'])
                result['maximum_scaled_coefficient_replay_difference'] = max(result['maximum_scaled_coefficient_replay_difference'], local_worst)
                result['coefficient_checks'].append({'pair': label, 'components': len(keys), 'all_degrees_checked': degree_count,
                                                      'max_scaled_replay_difference': local_worst, 'cartan_k_squared_exact': True,
                                                      'identity_exact': True if level == 1 else None})
                task.advance()
        with run.task('Independent full polynomial grids', total=len(manifest['maps']), unit='maps') as task:
            for spec in manifest['maps']:
                label = f"N{spec['N']}_k{spec['k']}"
                target = source / 'data' / spec['data_file']
                assert digest(target) == spec['data_sha256']
                assert digest(source / spec['coefficient_file']) == spec['coefficient_sha256']
                data = dict(np.load(target))
                raw = coefficient_files[label]
                key = spec['keys'][0]
                ix = by_pair[label]['component_keys'].index(key)
                cfg = spec['configs'][0]
                z = [complex(*p) for p in protocol['positions'][cfg]]
                # Reconstruct the physical scale independently from the actual name,
                # not from the plotting specification's saved normalization power.
                order = 2 if key.startswith('d2') else 1
                base_weight = 4 if 'T_' in key else 2
                generator_norm = 2 if 'JE_' in key else 1
                power = base_weight + 2 * order
                assert spec['normalization_power'] == power and spec['generator_norm'] == generator_norm
                scale = (z[0] - z[1]) ** power / generator_norm
                assert np.array_equal(data['alphas'], alphas) and np.array_equal(data['widths'], widths)
                summary = {'id': spec['id'], 'pair': label, 'observable': key, 'configuration': cfg + 1}
                for rep in 'AB':
                    coeff = raw['coeff_' + rep][cfg, ix] * scale
                    error = raw['coeff_error_' + rep][cfg, ix] * abs(scale)
                    replay, floor, absolute = independent_map(coeff, error, widths)
                    actual = data['error_' + rep]
                    actual_floor = data['error_floor_' + rep]
                    assert actual.shape == actual_floor.shape == (q, q)
                    discrepancy = abs(replay - actual)
                    assert np.all(discrepancy <= 128 * eps * absolute + 1e-280), spec['id']
                    assert np.all(abs(floor - actual_floor) <= 32 * eps * np.maximum(floor, actual_floor) + 1e-280)
                    result['maximum_scaled_saved_error_difference'] = max(result['maximum_scaled_saved_error_difference'], float(np.max(discrepancy / np.maximum(1., actual))))
                    result['maximum_floor_relative_difference'] = max(result['maximum_floor_relative_difference'], float(np.max(abs(floor - actual_floor) / np.maximum(actual_floor, 1e-280))))
                    exact = bool(raw['exact_zero_' + rep][ix, 1:].all())
                    zeros = np.full((q, q), exact, dtype=bool)
                    assert np.array_equal(zeros, data['exact_zero_' + rep])
                    # Minimum tie rules are verified against the persisted error cells,
                    # after the independent polynomial comparison above.
                    stats = independent_status(alphas, actual, actual_floor, zeros)
                    for name, values in stats.items():
                        assert np.array_equal(values, data[name + '_' + rep], equal_nan=True) if np.issubdtype(values.dtype, np.floating) else np.array_equal(values, data[name + '_' + rep])
                    result['cell_counts_' + rep].update(map(int, stats['cell_status'].ravel()))
                    result['minimum_status_counts_' + rep].update(map(str, stats['minimum_status']))
                    result['complex_error_cells_recomputed'] += q * q
                    summary[rep] = [{'width': int(width), 'alpha_star': float(stats['alpha_star'][index]) if np.isfinite(stats['alpha_star'][index]) else None,
                                     'minimum_error': float(stats['minimum_error'][index]),
                                     'status': str(stats['minimum_status'][index])}
                                    for width in (1, 32, 256, 8192, 262144) for index in [int(np.flatnonzero(widths == width)[0])]]
                if spec['k'] == 1:
                    assert np.array_equal(data['error_A'], data['error_B'])
                result['optimum_summary'].append(summary)
                task.advance()
    for name, vectors in [('scaled_error_indicator', all_indicators), ('scaled_quadrature_32_40', all_quad_coarse),
                          ('scaled_quadrature_40_48_halfstep', all_quad_fine), ('coefficient_condition_ratio', all_conditions)]:
        values = np.concatenate(vectors)
        result[name] = {str(p): float(np.percentile(values, p)) for p in (0, 50, 90, 99, 99.9, 100)}
    result['relay_flush_ok'] = run.flush_ok
    result['shutdown_timeout_seconds'] = run.shutdown_timeout_used
    result['wall_seconds'] = time.perf_counter() - started
    result['status'] = 'passed'
    (args.output / 'results.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('status', 'Q', 'map_count', 'pair_count', 'degree_count',
          'complex_error_cells_recomputed', 'maximum_scaled_coefficient_replay_difference',
          'maximum_scaled_saved_error_difference', 'wall_seconds', 'relay_connected', 'relay_flush_ok')}), flush=True)


if __name__ == '__main__':
    main()

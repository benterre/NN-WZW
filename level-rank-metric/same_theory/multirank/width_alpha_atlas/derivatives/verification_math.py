"""Independent exact and finite-difference checks of regulated descendants.

CPU only. Production derivative recipes are compared with differentiating
operator field jets before the independent Wick/feature compiler. Numerical
checks use real x/y finite differences, not complex-step differentiation.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ATLAS = HERE.parent
MULTIRANK = ATLAS.parent
ALPHA = MULTIRANK.parent / 'alpha_finite_width'
ROOT = MULTIRANK.parents[2]
for directory in (HERE, MULTIRANK / 'algebra', ALPHA, ROOT):
    sys.path.insert(0, str(directory))
from derivative_recipes import differentiate_recipe
from coefficients import Engine
from alpha_law import Law
from atlas import recursive, current, generator_specs, cp, recipe_scale
from exact_readout import derivative, compile_exact
from symbolic_degrees import expression_recipe
from direct_wzw_progress import progress_run

SOURCE = MULTIRANK / 'algebra' / 'results'


def endpoint_recipe(recipe, orders):
    for slot, order in enumerate(orders):
        recipe = differentiate_recipe(recipe, slot, order=order)
    return recipe


def values(recipe, positions, alphas):
    result = Engine(Law(), alphas, positions, order=40).expression({'__radial__': recipe})[0]
    return np.pad(result, ((0, 0), (0, 5 - result.shape[1])))


def finite_wirtinger(function, positions, slot, step):
    """Fourth-order central x/y differences, preserving real position inputs."""
    out = 0j
    for direction, weight in ((1., .5), (1j, -.5j)):
        for shift, coefficient in ((-2, 1), (-1, -8), (1, 8), (2, -1)):
            points = np.array(positions, dtype=complex, copy=True)
            points[slot] += direction * step * shift
            out = out + weight * coefficient * function(points) / (12 * step)
    return out


def exact_jet_checks(run):
    rows = []
    with run.task('Independent field-jet compilation', total=12, unit='identities') as task:
        for rank, level in ((2, 3), (3, 2)):
            matrix, stress, lambdas = recursive(rank, level)
            specs = generator_specs(rank)
            h = current(matrix, specs['H0'])
            e = current(matrix, specs['E0_1'])
            f = current(matrix, specs['E1_0'])
            for name, ops in (('HH', [h, h]), ('EF', [e, f]), ('TT', [stress, stress])):
                base = expression_recipe(compile_exact([cp(op) for op in ops], lambdas))[0]
                for order in (1, 2):
                    jets = list(ops)
                    for _ in range(order):
                        jets = [derivative(op) for op in jets]
                    independently_compiled = expression_recipe(compile_exact([cp(op) for op in jets], lambdas))[0]
                    transformed = endpoint_recipe(base, [order, order])
                    if independently_compiled != transformed:
                        differing = set(independently_compiled) | set(transformed)
                        differing = [str(key) for key in differing if independently_compiled.get(key) != transformed.get(key)]
                        raise AssertionError((rank, level, name, order, differing[:3]))
                    rows.append({'rank': rank, 'level': level, 'observable': name,
                                 'derivative_orders': [order, order], 'exact_equal': True,
                                 'radial_products': len(transformed)})
                    task.advance()
    return rows


def radial_checks(run, positions):
    alphas = np.array([-2., 0., 2.])
    cases = [(1, 0, (1, -1, 0, 0)), (2, 2, (2, -2, 0, 0)),
             (3, 4, (1, -1, 1, -1)), (2, 8, (2, 0, -2, 0)),
             (2, 12, (1, -1, 0, 0)), (1, 0, (0, 0, 0, 0)),
             (2, 4, (0, 0, 0, 0))]
    rows = []
    with run.task('Bessel identity and Wirtinger differences', total=len(cases), unit='radials') as task:
        for r, n, wave in cases:
            engine = Engine(Law(), alphas, positions, order=40)
            expected = -wave[0] * engine.radial(r, n + 1, wave)
            function = lambda points: Engine(Law(), alphas, points, order=40).radial(r, n, wave)
            differences = []
            for h in (2e-4, 1e-4):
                numerical = finite_wirtinger(function, positions, 0, h)
                differences.append(float(np.max(abs(numerical - expected) / np.maximum(1., abs(expected)))))
            if max(differences) > 3e-7:
                raise AssertionError((r, n, wave, differences))
            rows.append({'factor': [r, n, list(wave)], 'steps': [2e-4, 1e-4],
                         'max_scaled_difference': differences,
                         'exact_zero_wave_derivative': bool(not any(wave) and np.all(expected == 0))})
            task.advance()
    return rows


def numerical_recipe_checks(run, banks, positions):
    cases = [(pair, rep, component, order, cfg)
             for pair, rep, component in [('N2_k3', 'A', 'HH_0'), ('N2_k3', 'B', 'HH_0'),
                                          ('N2_k3', 'A', 'TT'), ('N2_k3', 'B', 'TT'),
                                          ('N3_k4', 'A', 'EF'), ('N3_k4', 'B', 'EF')]
             for order in (1, 2) for cfg in range(2)]
    rows = []
    alphas = np.array([-2., 0., 2.])
    with run.task('Full polynomial spatial differences', total=len(cases), unit='checks') as task:
        for pair, rep, component, order, cfg in cases:
            raw = banks[pair][rep][component]
            lower = endpoint_recipe(raw, [order - 1, order])
            target = endpoint_recipe(raw, [order, order])
            p = positions[cfg]
            expected = values(target, p, alphas)
            function = lambda points: values(lower, points, alphas)
            discrepancies = []
            for h in (2e-4, 1e-4):
                numerical = finite_wirtinger(function, p, 0, h)
                discrepancies.append(float(np.max(abs(numerical - expected) / np.maximum(1., abs(expected)))))
            if max(discrepancies) > 3e-6:
                raise AssertionError((pair, rep, component, order, cfg, discrepancies))
            rows.append({'pair': pair, 'representation': rep, 'component': component,
                         'derivative_orders': [order, order], 'configuration': cfg + 1,
                         'all_five_coefficients_checked': True, 'alphas': alphas.tolist(),
                         'steps': [2e-4, 1e-4], 'max_scaled_difference': discrepancies})
            task.advance()
    return rows


def exact_bank_checks(run, banks):
    rows = []
    with run.task('Derivative identity and Cartan scaling', total=len(banks), unit='pairs') as task:
        for label, bank in banks.items():
            level = int(label.split('_k')[1])
            for order in (1, 2):
                a = endpoint_recipe(bank['A']['HH_0'], [order, order])
                b = endpoint_recipe(bank['B']['HH_0'], [order, order])
                c1_a = {key: value for key, value in a.items() if key[0] == 1}
                c1_b = {key: value for key, value in b.items() if key[0] == 1}
                assert recipe_scale(c1_a, level ** 2) == c1_b
                if level == 1:
                    assert a == b
                assert differentiate_recipe(differentiate_recipe(bank['A']['HH_0'], 0, order), 1, order) == differentiate_recipe(differentiate_recipe(bank['A']['HH_0'], 1, order), 0, order)
            rows.append({'pair': label, 'cartan_k_squared_at_both_orders': True,
                         'endpoint_derivatives_commute': True,
                         'identity_pair_exact': True if level == 1 else None})
            task.advance()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true', help='Check one nontrivial radial plus exact small field-jet bank')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    inherited = json.loads((SOURCE / 'metadata.json').read_text())
    positions = [np.asarray([complex(*p) for p in points]) for points in inherited['positions']]
    with (SOURCE / 'recipes.pkl').open('rb') as stream:
        banks = pickle.load(stream)
    result = {'law': inherited['law'], 'cpu_only': True,
              'derivative': 'Wirtinger d/dz=(d/dx-i*d/dy)/2 at fixed conjugate coordinates',
              'finite_difference_checks_are_empirical': True,
              'source_sha256': {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in (Path(__file__), HERE / 'derivative_recipes.py', SOURCE / 'recipes.pkl')}}
    with progress_run('Derivative correlator independent checks', 'Exact field jets and independent real-coordinate finite differences') as run:
        result['relay_connected'] = run.wait_connected(timeout=10)
        result['radial_checks'] = radial_checks(run, positions[0])
        result['field_jet_checks'] = exact_jet_checks(run)
        if not args.smoke:
            result['full_coefficient_checks'] = numerical_recipe_checks(run, banks, positions)
            result['bank_checks'] = exact_bank_checks(run, banks)
    result['relay_flush_ok'] = run.flush_ok
    result['shutdown_timeout_seconds'] = run.shutdown_timeout_used
    result['wall_seconds'] = time.perf_counter() - start
    result['status'] = 'passed'
    (args.output / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'status': result['status'], 'wall_seconds': result['wall_seconds'],
                      'relay_connected': result['relay_connected'], 'relay_flush_ok': result['relay_flush_ok']}), flush=True)


if __name__ == '__main__':
    main()

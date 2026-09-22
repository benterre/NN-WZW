"""Independent saved-array and pixel verification; called by verify_atlas."""
import json
import pickle
from pathlib import Path
import numpy as np
from verify_atlas import (ALGEBRA, HERE, F, POSITIONS, component_definitions,
                          sha256, stable_delta, validate_grid)

ROOT = HERE.parents[3]


def engineering_factor(definition, z):
    generators = definition['generators']
    if len(generators) == 2:
        scale = (z[0]-z[1])**sum(2 if x == 'T' else 1 for x in generators)
    elif len(generators) == 3:
        scale = ((z[0]-z[1])**2*(z[0]-z[2])**2 if generators[0] == 'T'
                 else (z[0]-z[1])*(z[1]-z[2])*(z[2]-z[0]))
    else:
        scale = (z[0]-z[1])**2*(z[2]-z[3])**2
    return scale/np.sqrt(float(F(definition['normalization_squared'])))


def family(definition):
    return ('connected_JJJJ' if definition['connected'] else
            ''.join('T' if x == 'T' else 'J' for x in definition['generators']))


def coefficient_checks(folder, run):
    metadata = json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
    assert metadata['alpha_count'] == 301 and metadata['alpha_interpolation'] is False
    assert metadata['law'] == {'ir': .03, 'uv': 24., 'eps': .3, 'p0': 1.}
    assert metadata['parent_stress'] == 'frozen baseline parent-minus-denominator coset stress'
    for filename, expected in metadata['source_sha256'].items():
        assert sha256(ROOT/filename) == expected, filename
    with (ALGEBRA/'results/recipes.pkl').open('rb') as stream:
        recipes = pickle.load(stream)
    old = np.load(ALGEBRA/'results/coefficients.npz')
    rows = []
    with run.task('Dense coefficient identities and numerical floors', total=len(recipes), unit='pairs') as task:
        for label, banks in recipes.items():
            meta = json.loads((folder/(label+'.json')).read_text(encoding='utf-8'))
            raw = np.load(folder/(label+'.npz'))
            alpha = raw['alpha']
            assert alpha.shape == (301,) and np.unique(alpha).size == 301
            assert alpha[0] == -2 and alpha[-1] == 2 and 0 in alpha
            keys = list(banks['A'])
            assert keys == meta['component_keys']
            row = {'pair': label, 'shape': [2, len(keys), 301, 5], 'source_sha256': sha256(folder/(label+'.npz'))}
            for rep in ('A', 'B'):
                c, e = raw['coeff_'+rep], raw['coeff_error_'+rep]
                assert c.shape == e.shape == (2, len(keys), 301, 5)
                assert np.isfinite(c).all() and np.isfinite(e).all() and (e >= 0).all()
                expected = np.array([[not any(j == degree for j, _ in banks[rep][key])
                                      for degree in range(5)] for key in keys])
                assert np.array_equal(expected, raw['exact_zero_'+rep])
                for i in range(len(keys)):
                    assert np.all(c[:, i, :, expected[i]] == 0)
                indicator = np.maximum(raw['quadrature_delta_24_32_'+rep],
                                       raw['quadrature_delta_32_40_halfstep_'+rep])
                indicator += 16*np.finfo(float).eps*raw['absolute_term_sum_'+rep]
                assert np.array_equal(e, indicator)
                matches = [(i, int(np.argmin(abs(alpha-x)))) for i, x in enumerate(old['alpha'])
                           if np.min(abs(alpha-x)) < 1e-13]
                difference = []
                for oi, ni in matches:
                    diff = abs(c[:, :, ni]-old[label+'_'+rep][:, :, oi])
                    scale = 1+raw['absolute_term_sum_'+rep][:, :, ni]
                    assert np.all(diff <= e[:, :, ni]+1e-11*scale)
                    difference.append(float(np.max(diff/scale)))
                row[rep+'_overlap_nodes'] = len(matches)
                row[rep+'_max_term_scaled_overlap_difference'] = max(difference)
            n, k = [int(x) for x in label[1:].split('_k')]
            if k == 1:
                assert np.array_equal(raw['coeff_A'], raw['coeff_B'])
            for index, key in enumerate(keys):
                if key.startswith('HH_') or key.startswith('mixed_HH_'):
                    a, b = raw['coeff_A'][:, index, :, 1], raw['coeff_B'][:, index, :, 1]
                    tol = raw['coeff_error_B'][:, index, :, 1]+k*k*raw['coeff_error_A'][:, index, :, 1]
                    assert np.all(abs(b-k*k*a) <= tol+1e-12*(1+abs(b)))
            rows.append(row)
            task.advance()
    return rows


def map_checks(folder, coefficients, run):
    manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    validate_grid(manifest['alphas'], np.asarray(manifest['widths'], dtype=int))
    rows, cached = [], {}
    with run.task('Independent complex pixels, metric and minima', total=len(manifest['maps']), unit='maps') as task:
        for spec in manifest['maps']:
            label = f"N{spec['N']}_k{spec['k']}"
            if label not in cached:
                cached.clear()
                with np.load(coefficients/(label+'.npz')) as source:
                    cached[label] = {key: source[key] for key in source.files}
                cached[label]['keys'] = json.loads((coefficients/(label+'.json')).read_text())['component_keys']
                cached[label]['sha256'] = sha256(coefficients/(label+'.npz'))
            raw = cached[label]
            definitions = component_definitions(spec['N'])
            target = folder/spec['data_file']
            assert sha256(target) == spec['data_sha256']
            assert raw['sha256'] == spec['coefficient_sha256']
            with np.load(target) as image:
                width, alpha = image['widths'], image['alphas']
                validate_grid(alpha, width)
                assert np.array_equal(alpha, raw['alpha'])
                wi = np.array([0, 1, 38, 75, 150, 225, 299, 300])
                for rep in ('A', 'B'):
                    e, floor, zero = [image[x+'_'+rep] for x in ('error', 'error_floor', 'exact_zero')]
                    assert e.shape == floor.shape == zero.shape == (301, 301)
                    assert np.isfinite(e).all() and np.isfinite(floor).all()
                    assert (e >= 0).all() and (floor >= 0).all()
                    config_values, config_floors = [], []
                    for cfg in spec['configs']:
                        values, bounds = [], []
                        for key in spec['keys']:
                            idx = raw['keys'].index(key)
                            factor = engineering_factor(definitions[key], POSITIONS[cfg])
                            values.append(stable_delta(raw['coeff_'+rep][cfg, idx]*factor, width[wi]))
                            c = raw['coeff_'+rep][cfg, idx]*factor
                            ce = raw['coeff_error_'+rep][cfg, idx]*abs(factor)
                            bounds.append(sum((ce[:, j, None]+8*np.finfo(float).eps*abs(c[:, j, None]))/width[wi].astype(float)**j for j in range(1, 5)))
                        config_values.append(values)
                        config_floors.append(bounds)
                    d = np.asarray(config_values)
                    f = np.asarray(config_floors)
                    if spec['kind'] == 'component':
                        expected = abs(d[0, 0])
                        expected_floor = f[0, 0]
                    elif spec['kind'] == 'sector':
                        expected = np.sqrt(np.mean(abs(d)**2, axis=(0, 1))/2)
                        expected_floor = np.sqrt(np.mean(f*f, axis=(0, 1))/2)
                    else:
                        sectors = sorted({family(definitions[key]) for key in spec['keys']})
                        means, floor_means = [], []
                        for sector in sectors:
                            ix = [i for i, key in enumerate(spec['keys']) if family(definitions[key]) == sector]
                            means.append(np.mean(abs(d[:, ix])**2, axis=(0, 1))/2)
                            floor_means.append(np.mean(f[:, ix]**2, axis=(0, 1))/2)
                        expected = np.sqrt(np.mean(means, axis=0))
                        expected_floor = np.sqrt(np.mean(floor_means, axis=0))
                    discrepancy = abs(e[:, wi]-expected)
                    assert np.all(discrepancy <= 1e-12*(1+expected)), spec['id']
                    assert np.all(abs(floor[:, wi]-expected_floor) <= 1e-12*np.maximum(expected_floor, 1e-300)), spec['id']
                    exact = all(np.all(raw['exact_zero_'+rep][raw['keys'].index(key), 1:]) for key in spec['keys'])
                    assert np.all(zero == exact)
                    assert np.all(e[zero] == 0)
                    index = np.argmin(e, axis=0)
                    columns = np.arange(301)
                    minimum = e[index, columns]
                    local = floor[index, columns]
                    assert np.array_equal(minimum, image['minimum_error_'+rep])
                    near = e <= 1.05*minimum[None, :]+floor+local[None, :]
                    assert np.array_equal(near, image['near_optimal_'+rep])
                    cells = image['cell_status_'+rep]
                    assert np.all(cells[zero] == 1)
                    assert np.all(cells[(e <= floor) & ~zero] == 2)
                    assert np.all(cells[(e > floor) & ~zero] == 0)
                    status = image['minimum_status_'+rep]
                    stars = image['alpha_star_'+rep]
                    identified = ~np.isin(status, ['flat', 'exact_zero', 'failed'])
                    assert np.array_equal(stars[identified], alpha[index[identified]])
                    assert np.isnan(stars[~identified]).all()
                if spec['k'] == 1:
                    assert np.array_equal(image['error_A'], image['error_B'])
                if spec['kind'] == 'component' and (spec['keys'][0].startswith('HH_') or spec['keys'][0].startswith('mixed_HH_')):
                    a, b = image['error_A'], image['error_B']
                    tol = image['error_floor_B']+spec['k']**2*image['error_floor_A']
                    assert np.all(abs(b-spec['k']**2*a) <= tol+1e-12*(1+b))
                rows.append({'id': spec['id'], 'selected_pixels_per_panel': int(301*len(wi)),
                             'map_sha256': spec['data_sha256']})
            task.advance()
    return rows

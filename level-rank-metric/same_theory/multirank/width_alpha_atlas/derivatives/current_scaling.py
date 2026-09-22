"""Exact finite-bank current derivative bias scaling and saved-grid optima."""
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
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT))
from direct_wzw_progress import progress_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=HERE)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    with (args.input / 'recipes.pkl').open('rb') as stream:
        banks = pickle.load(stream)
    manifest = json.loads((args.input / 'data/manifest.json').read_text(encoding='utf-8'))
    current_keys = ['dJH_dJH', 'd2JH_d2JH', 'dJE_dJF', 'd2JE_d2JF']
    maps = [row for row in manifest['maps'] if row['keys'][0] in current_keys]
    result = {'scope': 'Exact equality of the complete finite-width bias recipes in the saved selected current bank only; no general rank or full-law theorem.',
              'recipe_sha256': hashlib.sha256((args.input / 'recipes.pkl').read_bytes()).hexdigest(),
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'exact_checks': [], 'grid_optima': []}
    groups = {}
    with progress_run('Derivative current scaling checks', 'Exact rational finite-bank scaling and saved alpha minimizers') as run:
        result['relay_connected'] = run.wait_connected(timeout=10)
        with run.task('Exact current bias relations', total=len(banks), unit='pairs') as task:
            for label, bank in banks.items():
                level = int(label.split('_k')[1])
                for name in current_keys:
                    if name not in bank['A']:
                        continue
                    power = 1 if 'JE_' in name else 2
                    scale = level ** power
                    a = {key: value for key, value in bank['A'][name].items() if key[0] > 0}
                    b = {key: value for key, value in bank['B'][name].items() if key[0] > 0}
                    scaled = {key: tuple(scale * v for v in value) for key, value in a.items()}
                    assert scaled == b
                    degrees = sorted({j for j, factors in a})
                    assert degrees == [1]
                    result['exact_checks'].append({'pair': label, 'observable': name, 'bias_degrees': degrees,
                                                   'parent_to_direct_factor': scale,
                                                   'factor_formula': 'k' if power == 1 else 'k^2',
                                                   'exact_rational_equality': True})
                task.advance()
        with run.task('Current alpha minimizers', total=len(maps), unit='maps') as task:
            for row in maps:
                with np.load(args.input / 'data' / row['data_file']) as data:
                    for rep in 'AB':
                        key = (row['keys'][0], row['configs'][0] + 1, rep)
                        groups.setdefault(key, []).append(data['alpha_star_' + rep])
                        assert set(data['minimum_status_' + rep]) == {'resolved'}
                task.advance()
    for (name, cfg, rep), vectors in sorted(groups.items()):
        values = np.stack(vectors)
        result['grid_optima'].append({'observable': name, 'configuration': cfg, 'representation': rep,
                                     'pair_count': len(vectors), 'width_count': values.shape[1],
                                     'minimum_alpha': float(values.min()), 'maximum_alpha': float(values.max()),
                                     'unique_alpha_values': np.unique(values).tolist(),
                                     'all_pairs_and_widths_same_grid_minimizer': bool(np.all(values == values.flat[0]))})
    result['relay_flush_ok'] = run.flush_ok
    result['shutdown_timeout_seconds'] = run.shutdown_timeout_used
    result['wall_seconds'] = time.perf_counter() - started
    result['status'] = 'passed'
    (args.output / 'results.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'status': result['status'], 'exact_checks': len(result['exact_checks']),
                      'optimum_groups': len(result['grid_optima']), 'wall_seconds': result['wall_seconds'],
                      'relay_connected': result['relay_connected'], 'relay_flush_ok': result['relay_flush_ok']}), flush=True)


if __name__ == '__main__':
    main()

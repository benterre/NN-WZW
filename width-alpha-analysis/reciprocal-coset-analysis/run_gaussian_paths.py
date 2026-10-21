"""Evaluate ordered regulator-removal paths of the actual Gaussian readouts.

Width is removed analytically before this experiment.  This is a regulator
convergence check, not a finite-width simulation or a fitted extrapolation.
Every saved value is obtained from an explicit polynomial and elementary
spectral integrals; continuum targets are evaluated independently afterwards.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import pickle
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
from direct_wzw_progress import progress_run, configuration_presence
from models import build_models, content_hash
from probe_bank import POSITIONS, VALIDATION_POSITIONS, resolve_operator, physical_scale
from shared_coefficients import compile_observable
from gaussian_paths import GaussianReadoutEvaluator
from continuum_checks import continuum_moment


def probes(n):
    """Fixed stress, Cartan and root probes; no tuning from the path results."""
    result = [('J1','J1'), ('J3','J3'), ('T','J3'), ('T','T'),
              ('T','J1','J1'), ('T','J3','J3'), ('T','T','T')]
    if n == 3:
        result += [('J4','J4'), ('J6','J6'), ('J8','J8'), ('T','J8'),
                   ('T','J8','J8'), ('E12','E23','E31')]
    return result


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(model, pattern, cache, manifest):
    """Reuse only verified structural polynomials, never numerical old data."""
    key = (model['id'], ''.join(pattern))
    if key in cache:
        entry = cache[key]
        assert entry['readout_hash'] == model['readout_hash']
        assert sha(entry['path']) == entry['pickle_sha256']
        compiled = pickle.loads(Path(entry['path']).read_bytes())
        origin = {'origin':'verified structural pilot cache', **entry}
    else:
        compiled = compile_observable([resolve_operator(model,label)[0] for label in pattern],
                                      model['lambdas'], sharing='shared',
                                      ghost_convention='draft', scalar_phases='shared')
        origin = {'origin':'fresh actual-readout compilation', 'model':model['id'],
                  'pattern':key[1], 'canonical_products':len(compiled.expression)}
    assert (compiled.sharing, compiled.ghost_convention, compiled.scalar_phases) == ('shared','draft','shared')
    assert compiled.insertions == len(pattern)
    origin['scale'] = math.prod(resolve_operator(model,label)[1] for label in pattern)
    manifest.append(origin)
    return compiled, origin['scale']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--epsilon',type=float,nargs='+',default=[.2,.08,.03,.01,.003])
    parser.add_argument('--regulators',nargs='+',default=['exponential','smooth-ir','symmetric'])
    parser.add_argument('--models',nargs='+',default=['A23','B23','A32','B32'])
    parser.add_argument('--orders',type=int,nargs=2,default=[24,40])
    parser.add_argument('--require-relay',action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    all_models = build_models()
    models = {key:all_models[key] for key in args.models}
    geometries = {'observation':POSITIONS[0], 'fresh_validation':VALIDATION_POSITIONS[0]}
    protocol = {'models':args.models,'epsilon':args.epsilon,'regulators':args.regulators,
        'orders':args.orders,'alpha':0.,'width':'infinity taken analytically before regulator path',
        'ir':'min(0.03,epsilon/100)','uv':'60/epsilon','tail_factor':60,
        'geometries':{name:[[z.real,z.imag] for z in positions] for name,positions in geometries.items()},
        'probes':{key:probes(model['n']) for key,model in models.items()},
        'law':'draft asymmetric ghosts; common W and common scalar phase; amplitudes independent by species',
        'estimator':'analytic amplitudes, phases and angles; finite-endpoint radial quadrature; Gaussian Wick only after width removal',
        'readout_hashes':{key:model['readout_hash'] for key,model in models.items()},
        'metric':'abs(complex error * fixed engineering scale)/sqrt(2); no fitted scale',
        'refinement':'absolute coarse/fine difference is an empirical integration indicator, not a rigorous error bound',
        'source_hashes':{path.name:sha(path) for path in [Path(__file__),HERE/'models.py',HERE/'gaussian_paths.py',
                       HERE/'shared_coefficients.py',HERE/'continuum_checks.py',HERE/'probe_bank.py',HERE.parent/'spectral.py']}}
    protocol['hash'] = content_hash(protocol)
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n',encoding='utf-8')
    cache_entries = json.loads((HERE/'compiled_pilot_cache_manifest.json').read_text(encoding='utf-8'))
    cache = {(entry['model'],entry['pattern']):entry for entry in cache_entries}
    result = {'protocol_hash':protocol['hash'],'configuration_present':configuration_presence(),'rows':[]}
    arrays, compiled, manifest = {}, {}, []
    start = time.perf_counter()
    def save():
        (args.output/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        np.savez_compressed(args.output/'values.npz',**arrays)
        (args.output/'compiled_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    with progress_run('Reciprocal cosets: regulator removal',
          'Actual Gaussian polynomial readouts, three regulators and fresh insertion checks',
          require_connected=args.require_relay,close_timeout=5) as progress:
        result['relay_connected'] = progress.wait_connected(timeout=10)
        with progress.task('Verify and compile fixed probes',total=sum(len(probes(m['n'])) for m in models.values()),unit='probes') as task:
            for key,model in models.items():
                for pattern in probes(model['n']):
                    compiled[key,pattern] = prepare(model,pattern,cache,manifest)
                    task.advance()
        total = len(args.regulators)*len(args.epsilon)*len(geometries)*len(args.orders)
        with progress.task('Ordered regulator path',total=total,unit='cells') as task:
            for regulator in args.regulators:
                for epsilon in args.epsilon:
                    for geometry,positions in geometries.items():
                        values = {}
                        for order in args.orders:
                            evaluator = GaussianReadoutEvaluator(positions,ir=min(.03,epsilon/100),
                                uv=60/epsilon,epsilon=epsilon,regulator=regulator,order=order)
                            for key,model in models.items():
                                for pattern in probes(model['n']):
                                    expression,scale = compiled[key,pattern]
                                    values[key,pattern,order] = evaluator.evaluate(expression)*scale
                            task.advance()
                        for key,model in models.items():
                            for pattern in probes(model['n']):
                                coarse,fine = (values[key,pattern,order] for order in args.orders)
                                target = continuum_moment(model,pattern,positions[:len(pattern)])
                                factor = abs(physical_scale(pattern,positions))/math.sqrt(2)
                                error = abs(fine-target)
                                refinement = abs(fine-coarse)
                                name = f'{key}_{regulator}_{geometry}_eps{epsilon:g}_{"".join(pattern)}'
                                arrays[name] = np.array([coarse,fine,target])
                                result['rows'].append({'model':key,'pattern':''.join(pattern),'operators':pattern,
                                    'regulator':regulator,'epsilon':epsilon,'geometry':geometry,
                                    'coarse':[coarse.real,coarse.imag],'fine':[fine.real,fine.imag],
                                    'target':[target.real,target.imag],'absolute_complex_error':error,
                                    'scaled_realified_error':error*factor,
                                    'relative_error':error/abs(target) if abs(target)>1e-14 else None,
                                    'empirical_refinement_indicator':refinement,
                                    'scaled_refinement_indicator':refinement*factor,
                                    'engineering_scale_magnitude':factor})
                        save()
    result['relay_flush_ok'] = progress.flush_ok
    result['relay_shutdown_timeout'] = progress.shutdown_timeout_used
    result['seconds'] = time.perf_counter()-start
    result['worst_scaled_refinement'] = max(row['scaled_refinement_indicator'] for row in result['rows'])
    result['max_error_at_smallest_epsilon'] = {
        regulator:max(row['scaled_realified_error'] for row in result['rows']
                      if row['regulator']==regulator and row['epsilon']==min(args.epsilon))
        for regulator in args.regulators}
    save()
    print(json.dumps({key:result[key] for key in ['seconds','relay_connected','relay_flush_ok',
                                                'worst_scaled_refinement','max_error_at_smallest_epsilon']}))


if __name__ == '__main__':
    main()

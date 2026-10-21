"""Distance curves from literal finite frequency/phase banks.

Gaussian amplitudes are integrated exactly, conditional on each sampled bank.
The remaining frequency/phase Monte Carlo is an unbiased estimator of the
finite readout mean. It is NOT a collection of raw network-law samples.
Every same-insertion kernel is retained. Continuum and regulated Gaussian
curves are separate references, never inputs to the finite estimator.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import shutil
import sys
import time

if __name__ == '__main__':
    for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[variable] = '1'

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE.parent))
from direct_wzw_progress import progress_run
from spectral import SpectralLaw
from models import build_models, content_hash
from run_gaussian_paths import prepare
from conditional_polynomial_audit import collect
from gaussian_paths import GaussianReadoutEvaluator
from continuum_checks import continuum_moment

PATTERNS = [('J3', 'J3'), ('T', 'T'), ('T', 'J3', 'J3'), ('T', 'T', 'T')]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def draw_bank(law, width, samples, rng):
    """The p0=1 common-W/common-phase bank; amplitudes have been integrated."""
    radius = law.draw_radii(rng, (samples, width))
    theta = rng.uniform(0, 2 * np.pi, radius.shape)
    eta = rng.uniform(0, 2 * np.pi, radius.shape)
    return radius, theta, eta


def conditional_kernels(bank, law, positions, keys):
    """Exact scalar S, ghost G=Cqq=-Cpp, and H=Cpq=-Cqp covariances.

    The fixed polynomial compiler has already contracted independent amplitude
    species and included their scalar lambda factors. Equal numerical kernels
    across species do not identify those independent Gaussian amplitudes.
    """
    radius, theta, eta = bank
    width = radius.shape[1]
    frequency = radius * np.exp(1j * theta)
    argument = 2 * np.real(frequency[:, :, None] * np.asarray(positions)[None, None, :])
    scalar_atoms = {atom for key in keys if key[0] == 'S' for atom in key[1:]}
    scalar = {}
    for derivative, insertion in scalar_atoms:
        scalar[derivative, insertion] = (
            -2j * np.sqrt(law.L / width) * radius ** (-law.alpha)
            * frequency ** (derivative + 1)
            * np.cos(argument[:, :, insertion] + eta + (derivative + 1) * np.pi / 2)
        )
    prefactor_squared = 2 * law.L / width * radius ** (1 - 2 * law.alpha) * np.exp(1j * theta)
    answer = {}
    for key in keys:
        kind, (dl, il), (dr, ir) = key
        if kind == 'S':
            value = scalar[dl, il] * scalar[dr, ir]
        elif kind == 'G':
            value = prefactor_squared * frequency ** (dl + dr) * np.cos(
                argument[:, :, il] + argument[:, :, ir] + (dl + dr) * np.pi / 2)
        elif kind == 'H':
            value = prefactor_squared * frequency ** (dl + dr) * np.sin(
                argument[:, :, ir] - argument[:, :, il] + (dr - dl) * np.pi / 2)
        else:
            raise ValueError(kind)
        answer[key] = np.sum(value, axis=1)
    return answer


class ConditionalProgram:
    """Evaluate collected exact polynomials, reusing monomial prefixes."""
    def __init__(self, expressions):
        self.expressions = expressions
        monomials = set().union(*(set(poly) for poly in expressions.values()))
        self.prefixes = sorted({mon[:length] for mon in monomials
                                for length in range(1, len(mon) + 1)},
                               key=lambda mon: (len(mon), mon))
        self.keys = sorted({key for mon in monomials for key in mon})

    def evaluate(self, kernels):
        shape = next(iter(kernels.values())).shape
        products = {(): np.ones(shape, complex)}
        for mon in self.prefixes:
            products[mon] = products[mon[:-1]] * kernels[mon[-1]]
        values, indicators = {}, {}
        for label, poly in self.expressions.items():
            value = np.zeros(shape, complex)
            magnitude = np.zeros(shape, float)
            for mon, coefficient in poly.items():
                term = coefficient * products[mon]
                value += term
                magnitude += abs(term)
            values[label] = value
            # A partial outer-polynomial summation indicator. Kernel formation
            # and feature-reduction errors are not included, so this is not a
            # conservative total arithmetic or integration bound.
            indicators[label] = 8 * np.finfo(float).eps * (len(poly) + 1) * magnitude
        return values, indicators


def sample_summary(draws):
    n = len(draws)
    mean = draws.mean(axis=0)
    return {
        'mean_real': mean.real.tolist(), 'mean_imag': mean.imag.tolist(),
        'se_real': (draws.real.std(axis=0, ddof=1) / np.sqrt(n)).tolist(),
        'se_imag': (draws.imag.std(axis=0, ddof=1) / np.sqrt(n)).tolist(),
        'complex_variance': np.var(draws, axis=0, ddof=1).tolist(),
        'maximum_absolute_draw': np.max(abs(draws), axis=0).tolist(),
        'quarter_means_real': [v.mean(axis=0).real.tolist() for v in np.array_split(draws, 4)],
        'quarter_means_imag': [v.mean(axis=0).imag.tolist() for v in np.array_split(draws, 4)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--width', type=int, default=4096)
    parser.add_argument('--alpha', type=float, default=0.)
    parser.add_argument('--radii', type=int, default=9)
    parser.add_argument('--reference-points', type=int, default=61)
    parser.add_argument('--pilot-samples', type=int, default=128)
    parser.add_argument('--validation-samples', type=int, default=1024)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--models', nargs='+', default=['A23', 'B23', 'A32', 'B32'])
    parser.add_argument('--patterns', nargs='+', default=['J3J3', 'TT', 'TJ3J3', 'TTT'])
    parser.add_argument('--require-relay', action='store_true')
    args = parser.parse_args()
    if min(args.width, args.radii, args.reference_points, args.batch) < 1:
        parser.error('Widths and grid/batch counts must be positive.')
    if min(args.pilot_samples, args.validation_samples) < 4:
        parser.error('At least four independent banks are required in each split.')
    args.output.mkdir(parents=True, exist_ok=False)
    models = {key: value for key, value in build_models().items() if key in args.models}
    patterns = [pattern for pattern in PATTERNS if ''.join(pattern) in args.patterns]
    if len(models) != len(args.models) or len(patterns) != len(args.patterns):
        parser.error('Unknown model or pattern.')
    law = SpectralLaw(args.alpha, .15, .03, 20., 'smooth-ir', order=32)
    radii = np.linspace(.65, 1.65, args.radii)
    dense = np.linspace(.65, 1.65, args.reference_points)
    protocol = {
        'law': asdict(law), 'p0': 1., 'width_m': args.width,
        'models': list(models), 'patterns': patterns,
        'positions': '(r,0,-0.8*r), truncated to the insertion count',
        'radii': radii.tolist(), 'reference_radii': dense.tolist(),
        'pilot_samples': args.pilot_samples, 'validation_samples': args.validation_samples,
        'pilot_seed': 2026101311, 'validation_seed': 2026101312, 'batch': args.batch,
        'internal_law': 'draft asymmetric ghosts; common W and common uniform scalar phase; independent amplitude species',
        'estimator': 'exact conditional Gaussian-amplitude mean; literal independent frequency/phase banks; no Gaussianization of the finite ensemble',
        'coupling': 'common random numbers across models/probes/radii at equal m; B23/B32 use the same parent bank',
        'uncertainty': 'ordinary componentwise sample SE across independent conditional banks; does not certify unobserved tails or raw-network variance',
        'roundoff_indicator_scope': 'partial outer-polynomial summation only; excludes kernel formation and feature reduction',
        'reference_scope': 'continuum CFT and own regulated infinite-width polynomial expectation; neither is a finite-width prediction',
        'readout_hashes': {key: model['readout_hash'] for key, model in models.items()},
        'source_hashes': {path.name: digest(path) for path in [Path(__file__), HERE/'models.py',
            HERE/'conditional_polynomial_audit.py', HERE/'shared_coefficients.py', HERE.parent/'spectral.py']},
    }
    protocol['hash'] = content_hash(protocol)
    (args.output/'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n', encoding='utf-8')
    source_directory = args.output/'source'
    source_directory.mkdir()
    for filename in protocol['source_hashes']:
        source = HERE.parent/filename if filename == 'spectral.py' else HERE/filename
        shutil.copy2(source, source_directory/filename)
    cache = {(e['model'], e['pattern']): e for e in json.loads(
        (HERE/'compiled_pilot_cache_manifest.json').read_text(encoding='utf-8'))}
    compiled, expressions, compilation = {}, {}, []
    arrays = {'radii': radii, 'reference_radii': dense}
    result = {'protocol_hash': protocol['hash'], 'sampling': {}, 'status': 'running'}
    started = time.perf_counter()

    def save():
        np.savez_compressed(args.output/'values.npz', **arrays)
        (args.output/'results.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')

    with progress_run('Reciprocal cosets: conditional distance curves',
          'Literal common-frequency banks, exact amplitudes and independent validation seeds',
          require_connected=args.require_relay, close_timeout=5) as progress:
        result['relay_connected'] = progress.wait_connected(timeout=10)
        with progress.task('Collect exact readouts', total=len(models)*len(patterns), unit='probes') as bar:
            for model_id, model in models.items():
                for pattern in patterns:
                    label = model_id+'_'+''.join(pattern)
                    expression, factor = prepare(model, pattern, cache, compilation)
                    compiled[label] = expression, factor
                    expressions[label] = {mon: factor*complex(float(c[0]), float(c[1]))
                                           for mon, c in collect(expression).items()}
                    bar.advance()
        (args.output/'compiled_manifest.json').write_text(json.dumps(compilation, indent=2)+'\n', encoding='utf-8')
        (args.output/'conditional_polynomials.pkl').write_bytes(pickle.dumps(expressions, protocol=5))
        result['conditional_polynomial_sha256'] = digest(args.output/'conditional_polynomials.pkl')
        program = ConditionalProgram(expressions)
        result['kernel_count'] = len(program.keys)
        result['prefix_count'] = len(program.prefixes)
        for split, count in [('pilot', args.pilot_samples), ('validation', args.validation_samples)]:
            rng = np.random.default_rng(protocol[split+'_seed'])
            samples = {label: [] for label in expressions}
            floors = {label: [] for label in expressions}
            with progress.task(split+' frequency/phase banks', total=math.ceil(count/args.batch), unit='batches') as bar:
                for offset in range(0, count, args.batch):
                    bank = draw_bank(law, args.width, min(args.batch, count-offset), rng)
                    batch_values = {label: [] for label in expressions}
                    batch_floors = {label: [] for label in expressions}
                    for radius in radii:
                        kernels = conditional_kernels(bank, law, (radius, 0., -.8*radius), program.keys)
                        values, indicators = program.evaluate(kernels)
                        for label in expressions:
                            batch_values[label].append(values[label])
                            batch_floors[label].append(indicators[label])
                    for label in expressions:
                        samples[label].append(np.stack(batch_values[label], axis=1))
                        floors[label].append(np.stack(batch_floors[label], axis=1))
                    bar.advance()
            for label in expressions:
                draws = np.concatenate(samples[label])
                arrays[split+'_'+label] = draws
                arrays[split+'_'+label+'_roundoff'] = np.concatenate(floors[label])
                result['sampling'][split+'_'+label] = sample_summary(draws)
            save()
        # Reference evaluation follows the frozen estimator; reference values
        # cannot influence compilation, finite samples, or sample selection.
        with progress.task('Independent reference curves', total=len(dense), unit='radii') as bar:
            references = {label: [] for label in expressions}
            targets = {label: [] for label in expressions}
            for radius in dense:
                positions = (radius, 0., -.8*radius)
                evaluator = GaussianReadoutEvaluator(positions, ir=law.ir, uv=law.uv,
                    epsilon=law.epsilon, regulator=law.regulator, order=40)
                for model_id, model in models.items():
                    for pattern in patterns:
                        label = model_id+'_'+''.join(pattern)
                        expression, factor = compiled[label]
                        references[label].append(evaluator.evaluate(expression)*factor)
                        targets[label].append(continuum_moment(model, pattern, positions[:len(pattern)]))
                bar.advance()
            for label in expressions:
                arrays['gaussian_'+label] = np.array(references[label])
                arrays['continuum_'+label] = np.array(targets[label])
        save()
    result.update(status='complete', seconds=time.perf_counter()-started,
                  relay_flush_ok=progress.flush_ok)
    save()
    print(json.dumps({key: result[key] for key in ('status','seconds','relay_connected','relay_flush_ok')}))


if __name__ == '__main__':
    main()

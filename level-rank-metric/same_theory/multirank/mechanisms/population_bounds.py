"""Analytic population response-loss bounds for the retained finite-law fits.

CPU only. This evaluates proven inequalities in floating arithmetic; it is not
an interval verification of training. The parameter rounding enclosure is an
explicit additional assumption, recorded in the result.
"""
import argparse
import hashlib
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import roots_hermitenorm

from run_mechanisms import HERE, progress_run
sys.path.insert(0, str(HERE.parent / 'learning'))
from finite_fields import Law, amplitude_basis, models_with_stress

ROUNDING_RADIUS = 1e-14


def basis_constants():
    c1 = np.exp(-.5)
    c2 = 2*np.exp(-2.)
    v1 = (1-np.exp(-2.))/2-c1*c1
    cov = (np.exp(-.5)-np.exp(-4.5))/2-c1*c2
    h = cov/v1
    v2 = (1-np.exp(-8.))/2-c2*c2-cov*cov/v1
    slopes = np.array([c1/np.sqrt(v1), abs(-c2+h*c1)/np.sqrt(v2)])
    constants = np.array([1/np.sqrt(v1), (1+abs(h))/np.sqrt(v2)])
    lipschitz = np.array([(1+c1)/np.sqrt(v1),
                         (2+abs(h)+abs(-c2+h*c1))/np.sqrt(v2)])
    return slopes, constants, lipschitz


def amplitude_envelopes(q, tau):
    slopes, constants, lipschitz = basis_constants()
    gaussian_norm = math.prod(range(1, q, 2))**(1/q)
    bnorm = slopes*gaussian_norm+constants
    value = gaussian_norm+np.dot(tau, bnorm)
    grad = bnorm+tau*value
    lip_value = 1+np.dot(tau, lipschitz)
    lip_grad = lipschitz+tau*lip_value
    return value, grad, lip_value, lip_grad


def output_bounds(model, law, alphas, m, tau, method):
    """Return four output-by-four-parameter L2 gradient upper bounds."""
    @lru_cache(None)
    def field(key, q):
        kind, _, d = key
        offset = 0 if kind == 's' else 2
        alpha = alphas[offset//2]
        power = d+(1 if kind == 's' else .5)-alpha
        radial_max = law.p0**alpha*max(law.ir**power, law.uv**power)
        base = (2 if kind == 's' else np.sqrt(2))*np.sqrt(law.L(alpha))*radial_max
        value, grad, lip_value, lip_grad = amplitude_envelopes(q, tau[offset:offset+2])
        # For a ghost neuron, the two real amplitudes have relative +/-i.
        # |c cos(u)-i b sin(u)|^2=c^2 cos(u)^2+b^2 sin(u)^2.
        # Minkowski in L^(q/2) bounds its Lq norm by the common amplitude
        # norm, before the outer sum over m neurons. No extra sqrt(2).
        v = np.sqrt(m)*base*value
        g = np.sqrt(m)*base*grad
        if method == 'concentration':
            # All scalar/ghost amplitude combinations are conditionally centered.
            # Gaussian concentration, integrated using E|X|^q=integral q t^(q-1)P.
            cq = (2**(q/2+1)*math.gamma(q/2+1))**(1/q)
            cv = cq*base*lip_value
            cg = cq*base*lip_grad
            if q == 2:
                # Orthonormal amplitude basis: value variance=1; gradient variance<=1.
                cv = base
                cg = np.full(2, base)
            v = min(v, cv)
            g = np.minimum(g, cg)
        fullg = np.zeros(4)
        fullg[offset:offset+2] = g
        return v, fullg

    result = []
    for op in [*model['currents'], model['stress']]:
        gradient = np.zeros(4)
        for mon, coefficient in op.items():
            degree = len(mon)
            if degree == 0:
                continue
            bounds = [field(f, 2*degree) for f in mon]
            for index, (_, g) in enumerate(bounds):
                gradient += abs(coefficient)*g*math.prod(v for j,(v,_) in enumerate(bounds) if j != index)
        result.append(gradient)
    return np.asarray(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default=str(HERE.parent/'learning/production_v2'))
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    source, output = Path(args.input), Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    protocol = json.loads((source/'protocol.json').read_text())
    fits = json.loads((source/'results.json').read_text())['runs']
    teacher = np.asarray(protocol['teacher'])
    law = Law(**protocol['law'])
    m = protocol['width_per_pool']
    models = models_with_stress()
    result = {'input_results_sha256': hashlib.sha256((source/'results.json').read_bytes()).hexdigest(),
              'input_protocol_sha256': hashlib.sha256((source/'protocol.json').read_bytes()).hexdigest(),
              'rounding_radius_assumption': ROUNDING_RADIUS,
              'interpretation': 'Analytic population inequalities evaluated in floating arithmetic; not interval-certified training; rounding enclosure assumed.',
              'loss': 'Population expectation of equally weighted squared complex errors of three currents and unchanged full stress at shared input randomness.',
              'position_scope': 'Uniform for all finite complex positions because all trigonometric arguments are real.',
              'runs': []}
    selected = [fit for fit in fits if fit['algorithm'] == 'preconditioned']
    with progress_run('Finite WZW population response bounds',
                      'Analytic finite-law envelopes and recovered-parameter population loss', close_timeout=10) as run:
        result['connected'] = run.wait_connected(10)
        # A separate exact Gaussian quadrature sanity check of the sine-basis covariance.
        x,w = roots_hermitenorm(100)
        basis = amplitude_basis(x)
        result['basis_Gram_max_error'] = float(np.max(abs((basis*w)@basis.T/np.sqrt(2*np.pi)-np.eye(3))))
        assert result['basis_Gram_max_error'] < 2e-13
        with run.task('Population bounds', total=len(selected), unit='fits') as task:
            cache = {}
            for fit in selected:
                theta = np.asarray(fit['parameters'])
                assert np.max(abs(theta))+ROUNDING_RADIUS < .15
                delta = float(np.linalg.norm(theta-teacher))
                record = {k:fit[k] for k in ['model','arm','repetition','alpha_scalar','alpha_ghost','final_fresh_loss']}
                record['reported_parameter_error_norm'] = delta
                record['assumed_parameter_error_radius'] = delta+ROUNDING_RADIUS
                for box, tau in [('full_box',np.full(4,.15)),
                                 ('segment_box',np.maximum(abs(theta),abs(teacher))+ROUNDING_RADIUS)]:
                    for method in ['minkowski','concentration']:
                        key = (fit['model'],fit['alpha_scalar'],fit['alpha_ghost'],tuple(tau),method)
                        if key not in cache:
                            cache[key] = output_bounds(models[fit['model']],law,
                                  (fit['alpha_scalar'],fit['alpha_ghost']),m,tau,method)
                        grad = cache[key]
                        sector = (delta+ROUNDING_RADIUS)**2*np.sum(grad**2,axis=1)*(1+1e-10)
                        record[box+'_'+method] = {'gradient_L2_bounds':grad.tolist(),
                                   'per_output_population_loss_bound':sector.tolist(),
                                   'population_loss_bound':float(np.mean(sector))}
                result['runs'].append(record)
                task.advance()
    result['flush'] = run.flush_ok
    result['summary'] = []
    for name in models:
        for arm in sorted({r['arm'] for r in result['runs'] if r['model']==name}):
            rows = [r for r in result['runs'] if r['model']==name and r['arm']==arm]
            item = {'model':name,'arm':arm,'fits':len(rows),
                    'max_parameter_error':max(r['reported_parameter_error_norm'] for r in rows)}
            for box in ['full_box','segment_box']:
                for method in ['minkowski','concentration']:
                    item[box+'_'+method+'_max_bound'] = max(r[box+'_'+method]['population_loss_bound'] for r in rows)
            result['summary'].append(item)
    (output/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'connected':result['connected'],'flush':result['flush'],'summary':result['summary']},indent=2))


if __name__ == '__main__':
    main()

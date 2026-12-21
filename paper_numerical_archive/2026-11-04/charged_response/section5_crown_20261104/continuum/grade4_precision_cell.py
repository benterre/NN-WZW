"""One frozen D4 actual-neural expectation cell; no new learning or fitting."""
from pathlib import Path
from functools import lru_cache
from itertools import product
from math import comb
import datetime
import hashlib
import json
import math
import time

import numpy as np

from angular_moment_provider import AngularMomentProvider

ROOT = Path(__file__).resolve().parent
POLY = ROOT.parent/'audit/GRADE4_MODE_POLYNOMIALS.npz'
META = ROOT.parent/'audit/GRADE4_POLYNOMIAL_EXTRACTION.json'
REF = ROOT.parents[1]/'section5_finite_neural_20261104/identification/finitegrade_frozen/REFERENCE.npz'


class MultisetMoments(AngularMomentProvider):
    """Distinguished-slot exact collision recurrence, as in ../moments/."""
    @lru_cache(None)
    def empirical(self, counts, width):
        degree = sum(counts)
        if degree == 0:
            return 1.
        if width == 0:
            return 0.
        first = next(i for i, n in enumerate(counts) if n)
        result = 0.
        ranges = [range(1 if i == first else 0, n+1)
                  for i, n in enumerate(counts)]
        for block in product(*ranges):
            if int(np.dot(block, self.harmonics)):
                continue
            moment = self.moment_counts(block)
            if moment == 0.:
                continue
            ways = math.prod(comb(n-(i == first), b-(i == first))
                             for i, (n, b) in enumerate(zip(counts, block)))
            rest = tuple(n-b for n, b in zip(counts, block))
            size = sum(block)
            factor = width**(1-size)*((width-1)/width)**(degree-size)
            result += ways*factor*moment*self.empirical(rest, width-1)
        return float(result)


def coefficients(data, means=None, moments=None, L=None):
    out = {}
    for side in ['su2_3', 'su3_2']:
        channels = []
        for c in range(2):
            grades = []
            for n in range(5):
                ex = data[f'{side}_c{c}_n{n}_exponents']
                co = data[f'{side}_c{c}_n{n}_coefficients']
                if means is not None:
                    vals = np.prod(means[None, :]**ex, axis=1)
                else:
                    vals = np.array([moments.empirical(tuple(map(int, e)), L)
                                     for e in ex])
                grades.append(vals@co)
            channels.append(grades)
        out[side] = np.array(channels)
    return out


def response(data, side, coef, xs, degree):
    raw = []
    for c in range(2):
        alpha = float(data[f'{side}_c{c}_alpha'])
        powers = np.array([[x**(alpha+n) for n in range(degree+1)] for x in xs])
        raw.append(powers@coef[c, :degree+1])
    return np.array(raw).transpose(1, 2, 0)


def main():
    start = time.perf_counter()
    variables = tuple(tuple(p) for p in json.loads(META.read_text())['variables'])
    eps = .001
    L = 2097152
    protocol = {
        'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'status': 'Frozen before the new D4 precision-cell outcome; earlier D2/D3 results known',
        'epsilon': eps, 'L': L, 'alpha': .5, 'R': 1., 'S': .5,
        'lower': eps**2, 'upper': (math.log(32)-3*math.log(eps))/eps,
        'depths_compared': [2, 3, 4], 'quadrature_orders': [16, 24],
        'domain': 'Unchanged prior 34 sampled cross-ratios in [.1,.4], x0=.2',
        'normalization': 'Separate fixed CAR physical-state normalizer at each grade, no native or KZ fit',
        'metric': 'Full response aggregate RRMS and maximum sampled-node relative Frobenius error to KZ',
        'scope': 'Exact finite-L mean via full collision recurrence; no bank concentration or continuous-domain claim',
        'variables': variables,
        'dependencies': {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in [Path(__file__), POLY, META, REF,
                                   ROOT/'angular_moment_provider.py']}}
    freeze = ROOT/'GRADE4_PROTOCOL.json'
    if freeze.exists():
        raise RuntimeError('Preserve frozen run; create a new version for any rerun')
    freeze.write_text(json.dumps(protocol, indent=2)+'\n')
    data = np.load(POLY)
    ref = np.load(REF)
    xs = ref['x']
    common = dict(variables=variables, epsilon=eps, lower=protocol['lower'],
                  upper=protocol['upper'], R=1., S=.5)
    a = MultisetMoments(order=16, **common)
    b = MultisetMoments(order=24, **common)
    ca, cb = coefficients(data, moments=a, L=L), coefficients(data, moments=b, L=L)
    car = coefficients(data, means=np.array([float(n == k) for n, k in variables]))
    mean = coefficients(data, means=np.array([b.moment((i,))
                                            for i in range(len(variables))]))
    arrays = {'x': xs}
    rows = []
    for side, prefix in [('su2_3', 'source'), ('su3_2', 'target')]:
        kz = ref[prefix+'_KZ']
        quad = float(abs(ca[side]-cb[side]).max())
        assert quad < 1e-9*max(1., float(abs(cb[side]).max()))
        arrays[side+'_coefficients'] = cb[side]
        for D in [2, 3, 4]:
            norm = np.linalg.inv(response(data, side, car[side], [.2], D)[0])
            actual = response(data, side, cb[side], xs, D)@norm
            canonical = response(data, side, car[side], xs, D)@norm
            gaussian = response(data, side, mean[side], xs, D)@norm
            den = np.linalg.norm(kz)
            arrays[f'{side}_D{D}_response'] = actual
            arrays[f'{side}_D{D}_CAR'] = canonical
            arrays[f'{side}_D{D}_normalizer'] = norm
            row = dict(side=side, depth=D,
                       grade_RRMS=float(np.linalg.norm(canonical-kz)/den),
                       regulator_RRMS=float(np.linalg.norm(gaussian-canonical)/den),
                       width_RRMS=float(np.linalg.norm(actual-gaussian)/den),
                       total_RRMS=float(np.linalg.norm(actual-kz)/den),
                       max_node_relative=max(float(np.linalg.norm(u-v)/np.linalg.norm(v))
                                             for u, v in zip(actual, kz)),
                       quad16vs24_coefficient_max=quad)
            rows.append(row)
            print(row, flush=True)
            if D == 3:
                previous = np.load(ROOT/'GRADE3_RESPONSES.npz')
                err = float(abs(actual-previous[f'eps0.001_L{L}_{side}']).max())
                assert err < 1e-11, (side, 'independent-D3-overlap', err)
                row['previous_grade3_max_overlap_error'] = err
    arrays.update(P=ref['P'], P0=ref['P0'])
    np.savez(ROOT/'GRADE4_RESPONSES.npz', **arrays)
    results = dict(status='COMPLETED_FROZEN_CELL', protocol=protocol, rows=rows,
                   one_feature_cache=len(b.cache),
                   empirical_cache=MultisetMoments.empirical.cache_info()._asdict(),
                   elapsed_seconds=time.perf_counter()-start,
                   caveat='Quadrature refinement and KZ comparison numerically validated, not interval certified')
    (ROOT/'GRADE4_RESULTS.json').write_text(json.dumps(results, indent=2)+'\n')


if __name__ == '__main__':
    main()

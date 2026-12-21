#!/usr/bin/env python3
"""Primary-level gating diagnostic for ML2 (exploratory, descriptive, no verdicts).

ML1 halted at ML1B because the semantic quotient collapses the architecture-induced
kernel to a constant. This asks the prior question: at the PRIMARY level, where
K_primary has full rank N-1, do dual sides differ measurably in learning
complexity at all?

There is no bridge at the primary level -- dual partners have different numbers of
primaries (4 vs 6, 7 vs 21) -- so no paired like-for-like comparison exists. The
diagnostic therefore uses intensive, dimension-free measures on two canonical
bridge-free targets defined on every theory's own primaries: the conformal weight
and the quantum dimension.

Exploratory only. No campaign verdict is issued from this script.
"""
import sys, itertools, json
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))
import numpy as np
from nnwzw.geometry import primary_kernel as PK
from nnwzw.levelrank import backend as BK

ALL = [(2,3),(2,4),(2,5),(3,2),(3,4),(4,2),(4,3),(5,2),(2,6),(6,2)]
DUALS = list(BK.CERTIFIED_PAIRS) + [('SU(2)_6 <-> SU(6)_2',(2,6),(6,2))]
RIDGE = 1e-8          # frozen, single rule, applied identically everywhere
MAXSUB = 4000

def targets(n, k):
    """Canonical, bridge-free targets defined on every theory's own primaries."""
    th = BK.load_backend()._load_theory(n, k)
    parts = [tuple(p) for p in th.parts]
    h = np.array([PK.sugawara_weight(n, k, p) for p in parts])
    d = np.array([float(th.qdim[p]) for p in parts])
    return {'conformal_weight': h, 'quantum_dimension': d}

def fit(Ktr, ytr):
    """KRR with CENTERED target and an unpenalised intercept.

    A linear kernel's RKHS contains no constant function, so without this the
    predictor is forced through the origin and every score is dominated by the
    offset rather than by the geometry.
    """
    mu = ytr.mean()
    a = np.linalg.solve(Ktr + RIDGE*np.eye(len(ytr)), ytr - mu)
    return a, mu

def diagnostics(n, k):
    r = PK.primary_kernel(n, k)
    K = r['K_primary']; m = r['n_primaries']
    ev = np.sort(np.linalg.eigvalsh((K+K.T)/2))[::-1]
    pos = ev[ev > 1e-10*max(1.0, ev.max())]
    out = {'theory': r['theory'], 'N': n, 'K_level': k, 'n_primaries': m,
           'rank': r['rank'],
           'effective_rank': float(pos.sum()**2/ (pos**2).sum()),
           'spectral_entropy': float(-(pos/pos.sum() @ np.log(pos/pos.sum()))),
           'trace': float(np.trace(K))}
    # projection onto RKHS + constants (the model class actually used)
    U = np.linalg.eigh((K+K.T)/2)[1][:, ev > 1e-10*max(1.0, ev.max())]
    B = np.hstack([np.ones((m,1)), U])
    P = B @ np.linalg.pinv(B)
    for name, f in targets(n, k).items():
        fc = f - f.mean()
        resid = float(np.linalg.norm(f - P@f)/np.linalg.norm(fc))
        ff = np.outer(fc, fc)
        align = float((K*ff).sum()/(np.linalg.norm(K)*np.linalg.norm(ff)))
        rkhs = float(fc @ np.linalg.pinv(K) @ fc) / float(fc @ fc)
        out[f'{name}__rel_projection_residual'] = resid
        out[f'{name}__alignment'] = align
        out[f'{name}__normalized_rkhs_norm'] = rkhs
    return out

def learning_curve(n, k, target):
    r = PK.primary_kernel(n, k); K = r['K_primary']; m = r['n_primaries']
    f = targets(n, k)[target]
    scale = np.abs(f - f.mean()).mean()      # relative MAE denominator
    rng = np.random.default_rng(20260912)
    curve = []
    for ntr in range(2, m):
        combos = list(itertools.combinations(range(m), ntr))
        exhaustive = len(combos) <= MAXSUB
        if not exhaustive:
            combos = [tuple(sorted(rng.choice(m, ntr, replace=False)))
                      for _ in range(MAXSUB)]
        errs = []
        for tr in combos:
            te = [i for i in range(m) if i not in tr]
            if not te: continue
            tr = list(tr)
            a, mu = fit(K[np.ix_(tr,tr)], f[tr])
            pred = K[np.ix_(te,tr)] @ a + mu
            errs.append(np.abs(pred - f[te]).mean())
        curve.append({'n_train': ntr, 'train_fraction': ntr/m,
                      'rel_MAE': float(np.mean(errs)/scale),
                      'rel_MAE_std': float(np.std(errs)/scale),
                      'exhaustive': exhaustive, 'n_subsets': len(combos)})
    return curve

print('='*86)
print('PRIMARY-LEVEL DIAGNOSTICS  (intensive / dimension-free)')
print('='*86)
rows = [diagnostics(*t) for t in ALL]
print(f"{'theory':<10}{'nprim':>6}{'rank':>5}{'effrank':>9}{'h:resid':>9}{'h:align':>9}"
      f"{'h:RKHS':>10}{'d:resid':>9}{'d:align':>9}{'d:RKHS':>10}")
for r in rows:
    print(f"{r['theory']:<10}{r['n_primaries']:>6}{r['rank']:>5}{r['effective_rank']:>9.3f}"
          f"{r['conformal_weight__rel_projection_residual']:>9.4f}"
          f"{r['conformal_weight__alignment']:>9.4f}"
          f"{r['conformal_weight__normalized_rkhs_norm']:>10.3f}"
          f"{r['quantum_dimension__rel_projection_residual']:>9.4f}"
          f"{r['quantum_dimension__alignment']:>9.4f}"
          f"{r['quantum_dimension__normalized_rkhs_norm']:>10.3f}")


print()
print('='*86)
print('LEARNING CURVES, conformal weight, B12 block (relative MAE vs train fraction)')
print('='*86)
B12=[(2,6),(6,2),(3,4),(4,3)]
curves={}
for t in B12:
    curves[t]=learning_curve(*t,'conformal_weight')
    ex=all(c['exhaustive'] for c in curves[t])
    print('  %-9s n_prim %2d  exhaustive: %s'%(f'SU({t[0]})_{t[1]}',
          PK.primary_kernel(*t)['n_primaries'], ex))
print()
grid=[0.3,0.5,0.7,0.9]
print(f"{'theory':<10}"+"".join(f"{'f='+str(g):>12}" for g in grid))
interp={}
for t in B12:
    fr=[c['train_fraction'] for c in curves[t]]; er=[c['rel_MAE'] for c in curves[t]]
    vals=[float(np.interp(g,fr,er)) for g in grid]
    interp[t]=vals
    print(f"{f'SU({t[0]})_{t[1]}':<10}"+"".join(f"{v:>12.4f}" for v in vals))
print()
print('within-pair learning-curve discrepancy (mean |rel_MAE_A - rel_MAE_B| over grid):')
import itertools as it
for a,b in it.combinations(B12,2):
    dual={a,b} in [{(2,6),(6,2)},{(3,4),(4,3)}]
    d=float(np.mean([abs(x-y) for x,y in zip(interp[a],interp[b])]))
    print('  %-9s|%-9s %-8s Delta_learn = %.4f'%(
        f'SU({a[0]})_{a[1]}',f'SU({b[0]})_{b[1]}','DUAL' if dual else 'control',d))

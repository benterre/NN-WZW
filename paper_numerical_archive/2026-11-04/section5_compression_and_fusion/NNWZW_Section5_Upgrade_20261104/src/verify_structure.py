"""Supplementary algebra verification on saved frames; no new optimization.

Lists every relation, including central targets on structurally vacuous pairs.
The frozen scoring routine's summary is retained and compared, never replaced.
"""
from compression_v2 import *
import itertools

def annihilators(n):
    out = []
    for i in range(n):
        a = np.zeros((2**n, 2**n))
        for mask in range(2**n):
            if mask & (1 << i):
                a[mask ^ (1 << i), mask] = (-1)**((mask & ((1 << i)-1)).bit_count())
        out.append(a)
    return out

ambient = annihilators(6)
qsmall = np.linalg.qr(np.random.default_rng(240411).normal(size=(6,4)))[0]
mixed = [sum(qsmall[i,j]*ambient[i] for i in range(6)) for j in range(4)]
def car_error(ops):
    identity = np.eye(len(ops[0]))
    return max(float(np.max(abs(a@b.T+b.T@a-(identity if i==j else 0))))
               for i,a in enumerate(ops) for j,b in enumerate(ops))
full_error = car_error(mixed)
assert full_error < 1e-12
retained = annihilators(4)
keep = [i for i in range(16) if i.bit_count() <= 1]
truncated_error = car_error([a[np.ix_(keep,keep)] for a in retained])
assert truncated_error > .5
cells = json.loads((ROOT/'scoring/compression_cells.json').read_text())
rows = []
for name, mm, mp in CONFIGS:
    r = ReducedTask(name,mm,mp)
    t = r.task
    full = {(g,p):t.ref.symbol(t.gmats[g],p)
            for g in range(t.alg.dim) for p in range(-t.n_max,t.n_max+1)}
    for cell in [c for c in cells if c['configuration']==f'{name}_m{mm}+{mp}']:
        Q = np.load(ROOT/cell['frame_path'])['Q']
        comp = {key:Q.T@value@Q for key,value in full.items()}
        sea = np.diag([1.]*mm+[0.]*mp); other=np.eye(mm+mp)-sea
        relations = []
        for g,h,p in itertools.product(range(t.alg.dim),range(t.alg.dim),range(1,t.n_max+1)):
            a,b=comp[g,-p],comp[h,p]
            comm=a@b-b@a
            expected=sum((float(v)*comp[c,0] for c,v in t.alg.bracket(g,h)),np.zeros_like(comm))
            den=max(float(abs(comm).max()),float(abs(expected).max()))
            schwinger=float(np.trace(sea@a@other@b)-np.trace(sea@b@other@a))
            central=float(t.level*(-p)*t.alg.trace_form(g,h))
            relations.append({'g':g,'h':h,'modes':[-p,p],
                'structure_max_absolute':float(abs(comm-expected).max()),
                'structure_denominator':den,'structure_vacuous':den<1e-12,
                'structure_relative':None if den<1e-12 else float(abs(comm-expected).max()/den),
                'central_observed':schwinger,'central_target':central,
                'central_absolute':abs(schwinger-central),
                'central_relative':None if abs(central)<1e-12 else abs(schwinger-central)/abs(central),
                'central_zero_target':abs(central)<1e-12})
        structure=max(x['structure_relative'] or 0 for x in relations)
        central=max(x['central_relative'] or 0 for x in relations)
        assert abs(structure-cell['affine']['structure_relative_residual'])<1e-10
        rows.append({'configuration':cell['configuration'],'arm':cell['arm'],'seed':cell['seed'],
                     'structure_relative_max':structure,'central_relative_max_all_pairs':central,
                     'frozen_central_relative_max':cell['affine']['central_relative_residual'],
                     'nonzero_central_relations':sum(not x['central_zero_target'] for x in relations),
                     'relations':relations})
dump(ROOT/'replay/structure.json',{'scope':'post-score verification of all saved frames, not new runs',
     'small_exact_CAR_fixture':{'ambient_modes':6,'retained_modes':4,'full_ambient_Fock_dimension':64,
         'exact_mixed_CAR_max':full_error,'truncated_excitation_dimension':len(keep),
         'truncated_CAR_max':truncated_error},
     'conventions':'entrywise max for affine symbol residuals; mixed (-p,+p); positive p<=n_max; Chevalley generator indices; Schwinger target -level*p*trace_form(g,h)',
     'zero_central_targets':'absolute residual retained; no vacuous relative denominator scored',
     'frames':rows})
print('Independent relation listing complete:',len(rows),'frames;',
      'central range',min(x['central_relative_max_all_pairs'] for x in rows),max(x['central_relative_max_all_pairs'] for x in rows))

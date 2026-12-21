"""Independent actual frequency/Bessel kernel replay for the frozen source bank.
Does not import neural_mode_substitution or use its empirical_modes function.
"""
from pathlib import Path
import json,hashlib
import numpy as np
from scipy.special import jv

ROOT=Path(__file__).resolve().parents[1]
BANKS=ROOT/'identification/highwidth_frozen'
spec=json.loads((BANKS/'PROTOCOL.json').read_text())
seed=spec['seeds'][0];L=spec['width'];reg=spec['regulator']
lo,hi,eps=reg['lower'],reg['upper'],reg['epsilon']
R,S=reg['R'],reg['S']
rng=np.random.default_rng(seed)
a,b=np.exp(-eps*lo),np.exp(-eps*hi)
p=-np.log(a-rng.random(L)*(a-b))/eps
phi=rng.uniform(0,2*np.pi,L)
Z=(a-b)/eps
history=json.loads((BANKS/'RESULTS.json').read_text())
identity=next(row for row in history['rows'] if row['seed']==seed)
assert hashlib.sha256(p.tobytes()).hexdigest()==identity['p_sha256']
assert hashlib.sha256(phi.tobytes()).hexdigest()==identity['phi_sha256']
outer=[jv(n,2*p*R) for n in range(1,4)]
inner=[jv(1-k,2*p*S) for k in range(1,4)]
gamma=np.zeros((3,3),complex)
for ni in range(3):
    n=ni+1
    for ki in range(3):
        k=ki+1
        if (n-k)%2:continue
        # Derived from original U/V even/odd modes with radial factors,
        # after contracting xi/barxi at the same sampled frequency.
        summands=outer[ni]*inner[ki]*np.exp(1j*(k-n)*phi)
        gamma[ni,ki]=(-2*(-1)**n*Z*(1j**(n-k))*R**n*S**(1-k))*np.sum(summands)/L
stored=np.load(BANKS/f'L{L}_seed{seed}.npz')['Gamma']
error=float(abs(gamma-stored).max())
assert error<1e-12
report=dict(status='PASS independent highwidth source-bank feature replay',width=L,seed=seed,
            p_hash_matches=True,angle_hash_matches=True,
            Gamma_max_difference=error,
            real=gamma.real.tolist(),imag=gamma.imag.tolist(),
            no_CAR_or_positive_Gram_imposed=True,
            scope='Independent redraw/hash and direct Bessel angular-pair calculation for one frozen physical bank; not a full independent reconstruction of every Riesz coupling')
(Path(__file__).resolve().parent/'HIGHWIDTH_KERNEL_REPLAY.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))

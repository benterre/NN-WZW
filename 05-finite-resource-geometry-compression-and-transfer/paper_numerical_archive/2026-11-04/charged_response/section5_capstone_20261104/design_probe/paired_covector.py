"""Unknown dual probe inference in the *public* certified KZ systems.

The unknown object is a preparation ell in V_A(x0)^*, not a hidden law or map.
Source scalars are ell.T U_A(x) v. Pairing prepares d=P^-1 ell on B;
target scalars are w.T U_B(x) P^-1 ell. All metadata/transports are public.
No neural charged-correlator identification is assumed.
"""
from pathlib import Path
import sys
import json
import numpy as np
from scipy.integrate import solve_ivp

FROZEN = (Path(__file__).resolve().parent / '../../../section5_compression_and_fusion/NNWZW_Section5_Upgrade_20261104/inputs/NNWZW_Section5_Remediation_20261104/original/cbf98f4')

def load_systems():
    sys.path.insert(0, str(FROZEN))
    from nnwzw.blocks import kz, transport
    ga = [kz.su2_generators(1)] * 2 + [kz.su2_generators(2)] * 2
    gb = [kz.su3_generators(False)] * 2 + [kz.su3_generators(True)] * 2
    a = kz.kz_system(ga, [2, 2, 3, 3], 5)
    b = kz.kz_system(gb, [3, 3, 3, 3], 5)
    p = transport.solve_pairing(a, b)['P']
    for z in [a['residue_0'], a['residue_1'], b['residue_0'], b['residue_1'], p]:
        assert np.max(abs(z.imag)) < 1e-12
    a = {k: np.asarray(a[k]).real for k in ['residue_0', 'residue_1']}
    b = {k: np.asarray(b[k]).real for k in ['residue_0', 'residue_1']}
    return a, b, p.real

def transports(system, xs, x0=.5, rtol=2e-12, atol=2e-14):
    """Dense DOP853 reference with U(x0)=I, solves both directions independently."""
    xs = np.asarray(xs, float)
    if xs.size == 0:
        return np.empty((0,2,2))
    assert np.all((xs > 0) & (xs < 1))
    r0, r1 = system['residue_0'], system['residue_1']
    def rhs(x, y):
        return ((r0 / x + r1 / (x - 1)) @ y.reshape(2, 2)).ravel()
    low, high = min(float(xs.min()), x0), max(float(xs.max()), x0)
    left = solve_ivp(rhs, (x0, low), np.eye(2).ravel(), method='DOP853', rtol=rtol, atol=atol, dense_output=True) if low < x0 else None
    right = solve_ivp(rhs, (x0, high), np.eye(2).ravel(), method='DOP853', rtol=rtol, atol=atol, dense_output=True) if high > x0 else None
    assert (left is None or left.success) and (right is None or right.success)
    return np.stack([(left.sol(x) if x < x0 else right.sol(x) if x > x0 else np.eye(2).ravel()).reshape(2, 2) for x in xs])

def source_design(system, xs, readouts):
    """readouts are initial source vectors v, one per scalar observation."""
    return np.einsum('nij,nj->ni', transports(system, xs), np.asarray(readouts))

def target_design(system, pairing, xs, readouts):
    """readouts are target covectors w, one per scalar observation."""
    return np.einsum('ni,nij,jk->nk', np.asarray(readouts), transports(system, xs), np.linalg.inv(pairing))

def posterior(design, sigma=.05, prior=None):
    prior = np.eye(2) if prior is None else np.asarray(prior)
    design = np.asarray(design).reshape(-1, 2)
    return np.linalg.inv(np.linalg.inv(prior) + design.T @ design / sigma**2)

def predictive_risk(test, covariance):
    return float(np.trace(test @ covariance @ test.T) / len(test))

def expected_risk_misspecified(h_model, h_true, test, sigma=.05, prior=None, true_test=None):
    """Exact squared-error Bayes risk under a possibly wrong pairing model."""
    prior = np.eye(2) if prior is None else np.asarray(prior)
    c = posterior(h_model, sigma, prior)
    gain = test @ c @ h_model.T / sigma**2
    delta = gain @ h_true - (test if true_test is None else true_test)
    return float((np.trace(delta @ prior @ delta.T) + sigma**2 * np.sum(gain**2)) / len(test))

def fixture(output=None):
    a, b, p = load_systems()
    grid = np.linspace(.1, .9, 101)
    ua, ub = transports(a, grid), transports(b, grid)
    f = lambda x: x**(1/6) * (1-x)**(1/3)
    invariant = np.einsum('n,nji,jk,nkl->nil', f(grid)/f(.5), ua, p, ub)
    invariant_error = float(np.max(abs(invariant - p)))
    assert invariant_error < 1e-9
    # Pairing at x0 includes its known line factor. Its overall normalization is declared.
    p0 = f(.5) * p
    refined = transports(a, grid, rtol=2e-13, atol=2e-15)
    refinement = float(np.max(abs(ua-refined)))
    results = []
    # Deterministic, data-independent sensor placement, not a selection by risk.
    sx = np.array([.16, .28, .62, .78])
    sr = np.tile([1., 0.], (4, 1))
    txall = np.array([.2, .4, .6, .8, .12, .32, .68, .88])
    trall = np.tile([1., 0.], (len(txall), 1))
    testx = np.repeat(np.linspace(.11, .89, 79), 2)
    testreadouts = np.tile(np.eye(2), (79, 1))
    for label, s, t, pairing in [('A_to_B', a, b, p0), ('B_to_A', b, a, p0.T)]:
        hs = source_design(s, sx, sr)
        test = target_design(t, pairing, testx, testreadouts)
        for m in [0, 1, 2, 4, 8]:
            ht = target_design(t, pairing, txall[:m], trall[:m])
            c0, c1 = posterior(ht), posterior(np.vstack([hs, ht]))
            risk0, risk1 = predictive_risk(test, c0), predictive_risk(test, c1)
            assert np.linalg.eigvalsh(c0-c1).min() > -1e-12
            exact = expected_risk_misspecified(np.vstack([hs, ht]), np.vstack([hs, ht]), test)
            assert abs(exact-risk1) < 1e-12
            # Wrong target pairing, source observations otherwise identical.
            wrongp = pairing @ np.diag([1., -1.])
            wrongt = target_design(t, wrongp, txall[:m], trall[:m])
            wrongtest = target_design(t, wrongp, testx, testreadouts)
            wrongrisk = expected_risk_misspecified(np.vstack([hs, wrongt]), np.vstack([hs, ht]), wrongtest, true_test=test)
            results.append(dict(direction=label, target_observations=m, source_observations=4,
                                source_rank=int(np.linalg.matrix_rank(hs)),
                                source_singular_values=np.linalg.svd(hs, compute_uv=False).tolist(),
                                target_only_Bayes_MSE=risk0, duality_Bayes_MSE=risk1,
                                reduction_fraction=1-risk1/risk0, wrong_pairing_MSE=wrongrisk))
    # Passive nonorthogonal basis covariance requires transforming the prior too.
    ra=np.array([[1.2,.3],[-.1,.8]]); rb=np.array([[.9,-.2],[.2,1.1]])
    anew={key:np.linalg.solve(ra, value@ra) for key,value in a.items()}
    bnew={key:np.linalg.solve(rb, value@rb) for key,value in b.items()}
    pp=ra.T@p0@rb
    hs0=source_design(a,sx,sr); hs1=source_design(anew,sx,np.linalg.solve(ra,sr.T).T)
    test0=target_design(b,p0,testx,testreadouts)
    test1=target_design(bnew,pp,testx,testreadouts@rb)
    transform=np.linalg.inv(ra.T)
    assert np.max(abs(hs1-hs0@transform)) < 1e-10
    assert np.max(abs(test1-test0@transform)) < 1e-10
    original=predictive_risk(test0,posterior(hs0))
    transformed=predictive_risk(test1,posterior(hs1,prior=ra.T@ra))
    covariance_error=abs(original-transformed)
    assert covariance_error < 1e-12
    record=dict(scope='Exploratory analytic feasibility; no neural training or confirmatory claim',
                unknown='paired boundary/probe covector ell~N(0,I), noise sigma=.05',
                known='all KZ residues, basepoint x0=.5, pairing P0=f(.5)P, sensor operators',
                invariant_error=invariant_error, transport_refinement_error=refinement,
                passive_basis_predictive_risk_error=covariance_error, risk_surface=results)
    if output: Path(output).write_text(json.dumps(record,indent=2)+'\n')
    return record

if __name__=='__main__':
    out=Path(__file__).with_name('PAIRED_COVECTOR_FEASIBILITY.json')
    print(json.dumps(fixture(out),indent=2))

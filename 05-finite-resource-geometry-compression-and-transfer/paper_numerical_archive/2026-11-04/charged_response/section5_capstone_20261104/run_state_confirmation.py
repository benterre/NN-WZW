"""Frozen simulated paired-state inference check, public KZ and exact baselines.

This task concerns an unknown physical preparation, not recovery of normalized
blocks or an identification with finite-width neural correlators.
"""
from pathlib import Path
import hashlib
import json
import sys
from datetime import datetime, timezone
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'design_probe'))
from paired_covector import load_systems, source_design, target_design, posterior, predictive_risk

OUT = ROOT / 'state_confirmation'
OUT.mkdir(exist_ok=True)
PROTOCOL = OUT / 'FROZEN_PROTOCOL.json'
protocol = {
    'created_utc': datetime.now(timezone.utc).isoformat(),
    'status': 'FROZEN before new state/noise outcomes; exploratory analytic feasibility already known',
    'scope': 'simulated paired preparation in certified two-dimensional conformal-block spaces',
    'unknown': 'source covector ell with declared Gaussian prior N(0,I)',
    'paired_target': 'd=P0^-1 ell, P0=f(0.5)P; reverse direction uses P0.T',
    'public': 'both exact KZ systems, pairing, propagators, noise, prior and sensor operators',
    'state_count': 1000, 'noise_repeats_per_state': 8, 'random_seed': 9104421,
    'source_observations': 4, 'target_budgets': [0, 1, 2, 4, 8],
    'source_x': [.16, .28, .62, .78],
    'target_x': [.2, .4, .6, .8, .12, .32, .68, .88, .18, .38, .58, .82],
    'noise_sigma_absolute_per_scalar': .05,
    'source_readout': 'first basis vector', 'target_readout': 'first basis covector',
    'test': 'both target coordinate readouts on 79 fixed nodes from .11 to .89',
    'arms': ['target-only exact Bayes', 'duality-joint exact Bayes',
             'equal-total-observation target-only exact Bayes', 'wrong-pairing control'],
    'claim': 'source observations reduce heldout state-prediction Bayes risk under an explicit paired-preparation contract',
    'no_claim': 'neural superiority, native finite-width correlators, universally cheaper acquisition or optimal sensor design',
    'independence': '1000 independent preparations; noise replicates nested, not extra physical states',
    'report': 'all directions/budgets, exact analytic risk, MC state-cluster uncertainty, counts and equal-total baseline',
    'source_hashes': {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [Path(__file__), ROOT / 'design_probe/paired_covector.py']
    },
}
if PROTOCOL.exists():
    raise RuntimeError('Existing frozen run: preserve it; use a new version for new execution.')
PROTOCOL.write_text(json.dumps(protocol, indent=2) + '\n')

a, b, p = load_systems()
f0 = .5 ** (1/6) * .5 ** (1/3)
sigma = protocol['noise_sigma_absolute_per_scalar']
source_x = np.array(protocol['source_x'])
target_x = np.array(protocol['target_x'])
test_x = np.repeat(np.linspace(.11, .89, 79), 2)
test_w = np.tile(np.eye(2), (79, 1))
rng = np.random.default_rng(protocol['random_seed'])
states = rng.normal(size=(protocol['state_count'], 2))
noise_s = rng.normal(size=(len(states), 8, 4)) * sigma
noise_t = rng.normal(size=(len(states), 8, len(target_x))) * sigma
rows = []
predictions = {}

for direction, source, target, pair in [('A_to_B', a, b, f0*p), ('B_to_A', b, a, f0*p.T)]:
    hs = source_design(source, source_x, np.tile([1., 0.], (4, 1)))
    ht_all = target_design(target, pair, target_x, np.tile([1., 0.], (len(target_x), 1)))
    test = target_design(target, pair, test_x, test_w)
    test_energy = float(np.sum(test*test)/len(test))
    qtest = test.T @ test / len(test)
    observations_s = states[:, None, :] @ hs.T + noise_s
    observations_t = states[:, None, :] @ ht_all.T + noise_t
    for m in protocol['target_budgets']:
        ht = ht_all[:m]
        designs = {'target-only': ht, 'duality-joint': np.vstack([hs, ht]),
                   'equal-total-target-only': ht_all[:m+4]}
        obs = {'target-only': observations_t[:, :, :m],
               'duality-joint': np.concatenate([observations_s, observations_t[:, :, :m]], axis=2),
               'equal-total-target-only': observations_t[:, :, :m+4]}
        risks = {}
        sample_errors = {}
        for arm, design in designs.items():
            cov = posterior(design, sigma)
            gain = cov @ design.T / sigma**2
            estimate = obs[arm] @ gain.T
            delta = estimate - states[:, None, :]
            squared = np.einsum('sri,ij,srj->sr', delta, qtest, delta)
            per_state = squared.mean(axis=1)
            analytic = predictive_risk(test, cov)
            risks[arm] = analytic
            sample_errors[arm] = per_state
            rows.append({'direction': direction, 'target_budget_for_joint': m, 'arm': arm,
                         'source_observations': 4 if arm == 'duality-joint' else 0,
                         'target_observations': m+4 if arm == 'equal-total-target-only' else m,
                         'analytic_MSE': analytic, 'normalized_analytic_MSE': analytic/test_energy,
                         'MC_MSE': float(per_state.mean()),
                         'state_cluster_standard_error': float(per_state.std(ddof=1)/np.sqrt(len(states))),
                         'independent_states': len(states), 'noise_repeats_nested': 8})
        effect = sample_errors['target-only'] - sample_errors['duality-joint']
        assert risks['duality-joint'] <= risks['target-only'] + 1e-12
        predictions[f'{direction}_m{m}_paired_effects'] = effect
        rows.append({'direction': direction, 'target_budget_for_joint': m, 'arm': 'paired-effect',
                     'analytic_target_only_minus_joint': risks['target-only']-risks['duality-joint'],
                     'MC_target_only_minus_joint': float(effect.mean()),
                     'paired_state_cluster_95_approx': [float(effect.mean()-1.96*effect.std(ddof=1)/np.sqrt(len(effect))),
                                                       float(effect.mean()+1.96*effect.std(ddof=1)/np.sqrt(len(effect)))]})
        wrong_pair = pair @ np.diag([1., -1.])
        wrong_h = target_design(target, wrong_pair, target_x[:m], np.tile([1., 0.], (m, 1)))
        wrong_test = target_design(target, wrong_pair, test_x, test_w)
        h = np.vstack([hs, wrong_h])
        wrong_cov = posterior(h, sigma)
        wrong_estimate = obs['duality-joint'] @ (wrong_cov @ h.T / sigma**2).T
        error = wrong_estimate @ wrong_test.T - states[:, None, :] @ test.T
        per_state = (error**2).mean(axis=(1,2))
        rows.append({'direction': direction, 'target_budget_for_joint': m, 'arm': 'wrong-pairing',
                     'MC_MSE': float(per_state.mean()), 'source_observations': 4, 'target_observations': m})

(OUT / 'RESULTS.json').write_text(json.dumps({
    'status': 'COMPLETED frozen simulated measurement confirmation; not a native finite-width NNFT experiment',
    'protocol_sha256': hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
    'no_training_search': True, 'no_neural_advantage_claim': True,
    'comparative_design_warning': 'Equal-total target-only design uses fixed additional sensors, not a proved globally optimal acquisition policy.',
    'rows': rows}, indent=2) + '\n')
np.savez(OUT / 'PAIRED_STATE_ERRORS.npz', **predictions)
print(json.dumps([r for r in rows if r.get('target_budget_for_joint') == 1], indent=2))

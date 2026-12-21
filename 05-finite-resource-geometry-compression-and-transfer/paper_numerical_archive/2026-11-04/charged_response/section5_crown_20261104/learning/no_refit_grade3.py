"""Frozen learners tested on new grade/regulator/width without refitting.

The primary target cell was chosen by public basis-accuracy diagnostics,
before scoring any prepared target. All twenty target regimes are retained.
Every test preparation is crossed with every strictly unseen geometry.
"""
from pathlib import Path
from datetime import datetime, timezone
import json, hashlib
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
PREVIOUS=ROOT.parent/'section5_finite_neural_20261104'
OUT=ROOT/'learning'
DATA=ROOT/'continuum/GRADE3_RESPONSES.npz'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def features(s):
    phase=s[:,None]*np.array([.7,1.4,2.1])
    return np.column_stack([np.ones(len(s)),np.sin(phase),np.cos(phase)])
def forward(state,s):
    a=s[:,None]
    for layer in [0,2]:a=np.tanh(a@state[f'net.{layer}.weight'].T+state[f'net.{layer}.bias'])
    return a@state['net.4.weight'].T+state['net.4.bias']
def rrms(a,b):return float(np.linalg.norm(a-b)/np.linalg.norm(b))


def main():
    spec=json.loads((PREVIOUS/'ensemble_learning/RESULTS.json').read_text())
    z=np.load(DATA)
    cases=[key[:-len('_su2_3')] for key in z.files if key.endswith('_su2_3')]
    assert len(cases)==20
    primary='eps0.001_L2097152'
    keep=np.array([i for i,x in enumerate(z['x']) if .105-1e-12<=x<=.395+1e-12
                   and not any(np.isclose(x,v) for v in [.1,.2,.25,.345,.4])])
    xs=z['x'][keep]
    assert len(xs)==29
    protocol={'utc':datetime.now(timezone.utc).isoformat(),
              'status':'Prospective no-refit prepared-target challenge; prior learner outcomes and new public basis-accuracy outcomes known',
              'source':'Ten previously frozen grade2/epsilon.02/L131072 source-only neural states; no new fitting or selection',
              'source_cost':'48 real fitting+16 real validation source observations per family; unknown target preparation observations zero',
              'primary_target':primary,'primary_basis_selection':'Chosen after public physical basis diagnostics, before prepared-target scores',
              'all_target_cases':cases,'test':'Cartesian 201 preparation controls x29 strictly unseen geometry nodes x2 target outputs',
              'primary_gates':['native RRMS<1% for all ten families','full KZ RRMS<1% for all ten families'],
              'baselines':['exact source Fourier least-squares','frozen previous equal-total target-trained model','wrong pairing'],
              'scope':'New grade3 actual charged probe-pair expectations; supplied physical basis operators and paired preparation map, not pure fixed-ket experiment',
              'dependencies':{str(p.relative_to(ROOT)):sha(p) for p in [DATA,Path(__file__)]}}
    frozen=OUT/'NO_REFIT_PROTOCOL.json'
    assert not frozen.exists(), 'Preserve frozen challenge'
    frozen.write_text(json.dumps(protocol,indent=2)+'\n')
    rows=[]; max_replay=0.
    for family in spec['results']:
        path=PREVIOUS/'ensemble_learning'/family['direction']/f"family{family['family']}"
        d=np.load(path/'source_data.npz');s=d['s_test'];truth_beta=features(s)@d['hidden_preparation_coefficients']
        state={k:v.numpy() for k,v in torch.load(path/'source_model.pt',map_location='cpu').items()}
        estimate=forward(state,s); delta=float(abs(estimate-d['source_prediction']).max())
        max_replay=max(max_replay,delta);assert delta<1e-12
        baseline=d['target_prediction']; ls=features(s)@d['source_LS_coefficients']
        inverse=np.linalg.inv(d['P0']); other='su2_3' if family['direction']=='B_to_A' else 'su3_2'
        kzoperator=z[f'{other}_KZ'][keep]@inverse
        kztruth=np.einsum('xij,sj->sxi',kzoperator,truth_beta)
        for case in cases:
            h=z[f'{case}_{other}'][keep]@inverse
            native=np.einsum('xij,sj->sxi',h,truth_beta)
            prediction=np.einsum('xij,sj->sxi',h,estimate)
            least=np.einsum('xij,sj->sxi',h,ls)
            targettrained=np.einsum('xij,sj->sxi',h,baseline)
            wrong=np.einsum('xij,sj->sxi',h@np.diag([1.,-1.]),estimate)
            estimate_error=float(np.linalg.norm(prediction-native)/np.linalg.norm(kztruth))
            physical_error=rrms(native,kztruth)
            prepared_relative=np.linalg.norm(prediction-native,axis=-1)/np.maximum(np.linalg.norm(native,axis=-1),1e-30)
            row={'direction':family['direction'],'family':family['family'],'case':case,
                 'native_RRMS':rrms(prediction,native),'prediction_KZ_RRMS':rrms(prediction,kztruth),
                 'physical_native_KZ_RRMS':physical_error,'exact_source_LS_native_RRMS':rrms(least,native),
                 'frozen_previous_targettrained_native_RRMS':rrms(targettrained,native),
                 'wrong_pairing_native_RRMS':rrms(wrong,native),
                 'estimation_error_on_KZ_scale':estimate_error,
                 'triangle_error_budget_on_KZ_scale':estimate_error+physical_error,
                 'max_single_vector_native_relative':float(prepared_relative.max()),
                 'native_vectors_over_1percent':int((prepared_relative>.01).sum())}
            assert row['prediction_KZ_RRMS']<=row['triangle_error_budget_on_KZ_scale']+1e-14
            rows.append(row)
            if case==primary:
                np.savez_compressed(OUT/f"PRIMARY_{family['direction']}_family{family['family']}.npz",
                                    s=s,x=xs,source_preparation_estimate=estimate,target_operator=h,
                                    true_preparation=truth_beta,native_target=native,prediction=prediction,
                                    KZ_target=kztruth,exact_source_prediction=least)
    summaries=[]
    for direction in ['A_to_B','B_to_A']:
        for case in cases:
            selected=[r for r in rows if r['direction']==direction and r['case']==case]
            keys=['native_RRMS','prediction_KZ_RRMS','physical_native_KZ_RRMS','exact_source_LS_native_RRMS',
                  'frozen_previous_targettrained_native_RRMS','wrong_pairing_native_RRMS','triangle_error_budget_on_KZ_scale']
            summaries.append({'direction':direction,'case':case,
                              **{k:float(np.mean([r[k] for r in selected])) for k in keys},
                              'max_family_native_RRMS':max(r['native_RRMS'] for r in selected),
                              'max_family_prediction_KZ_RRMS':max(r['prediction_KZ_RRMS'] for r in selected),
                              'max_single_vector_native_relative':max(r['max_single_vector_native_relative'] for r in selected)})
    chosen=[r for r in rows if r['case']==primary]
    report={'status':'COMPLETED all 200 no-refit family/regime cells retained','protocol':protocol,
            'new_training_fits':0,'selected_source_states_replayed':10,'max_state_replay_error':max_replay,
            'primary_all_ten_native_under1percent':all(r['native_RRMS']<.01 for r in chosen),
            'primary_all_ten_KZ_under1percent':all(r['prediction_KZ_RRMS']<.01 for r in chosen),
            'primary_max_single_vector_native_relative':max(r['max_single_vector_native_relative'] for r in chosen),
            'primary_summaries':[r for r in summaries if r['case']==primary], 'summaries':summaries,'rows':rows}
    (OUT/'NO_REFIT_RESULTS.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['rows','summaries','protocol']},indent=2))


if __name__=='__main__':main()

"""Independent selected-weight/metric audit of the angular finite-grade study.
No training; no import of either root learning implementation.
"""
from pathlib import Path
import json,hashlib,ast
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent
BANKS=ROOT/'identification/highwidth_frozen'
LEARNING=ROOT/'finitegrade_learning'

def features(s):
    t=np.asarray(s)[:,None]*np.array([.7,1.4,2.1])
    return np.column_stack([np.ones(len(s)),np.sin(t),np.cos(t)])

def forward(state,s):
    z=np.asarray(s)[:,None]
    for i in [0,2]:z=np.tanh(z@state[f'net.{i}.weight'].T+state[f'net.{i}.bias'])
    return z@state['net.4.weight'].T+state['net.4.bias']

def native_operator(bank,side,x):
    coefficients=bank[f'{side}_coefficients'];alpha=bank[f'{side}_alphas']
    U=np.zeros((len(x),2,2),complex)
    for c in range(2):
        for point,t in enumerate(x):
            for grade in range(3):U[point,:,c]+=t**(alpha[c]+grade)*coefficients[c,grade]
    return U@bank[f'{side}_normalizer']

def apply(H,z):return np.einsum('nij,nj->ni',H,z)
def rrms(p,y):return float(np.sqrt(np.sum(abs(p-y)**2)/np.sum(abs(y)**2)))

protocol=json.loads((LEARNING/'FROZEN_PROTOCOL.json').read_text())
for name,digest in protocol['dependencies'].items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
bank_protocol=json.loads((BANKS/'PROTOCOL.json').read_text())
for name,digest in bank_protocol['source_hashes'].items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
summary=json.loads((LEARNING/'RESULTS.json').read_text())
ref=np.load(BANKS/'REFERENCE.npz');sourcebank=np.load(BANKS/'L524288_seed940331.npz')
records=[];max_forward=0.;max_operator=0.;max_score=0.;max_selected=0.
native_tree=ast.parse((ROOT/'native_learning.py').read_text())
fit=next(n for n in native_tree.body if isinstance(n,ast.FunctionDef) and n.name=='train')
loaded={n.id for n in ast.walk(fit) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load)}
assert not loaded.intersection({'coef','truth','hidden_preparation_coefficients','KZ','fulltruth','exactH'})

for family in summary['results']:
    reverse=family['direction']=='B_to_A';side='target' if reverse else 'source';other='source' if reverse else 'target'
    path=LEARNING/family['direction']/f"family{family['family']}"
    data=np.load(path/'source_data.npz');p=data['P0'];inverse=np.linalg.inv(p)
    s=data['s_train'];sv=data['s_validation'];se=data['s_test']
    xs=np.resize([.1,.25,.4],len(s));xv=np.resize([.2,.345],len(sv))
    sourceH=native_operator(sourcebank,side,xs).transpose(0,2,1)
    sourceHV=native_operator(sourcebank,side,xv).transpose(0,2,1)
    targetH=native_operator(sourcebank,other,xs)@inverse
    targetHV=native_operator(sourcebank,other,xv)@inverse
    for a,b in [(sourceH,data['source_design']),(sourceHV,data['source_validation_design']),
                (targetH,data['target_only_design']),(targetHV,data['target_only_validation_design'])]:
        delta=float(abs(a-b).max());max_operator=max(max_operator,delta);assert delta<1e-12
    coef=data['hidden_preparation_coefficients']
    for a,b in [(apply(sourceH,features(s)@coef),data['source_values']),
                (apply(sourceHV,features(sv)@coef),data['source_validation_values'])]:assert abs(a-b).max()<1e-12
    estimates={};validation_deltas={}
    for name,file,saved,H,HV,Y,YV,metadata in [
        ('source','source_model.pt','source_prediction',sourceH,sourceHV,data['source_values'],data['source_validation_values'],family['selected_source_model']),
        ('target','target_equal_total_model.pt','target_only_prediction',targetH,targetHV,data['target_only_values'],data['target_only_validation_values'],family['selected_target_model'])]:
        state={k:v.numpy() for k,v in torch.load(path/file,map_location='cpu').items()}
        estimate=forward(state,se);delta=float(abs(estimate-data[saved]).max())
        max_forward=max(max_forward,delta);assert delta<1e-12
        scale=float(np.sqrt(np.mean(abs(H)**2)))
        loss=float(np.mean(abs(apply(HV,forward(state,sv))-YV)**2)/(2*scale**2))
        delta=abs(loss-metadata['source_validation_loss']);max_selected=max(max_selected,delta);assert delta<1e-12
        assert metadata['selected_step']==min(metadata['history'],key=lambda q:q[2])[0]
        estimates[name]=estimate;validation_deltas[name]=delta
    # Independent real least squares across acquired source real/imag components.
    design=[];labels=[]
    for control,H,y in [(s,sourceH,data['source_values']),(sv,sourceHV,data['source_validation_values'])]:
        for ph,m,v in zip(features(control),H,y):
            for j in range(2):
                row=np.outer(ph,m[j]).ravel();design.extend([row.real,row.imag]);labels.extend([v[j].real,v[j].imag])
    fitted=np.linalg.lstsq(np.array(design),np.array(labels),rcond=1e-12)[0].reshape(7,2)
    ls_delta=float(abs(fitted-data['source_LS_coefficients']).max());assert ls_delta<1e-8
    scores=[]
    for old in family['rows']:
        seed=old['target_frequency_seed'];z=np.load(path/f'target_seed{seed}.npz')
        bank=np.load(BANKS/f'L524288_seed{seed}.npz')
        H=native_operator(bank,other,z['x'])@inverse
        max_operator=max(max_operator,float(abs(H-z['target_design']).max()));assert abs(H-z['target_design']).max()<1e-12
        true=apply(H,features(se)@coef);pred=apply(H,estimates['source']);direct=apply(H,estimates['target'])
        ls=apply(H,features(se)@fitted)
        wrong=apply(H@np.diag([1.,-1.]),estimates['source'])
        for a,b in [(true,z['native_target_truth']),(pred,z['transferred_prediction']),
                    (direct,z['target_only_prediction']),(ls,z['source_LS_prediction']),(wrong,z['wrong_pairing_prediction'])]:
            assert abs(a-b).max()<1e-10*max(1.,float(abs(b).max()))
        # Full KZ reference is read only by this post-fit scoring audit.
        kz=z['full_KZ_reference']
        values={'native_prediction_RRMS':rrms(pred,true),'source_LS_native_RRMS':rrms(ls,true),
                'equal_total_target_NN_RRMS':rrms(direct,true),'wrong_pairing_RRMS':rrms(wrong,true),
                'actual_native_to_full_KZ_RRMS':rrms(true,kz),'prediction_to_full_KZ_RRMS':rrms(pred,kz)}
        for key,value in values.items():
            delta=abs(value-old[key]);max_score=max(max_score,delta);assert delta<1e-12
        strict=np.ones(len(z['x']),bool)
        for used in [.1,.25,.4,.2,.345]:strict &= abs(z['x']-used)>1e-12
        relative=np.linalg.norm(pred-true,axis=1)/np.maximum(np.linalg.norm(true,axis=1),1e-30)
        scores.append(dict(target_frequency_seed=seed,**values,
                           distinct_target_x_values=len(set(z['x'].tolist())),
                           primary_preparation_points=len(z['x']),strict_x_points=int(strict.sum()),
                           strict_x_native_prediction_RRMS=rrms(pred[strict],true[strict]),
                           strict_x_prediction_to_full_KZ_RRMS=rrms(pred[strict],kz[strict]),
                           actual_native_to_full_KZ_above5percent=int(np.count_nonzero(np.linalg.norm(true-kz,axis=1)/np.maximum(np.linalg.norm(kz,axis=1),1e-30)>.05)),
                           max_individual_native_relative_error=float(relative.max()),
                           preparations_over10percent_native_error=int(np.count_nonzero(relative>.1))))
    records.append(dict(direction=family['direction'],family=family['family'],source_fit_components=4*len(s),
                        source_validation_components=4*len(sv),target_only_comparator_components=4*(len(s)+len(sv)),
                        source_real_design_rank=int(np.linalg.matrix_rank(design)),source_LS_coefficient_discrepancy=ls_delta,
                        selected_validation_discrepancies=validation_deltas,scores=scores))

by=[]
for direction in ['A_to_B','B_to_A']:
    rows=[s for family in records if family['direction']==direction for s in family['scores']]
    by.append(dict(direction=direction,**{key:float(np.mean([r[key] for r in rows])) for key in [
        'native_prediction_RRMS','source_LS_native_RRMS','equal_total_target_NN_RRMS','actual_native_to_full_KZ_RRMS',
        'prediction_to_full_KZ_RRMS','wrong_pairing_RRMS','strict_x_native_prediction_RRMS','strict_x_prediction_to_full_KZ_RRMS']},
                   all_fifteen_native_cells_pass=all(r['native_prediction_RRMS']<.1 for r in rows),
                   all_strict_x_native_cells_pass=all(r['strict_x_native_prediction_RRMS']<.1 for r in rows)))

report=dict(status='PASS selected-state, source-access, supplied-bank polynomial and metric audit',
            new_training_fits=0,selected_neural_states_replayed=20,
            frozen_learning_and_bank_dependency_hashes_unchanged=True,
            source_only_fit_interface_verified=True,full_KZ_truth_not_in_fit=True,
            maximum_neural_forward_discrepancy=max_forward,maximum_selected_validation_discrepancy=max_selected,
            maximum_polynomial_operator_discrepancy=max_operator,maximum_score_discrepancy=max_score,
            geometry_deviation='x=.345 occurs in source validation and primary target geometry; heldout preparations remain distinct. Supplementary strict-x subset excludes all source fitting/validation x values.',
            scope='Finite-grade angular neural polynomial sewing, using supplied representation x powers and fixed exact-reference basis normalizers; not an all-grade barepoint finite-neural KZ identity.',
            resource_note='128rawreal source components per learner; separately128target comparator components; four unique Wbanks shared across all families, not thirty independent Wbanks.',
            basis_response_note='Zero observations of unknown target preparations; native target basis-response operators are precomputed public physics and have separate construction cost.',
            summaries=by,records=records)
(OUT/'FINITEGRADE_LEARNING_REPLAY.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='records'},indent=2))

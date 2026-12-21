"""Independent selected-weight/metric audit of root native finite-neural study.
No training; no imports from native_learning.py; frozen files are read-only.
"""
from pathlib import Path
import json,hashlib,sys,ast
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'construction'),str(ROOT/'identification')]
import finite_probe as F
import native_channel_duality as T

def features(s):
    s=np.asarray(s)
    phase=s[:,None]*np.array([.7,1.4,2.1])
    return np.column_stack([np.ones(len(s)),np.sin(phase),np.cos(phase)])

def forward(state,s):
    x=np.asarray(s)[:,None]
    for j in [0,2]:x=np.tanh(x@state[f'net.{j}.weight'].T+state[f'net.{j}.bias'])
    return x@state['net.4.weight'].T+state['net.4.bias']

def ratio(pred,truth):
    return float(np.sqrt(np.sum(abs(pred-truth)**2)/np.sum(abs(truth)**2)))

def response(m,beta):return np.einsum('nij,nj->ni',m,beta)

protocol=json.loads((ROOT/'learning/FROZEN_PROTOCOL.json').read_text())
for name,digest in protocol['dependencies'].items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
summary=json.loads((ROOT/'learning/CONFIRMATION.json').read_text())
source=ast.parse((ROOT/'native_learning.py').read_text())
train=next(node for node in source.body if isinstance(node,ast.FunctionDef) and node.name=='train')
train_names=sorted({node.id for node in ast.walk(train) if isinstance(node,ast.Name) and isinstance(node.ctx,ast.Load)})
assert not {'coef','hidden_preparation_coefficients','target_response','target_truth','truth'}.intersection(train_names)
records=[];max_forward=0.;max_selection=0.;max_native=0.;frequency_all={};neural_means={};ls_means={};wrong_means={}

for row in summary['results']:
    out=ROOT/'learning/confirmation'/f"family{row['family']}"
    d=np.load(out/'source_data_and_state.npz')
    weights={k:v.numpy() for k,v in torch.load(out/'source_model.pt',map_location='cpu').items()}
    beta=forward(weights,d['s_test'])
    fdelta=float(abs(beta-d['source_beta_prediction']).max());max_forward=max(max_forward,fdelta)
    assert fdelta<1e-12
    # Independent source validation criterion at the selected parameter state.
    bv=forward(weights,d['s_validation'])
    predv=response(d['source_validation_design'],bv)
    scale=float(np.sqrt(np.mean(abs(d['source_design'])**2)))
    vv=float(np.mean(abs(predv-d['source_validation_observations'])**2)/(2*scale**2))
    sd=abs(vv-row['model']['source_validation_loss']);max_selection=max(max_selection,sd)
    assert sd<1e-12
    history=row['model']['history']
    assert row['model']['selected_step']==min(history,key=lambda q:q[2])[0]
    # Rebuild the exact-source least-squares problem using separate loops.
    X=[];Y=[]
    for controls,mats,ys in [(d['s_train'],d['source_design'],d['source_observations']),
                             (d['s_validation'],d['source_validation_design'],d['source_validation_observations'])]:
        feats=features(controls)
        for ph,m,y in zip(feats,mats,ys):
            for channel in range(2):
                design=np.outer(ph,m[channel]).ravel()
                X.extend([design.real,design.imag]);Y.extend([y[channel].real,y[channel].imag])
    coefficients=np.linalg.lstsq(np.array(X),np.array(Y),rcond=1e-12)[0].reshape(7,2)
    coefdelta=float(abs(coefficients-d['source_LS_coefficients']).max())
    assert coefdelta<1e-8
    coeftruth=float(abs(coefficients-d['hidden_preparation_coefficients']).max())
    assert coeftruth<1e-8
    source_seeds=set(map(int,np.concatenate([d['source_frequency_seeds'],d['validation_frequency_seeds']])))
    seeds_test=set();widths=[]
    for scores in row['width_scores']:
        L=scores['L'];preds=[];truths=[];ls=[];bad=[];individual=[]
        for rep in range(3):
            q=np.load(out/f'target_L{L}_rep{rep}.npz')
            m=q['target_design'];true_beta=-features(d['s_test'])@d['hidden_preparation_coefficients']@T.SWAP.T
            pred=response(m,-beta@T.SWAP.T)
            truth=response(m,true_beta)
            ols=response(m,-features(d['s_test'])@coefficients@T.SWAP.T)
            wrong=response(m,beta)
            for calculated,saved in [(pred,q['source_transferred_prediction']),(truth,q['native_target_truth']),
                                      (ols,q['source_LS_prediction']),(wrong,q['wrong_bridge_prediction'])]:
                assert np.max(abs(calculated-saved))<1e-8*max(1.,float(abs(saved).max()))
            # Check independently contracted native geometry at endpoints;
            # target was not reconstructed from source predictions.
            for j in [0,len(d['s_test'])-1]:
                pool=F.sample_frequencies(L,int(q['target_frequency_seeds'][j]))
                actual=T.target_response(pool,[0.,float(q['x'][j]),1.,1.6+.2j])
                err=float(abs(actual-m[j]).max());max_native=max(max_native,err)
                assert err<1e-10*max(1.,float(abs(actual).max()))
            current=set(map(int,q['target_frequency_seeds']))
            assert not source_seeds.intersection(current)
            assert not seeds_test.intersection(current)
            seeds_test.update(current)
            preds.append(pred);truths.append(truth);ls.append(ols);bad.append(wrong)
            denominators=np.linalg.norm(truth,axis=1)
            relative=np.linalg.norm(pred-truth,axis=1)/np.maximum(denominators,1e-300)
            individual.extend(relative.tolist())
        values={'neural_target_RRMS':ratio(np.array(preds),np.array(truths)),
                'exact_source_LS_target_RRMS':ratio(np.array(ls),np.array(truths)),
                'wrong_bridge_target_RRMS':ratio(np.array(bad),np.array(truths))}
        for key,value in values.items():assert abs(value-scores[key])<1e-12
        widths.append(dict(L=L,**values,individual_vector_relative_error_median=float(np.median(individual)),
                           individual_vector_relative_error_p95=float(np.quantile(individual,.95)),
                           individual_vector_relative_error_max=float(max(individual)),
                           fraction_individual_vectors_over10percent=float(np.mean(np.array(individual)>.10))))
        neural_means.setdefault(str(L),[]).append(values['neural_target_RRMS'])
        ls_means.setdefault(str(L),[]).append(values['exact_source_LS_target_RRMS'])
        wrong_means.setdefault(str(L),[]).append(values['wrong_bridge_target_RRMS'])
    records.append(dict(family=row['family'],source_neural_forward_max=fdelta,source_validation_discrepancy=sd,
                        source_LS_saved_coefficient_difference=coefdelta,source_LS_hidden_truth_coefficient_difference=coeftruth,
                        source_raw_real_components=4*len(d['s_train']),validation_raw_real_components=4*len(d['s_validation']),
                        exact_source_real_design_rank=int(np.linalg.matrix_rank(np.array(X))),
                        source_frequency_pools=len(source_seeds),target_frequency_pools=len(seeds_test),
                        source_target_frequency_disjoint=True,widths=widths))
    frequency_all[row['family']]={'source':source_seeds,'target':seeds_test}

families=list(frequency_all)
for i in range(len(families)):
    for j in range(i):
        a,b=frequency_all[families[i]],frequency_all[families[j]]
        assert not (a['source']|a['target']).intersection(b['source']|b['target'])

report={
 'status':'PASS selected-state/metric/native-geometry audit',
 'scope':'actual finite-neural common-parent charged amplitudes; not individual WZW/KZ blocks',
 'new_training_fits':0,'frozen_dependency_hashes_unchanged':True,
 'source_only_fit_API_verified':True,'source_training_loaded_names':train_names,
 'max_neural_forward_discrepancy':max_forward,'max_selected_validation_discrepancy':max_selection,
 'max_sampled_native_target_geometry_discrepancy':max_native,
 'neural_means_by_width':{k:float(np.mean(v)) for k,v in neural_means.items()},
 'exact_source_LS_means_by_width':{k:float(np.mean(v)) for k,v in ls_means.items()},
 'wrong_bridge_means_by_width':{k:float(np.mean(v)) for k,v in wrong_means.items()},
 'equal_total_target_only_comparator':'NOT INCLUDED in frozen primary study; required before total-acquisition/neural-superiority claim',
 'observation_accounting':'96fit+32validation rawrealcomponents; correlated publicforwarddesign rank14, not128independent preparations',
 'records':records,
}
(OUT/'NATIVE_LEARNING_REPLAY.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k not in ['records','source_training_loaded_names']},indent=2))

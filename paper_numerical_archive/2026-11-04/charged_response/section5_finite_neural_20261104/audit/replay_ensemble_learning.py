"""Independent full-two-stage finite-neural preparation-learning audit.
No root training/scoring function is imported and no model is trained.
"""
from pathlib import Path
import ast,json,hashlib,sys,itertools,math
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent
LEARN=ROOT/'ensemble_learning'
MEANS=np.load(ROOT/'ensemble_mode/FINITE_L_MODE_EXPECTATIONS.npz')
REFERENCE=np.load(ROOT/'identification/highwidth_frozen/REFERENCE.npz')
POLYNOMIAL=np.load(ROOT/'ensemble_mode/MODE_POLYNOMIALS.npz')
sys.path.insert(0,str(ROOT/'ensemble_mode'))
from exact_mode_expectation import ModeMoments

def features(s):
    phase=np.asarray(s)[:,None]*np.array([.7,1.4,2.1])
    return np.column_stack([np.ones(len(s)),np.sin(phase),np.cos(phase)])

def forward(state,s):
    v=np.asarray(s)[:,None]
    for layer in [0,2]:v=np.tanh(v@state[f'net.{layer}.weight'].T+state[f'net.{layer}.bias'])
    return v@state['net.4.weight'].T+state['net.4.bias']

def operator(side,width,x):
    label='su2_3' if side=='source' else 'su3_2'
    coef=MEANS[f'L{width}_{label}_coefficients'];alphas=REFERENCE[f'{side}_alphas']
    result=np.zeros((len(x),2,2),complex)
    for channel in range(2):
        for point,t in enumerate(x):
            for grade in range(3):result[point,:,channel]+=t**(alphas[channel]+grade)*coef[channel,grade]
    return result@REFERENCE[f'{side}_normalizer']

def apply(H,beta):return np.einsum('nij,nj->ni',H,beta)
def rrms(a,b):return float(np.sqrt(np.sum(abs(a-b)**2)/np.sum(abs(b)**2)))

spec=json.loads((LEARN/'FROZEN_PROTOCOL.json').read_text())
for name,digest in spec['dependencies'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
report=json.loads((LEARN/'RESULTS.json').read_text())
loaded=ast.parse((ROOT/'native_learning.py').read_text())
train=next(n for n in loaded.body if isinstance(n,ast.FunctionDef) and n.name=='train')
train_names={n.id for n in ast.walk(train) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load)}
assert not {'coef','truth','exactH','KZ','fulltruth','kztruth'}.intersection(train_names)

# Independent restricted-growth-string enumeration of set partitions.
def growth_strings(n):
    if not n:yield ();return
    def extend(prefix,maximum):
        if len(prefix)==n:yield tuple(prefix);return
        for value in range(maximum+2):yield from extend(prefix+[value],max(maximum,value))
    yield from extend([0],0)

parts={n:list(growth_strings(n)) for n in range(7)}
assert [len(parts[n]) for n in range(1,7)]==[1,2,5,15,52,203]
moments=ModeMoments(order=28)
unique=set()
for key in POLYNOMIAL.files:
    if key.endswith('_exponents'):unique.update(map(tuple,POLYNOMIAL[key]))
moment_values={}
for width in spec['target_widths']:
    for exponent in unique:
        types=[i for i,k in enumerate(exponent) for _ in range(k)];degree=len(types);value=0.
        for assignment in parts[degree]:
            count=max(assignment)+1 if assignment else 0
            if count>width:continue
            term=math.prod(width-j for j in range(count))/width**degree
            for group in range(count):
                block=tuple(types[i] for i,v in enumerate(assignment) if v==group)
                term*=moments.moment(block)
            value+=term
        moment_values[width,exponent]=value
max_moment_coefficient=0.
for width in spec['target_widths']:
    for side in ['su2_3','su3_2']:
        stored=MEANS[f'L{width}_{side}_coefficients']
        for channel in range(2):
            for grade in range(3):
                exp=POLYNOMIAL[f'{side}_c{channel}_n{grade}_exponents']
                cf=POLYNOMIAL[f'{side}_c{channel}_n{grade}_coefficients']
                computed=np.array([moment_values[width,tuple(e)] for e in exp])@cf
                delta=float(abs(computed-stored[channel,grade]).max())/max(1.,float(abs(stored[channel,grade]).max()))
                max_moment_coefficient=max(max_moment_coefficient,delta)
                assert delta<1e-12

records=[];max_forward=max_selection=max_geometry=max_score=max_imaginary=0.
for family in report['results']:
    reverse=family['direction']=='B_to_A';side='target' if reverse else 'source';other='source' if reverse else 'target'
    path=LEARN/family['direction']/f"family{family['family']}"
    d=np.load(path/'source_data.npz');inverse=np.linalg.inv(d['P0'])
    s,sv,se=d['s_train'],d['s_validation'],d['s_test']
    xs=np.resize([.1,.25,.4],len(s));xv=np.resize([.2,.345],len(sv))
    H=operator(side,131072,xs).transpose(0,2,1);HV=operator(side,131072,xv).transpose(0,2,1)
    HT=operator(other,131072,xs)@inverse;HTV=operator(other,131072,xv)@inverse
    coef=d['hidden_preparation_coefficients']
    for computed,key in [(H,'source_design'),(HV,'source_validation_design'),(HT,'target_design'),(HTV,'target_validation_design')]:
        delta=float(abs(computed-d[key]).max());max_geometry=max(max_geometry,delta);assert delta<1e-12
        max_imaginary=max(max_imaginary,float(abs(computed.imag).max()))
    for computed,key in [(apply(H,features(s)@coef),'source_values'),(apply(HV,features(sv)@coef),'source_validation_values')]:
        assert abs(computed-d[key]).max()<1e-12
    estimates={}
    for name,file,saved,op,opv,YV,meta in [
        ('source','source_model.pt','source_prediction',H,HV,d['source_validation_values'],family['source_model']),
        ('target','target_equal_total.pt','target_prediction',HT,HTV,d['target_validation_values'],family['target_model'])]:
        state={k:v.numpy() for k,v in torch.load(path/file,map_location='cpu').items()}
        estimate=forward(state,se);delta=float(abs(estimate-d[saved]).max());max_forward=max(max_forward,delta);assert delta<1e-12
        scale=float(np.sqrt(np.mean(abs(op)**2)))
        # Production loss concatenates real/imag entries; imaginary channels
        # vanish here, giving the explicit factor2 below without extra data.
        criterion=float(np.mean(abs(apply(opv,forward(state,sv))-YV)**2)/(2*scale**2))
        delta=abs(criterion-meta['source_validation_loss']);max_selection=max(max_selection,delta);assert delta<1e-12
        assert meta['selected_step']==min(meta['history'],key=lambda row:row[2])[0]
        estimates[name]=estimate
    # Exact source fit uses only the64 nonzero real response components.
    design=[];labels=[]
    for controls,operators,y in [(s,H,d['source_values']),(sv,HV,d['source_validation_values'])]:
        for phi,h,value in zip(features(controls),operators,y):
            for j in range(2):design.append(np.outer(phi,h[j].real).ravel());labels.append(value[j].real)
    fitted=np.linalg.lstsq(design,labels,rcond=1e-12)[0].reshape(7,2)
    coef_delta=float(abs(fitted-d['source_LS_coefficients']).max());assert coef_delta<1e-8
    scores=[]
    for saved in family['rows']:
        width=saved['L'];z=np.load(path/f'target_L{width}.npz');x=z['x']
        assert all(not np.any(np.isclose(x,v)) for v in [.1,.2,.25,.345,.4])
        h=operator(other,width,x)@inverse
        max_geometry=max(max_geometry,float(abs(h-z['target_operator']).max()));assert abs(h-z['target_operator']).max()<1e-12
        true=apply(h,features(se)@coef);pred=apply(h,estimates['source']);ls=apply(h,features(se)@fitted)
        direct=apply(h,estimates['target']);wrong=apply(h@np.diag([1.,-1.]),estimates['source'])
        for computed,key in [(true,'native_target_truth'),(pred,'transferred_prediction'),(ls,'source_LS_prediction'),
                             (direct,'direct_target_prediction'),(wrong,'wrong_pairing_prediction')]:
            assert abs(computed-z[key]).max()<1e-10*max(1.,float(abs(z[key]).max()))
        kz=z['full_KZ_reference']
        values={'native_full_ensemble_target_RRMS':rrms(pred,true),'prediction_to_full_KZ_RRMS':rrms(pred,kz),
                'actual_native_to_full_KZ_RRMS':rrms(true,kz),'exact_source_LS_native_RRMS':rrms(ls,true),
                'equal_total_target_NN_RRMS':rrms(direct,true),'wrong_pairing_native_RRMS':rrms(wrong,true)}
        for key,value in values.items():
            delta=abs(value-saved[key]);max_score=max(max_score,delta);assert delta<1e-10
        relative=np.linalg.norm(pred-true,axis=1)/np.maximum(np.linalg.norm(true,axis=1),1e-30)
        scores.append(dict(L=width,**values,strictly_unseen_x=True,
                           max_individual_native_relative=float(relative.max()),individual_over10percent=int(np.count_nonzero(relative>.1))))
    records.append(dict(direction=family['direction'],family=family['family'],source_real_fit_components=2*len(s),
                        source_real_validation_components=2*len(sv),real_design_rank=int(np.linalg.matrix_rank(design)),
                        source_LS_coefficient_discrepancy=coef_delta,scores=scores))

summaries=[]
for direction in ['A_to_B','B_to_A']:
    for width in spec['target_widths']:
        rows=[s for family in records if family['direction']==direction for s in family['scores'] if s['L']==width]
        summaries.append(dict(direction=direction,L=width,
            **{key:float(np.mean([r[key] for r in rows])) for key in ['native_full_ensemble_target_RRMS','prediction_to_full_KZ_RRMS',
                'actual_native_to_full_KZ_RRMS','exact_source_LS_native_RRMS','equal_total_target_NN_RRMS','wrong_pairing_native_RRMS']},
            all_five_primary_native_cells_pass=all(r['native_full_ensemble_target_RRMS']<.1 for r in rows)))
record=dict(status='PASS independent20selected-state, exact-expectation integration, source-access and score audit',
            new_training_fits=0,selected_states_replayed=20,frozen_dependency_hashes_unchanged=True,
            source_only_fit_API_verified=True,KZ_truth_not_used_in_training=True,
            independent_set_partition_enumeration='restricted-growth strings, Bell numbers1,2,5,15,52,203',
            exact_ensemble_polynomial_reconstruction_relative=max_moment_coefficient,
            max_neural_forward_discrepancy=max_forward,max_selected_validation_discrepancy=max_selection,
            max_operator_discrepancy=max_geometry,max_score_discrepancy=max_score,
            max_mean_operator_imaginary_part=max_imaginary,
            source_observation_cost='48nonzero realfit+16nonzero realvalidation; known-zeroimaginarychannelsarenotadditionaldata',
            target_basis_cost='Bothsourceandtargetbasisoperatorscomputedfrompublicphysicalreadouts; zero observedUNKNOWN targetpreparationvalues, notzero targetbasiscomputation',
            scope='Actualfulltwo-stageNNFT finitegrade charged angularpolynomial probe-pair readouts; suppliedgradeevolutionweights; not barepoint/allgradeKZidentity',
            summaries=summaries,records=records)
(OUT/'ENSEMBLE_LEARNING_REPLAY.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps({k:v for k,v in record.items() if k not in ['records','summaries']},indent=2))
print(json.dumps([r for r in summaries if r['L']==131072],indent=2))

"""Independent NumPy replay of all pure-probe learners, teachers and KRR.

No training, new model selection, or writes to frozen learning outputs.
"""
from pathlib import Path
import json,hashlib,ast
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'audit';DATA=ROOT/'learning/pure'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rrms(a,b):return float(np.linalg.norm(a-b)/np.linalg.norm(b))
def teacher(seed,s):
    rng=np.random.default_rng(seed);w=rng.uniform(-4,4,12);b=rng.uniform(-2,2,12)
    v=rng.normal(size=(12,2))/np.sqrt(12);constant=.4*rng.normal(size=2)
    return constant+np.tanh(s[:,None]*w+b)@v
def forward(state,prefix,s):
    a=s[:,None]
    for k in (0,2):a=np.tanh(a@state[f'{prefix}net.{k}.weight'].T+state[f'{prefix}net.{k}.bias'])
    return a@state[f'{prefix}net.4.weight'].T+state[f'{prefix}net.4.bias']
def rbf(a,b,l):return np.exp(-((a[:,None]-b[None,:])/l)**2/2)
def kernel_state(h,controls,labels,l,r,test):
    G=np.kron(rbf(controls,controls,l),h@h.T)
    weights=np.linalg.solve(G+r*np.eye(len(G)),labels.ravel())
    beta=rbf(test,controls,l)@weights.reshape(-1,2)@h
    return beta,weights

def main():
    report=json.loads((DATA/'RESULTS.json').read_text());protocol=report['protocol']
    input_path=ROOT/'pure_probe/mean_frozen/PURE_ENSEMBLE_DESIGNS.npz'
    assert sha(input_path)==protocol['input_sha256']
    assert sha(ROOT/'learning/pure_learning.py')==protocol['script_sha256']
    z=np.load(input_path);xs=z['x'];endpoints=np.array([np.flatnonzero(np.isclose(xs,x))[0] for x in [.1,.4]])
    keep=np.array([i for i,x in enumerate(xs) if .105-1e-12<=x<=.395+1e-12 and not np.isclose(x,.1) and not np.isclose(x,.4)])
    maxforward=maxmetric=maxlabels=maxselected=maxkrrestimate=maxkrrvalidation=maxkrrsolve=maxteacher=maxdesign=0.
    selections=[];rows=[]
    for item in report['rows']:
        direction=item['direction'];family=item['family'];noise=item['noise']
        folder=DATA/direction/f'noise{noise:g}'/f'family{family}';d=np.load(folder/'data.npz');state=np.load(folder/'selected_models.npz')
        st,sv,se=(d[k] for k in ['s_train','s_validation','s_test']);h=d['source_design'];ht=d['target_sensor_design'];target=d['target_test_design'];kz=d['KZ_test_design']
        assert (len(st),len(sv),len(se))==(24,8,201) and d['source_y'].size==48 and d['source_yv'].size==16
        assert not np.isclose(se[:,None],np.r_[st,sv][None,:],atol=1e-10,rtol=0).any()
        assert np.array_equal(d['x_test'],xs[keep]) and not any(np.isclose(d['x_test'],x).any() for x in [.1,.4])
        keys=['source_design','target_design','target_KZ_design'] if direction=='A_to_B' else ['reverse_source_design','reverse_target_design','reverse_target_KZ_design']
        for old,new in [(h,z[keys[0]][endpoints].real),(ht,z[keys[1]][endpoints].real),(target,z[keys[1]][keep]),(kz,z[keys[2]][keep])]:
            maxdesign=max(maxdesign,float(abs(old-new).max()))
        bt,bv,be=[teacher(family,s) for s in [st,sv,se]];maxteacher=max(maxteacher,float(abs(be-d['true_preparation']).max()))
        rng=np.random.default_rng(family+int(noise*1e6));sigma=noise*np.sqrt(np.mean(h*h));tsigma=noise*np.sqrt(np.mean(ht*ht))
        generated=[bt@h.T+rng.normal(scale=sigma,size=(24,2)),bv@h.T+rng.normal(scale=sigma,size=(8,2)),
                   bt@ht.T+rng.normal(scale=tsigma,size=(24,2)),bv@ht.T+rng.normal(scale=tsigma,size=(8,2))]
        for key,val in zip(['source_y','source_yv','target_y','target_yv'],generated):maxlabels=max(maxlabels,float(abs(d[key]-val).max()))
        source=forward(state,'source_',se);direct=forward(state,'target_',se)
        maxforward=max(maxforward,float(abs(source-d['source_prediction']).max()),float(abs(direct-d['target_preparation_estimate']).max()))
        for prefix,operator,labels,meta in [('source_',h,d['source_yv'],item['source_model']),('target_',ht,d['target_yv'],item['target_model'])]:
            history=np.asarray(meta['history']);best=history[np.argmin(history[:,2])]
            assert meta['selected_step']==int(best[0]) and meta['validation_loss']==best[2]
            scale=np.sqrt(np.mean(operator*operator));val=float(np.mean(((forward(state,prefix,sv)@operator.T-labels)/scale)**2))
            maxselected=max(maxselected,abs(val-meta['validation_loss']))
            selections.append({'direction':direction,'noise':noise,'family':family,'model':prefix[:-1],
                               'selected_step':meta['selected_step'],'minimum_logged_validation_step':int(best[0]),
                               'selected_state_validation_loss_replay':val,'logged_validation_loss':meta['validation_loss']})
        km=item['kernel_model'];candidates=[]
        for l in [.25,.5,1.,2.]:
            for ridge in [1e-8,1e-4,.01]:
                beta,_=kernel_state(h,st,d['source_y'],l,ridge,sv)
                candidates.append((float(np.mean((beta@h.T-d['source_yv'])**2)),l,ridge))
        maxkrrvalidation=max(maxkrrvalidation,float(abs(np.asarray(candidates)-np.asarray(km['candidates'])).max()))
        chosen=min(candidates);assert chosen[1:]==(km['selected_length'],km['selected_ridge'])
        controls=np.r_[st,sv];labels=np.vstack([d['source_y'],d['source_yv']]);assert np.array_equal(controls,d['kernel_controls'])
        beta,weights=kernel_state(h,controls,labels,chosen[1],chosen[2],se)
        # Saved KRR weights provide a second direct prediction-state check.
        savedbeta=rbf(se,controls,chosen[1])@d['kernel_weights'].reshape(-1,2)@h
        maxkrrestimate=max(maxkrrestimate,float(abs(savedbeta-d['kernel_estimate']).max()))
        maxkrrsolve=max(maxkrrsolve,float(abs(beta-d['kernel_estimate']).max()))
        native=np.einsum('xj,sj->sx',target,be);pred=np.einsum('xj,sj->sx',target,source);kt=np.einsum('xj,sj->sx',kz,be)
        directout=np.einsum('xj,sj->sx',target,direct);kout=np.einsum('xj,sj->sx',target,savedbeta);wrong=np.einsum('xj,sj->sx',target,source@np.diag([1.,-1.]))
        metrics={'native_RRMS':rrms(pred,native),'prediction_KZ_RRMS':rrms(pred,kt),'physical_native_KZ_RRMS':rrms(native,kt),
                 'source_KRR_native_RRMS':rrms(kout,native),'equal_total_target_NN_native_RRMS':rrms(directout,native),'wrong_map_RRMS':rrms(wrong,native)}
        for key,val in metrics.items():maxmetric=max(maxmetric,abs(val-item[key]))
        for key,val in [('native_target',native),('prediction',pred),('KZ_target',kt)]:maxlabels=max(maxlabels,float(abs(val-d[key]).max()))
        rows.append({'direction':direction,'family':family,'noise':noise,'source_fit_real_scalars':48,'source_validation_real_scalars':16,
                     'unknown_target_preparation_labels_to_source_fit':0,'Cartesian_targets':len(se)*len(keep),**metrics})
    assert len(rows)==20 and len(selections)==40
    assert maxforward<1e-12 and maxselected<1e-12 and maxteacher<1e-12 and maxlabels<1e-12 and maxdesign<1e-12
    assert maxmetric<1e-10 and maxkrrestimate<1e-8 and maxkrrvalidation<1e-9 and maxkrrsolve<1e-7
    tree=ast.parse((ROOT/'learning/pure_learning.py').read_text());source_functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['train','kernel_fit']}
    access={}
    for name,node in source_functions.items():
        args=[x.arg for x in node.args.args];names={x.id for x in ast.walk(node) if isinstance(x,ast.Name)}
        assert not names.intersection({'teacher','bt','bv','be','target','kz','true_preparation'})
        access[name]={'arguments':args,'private_truth_or_target_labels_referenced':False}
    summaries=[]
    for old in report['summaries']:
        selected=[r for r in rows if r['direction']==old['direction'] and r['noise']==old['noise']]
        for key in ['native_RRMS','prediction_KZ_RRMS','physical_native_KZ_RRMS','source_KRR_native_RRMS','equal_total_target_NN_native_RRMS','wrong_map_RRMS']:
            assert abs(np.mean([r[key] for r in selected])-old[key])<1e-10
        summaries.append(old)
    out={'status':'PASS independent NumPy replay of 40 selected neural states,20 validation selections per side,20 KRR states and unknown teachers',
         'neural_states':40,'learning_cells':20,'all_twenty_native_RRMS_under_10percent':all(r['native_RRMS']<.1 for r in rows),
         'max_forward_array_error':maxforward,'max_metric_error':maxmetric,'max_labels_and_output_array_error':maxlabels,
         'max_selected_validation_loss_error':maxselected,'max_teacher_error':maxteacher,'max_public_design_error':maxdesign,
         'max_KRR_saved_state_prediction_error':maxkrrestimate,'max_KRR_refit_prediction_error':maxkrrsolve,'max_KRR_candidate_validation_error':maxkrrvalidation,
         'KRR_numerical_note':'Independent matrix-product ordering and refitting differ by a few1e-9 in predictions for small-ridge ill-conditioned kernels; reported native RRMS replays within1e-10.',
         'source_fit_access':access,'selections':selections,'summaries':summaries,'rows':rows,
         'scientific_limits':['Fresh teacher is a12-unit tanh preparation map; its private weights enter data/truth generation, not source fit or selection.',
                              '48 real fit+16 real validation source observations per cell; zero unknown target preparation labels to source learners.',
                              'Known source/target physical operators and sector factors are supplied; source and equal-count target neural fits are separated.',
                              'Noise is an independently declared additive Gaussian instrument model, not a frequency Monte Carlo estimate.',
                              'KRR refits all64 source data after source-only validation over12 candidates; NN fits48 and selects using16.',
                              'All20 aggregate native10percent gates pass; source KRR and target-trained NN frequently outperform the transferred source NN. No neural or total-cost advantage is supported.',
                              'The pure operator is a finite-grade native charged observable with measured continuum error, not exact finite-L KZ.'],
         'reviewed_sha256':{'learning/pure_learning.py':sha(ROOT/'learning/pure_learning.py'),'learning/pure/RESULTS.json':sha(DATA/'RESULTS.json'),
                            'pure_probe/mean_frozen/PURE_ENSEMBLE_DESIGNS.npz':sha(input_path)}}
    (OUT/'PURE_LEARNING_REPLAY.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k not in ['rows','summaries','selections','scientific_limits','reviewed_sha256']},indent=2))
    return out
if __name__=='__main__':main()

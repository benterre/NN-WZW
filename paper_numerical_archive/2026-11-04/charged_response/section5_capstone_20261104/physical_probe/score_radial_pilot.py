from pathlib import Path
import json,itertools,time
import numpy as np
import torch
from radial_worker import PhysicalRadial,DT

ROOT=Path(__file__).resolve().parent

def relative_error(pred,target):
    return float(np.sqrt(np.vdot(pred-target,pred-target).real/np.vdot(target,target).real))

def full_reference(model,x):
    preds=[]
    for label,alpha,phi,entries in model.data:
        co=torch.stack([phi@(bra.T@ket).reshape(-1) for ket,bra in entries]).numpy()
        preds.append(np.array([[float(z)**(alpha+n) for n in range(model.D+1)] for z in x])@co)
    return np.stack(preds)

def main():
    assert (ROOT/'SOURCE_SELECTION_SEAL.json').exists()
    protocol=json.loads((ROOT/'RADIAL_PILOT_PROTOCOL.json').read_text())
    models={name:PhysicalRadial(ROOT/(name+'_physical_capability.npz')) for name in ['su2_3','su3_2']}
    states=[('Hardy',None,np.array([0.,0.,1.]),np.array([1.,0.,0.]))]
    for seed in protocol['training_seeds']:
        rng=np.random.default_rng(80100+seed);states.append(('Random',seed,rng.normal(size=3),rng.normal(size=3)))
        for arm,folder in [('SourceTrained','source_seed'),('TargetTrained','target_trained_seed')]:
            a=np.load(ROOT/(folder+str(seed))/'selected_radial.npz');states.append((arm,seed,a['vh'],a['vp']))
    rows=[];refs=[]
    with torch.no_grad():
        for name,model in models.items():
            x=model.cap['eval_x'];truth=model.cap['eval_y'];ref=full_reference(model,x)
            refs.append(dict(side=name,RRMS=relative_error(ref,truth),max_node_relative=max(float(np.max(np.linalg.norm(ref[c]-truth[c],axis=1)/np.linalg.norm(truth[c],axis=1))) for c in range(len(ref)))))
            for arm,seed,h,p in states:
                pr=model.predict(torch.tensor(h,dtype=DT),torch.tensor(p,dtype=DT),x).numpy()
                rows.append(dict(side=name,arm=arm,seed=seed,physical_test_RRMS=relative_error(pr,truth),finite_reference_RRMS=relative_error(pr,ref),vh=h.tolist(),vp=p.tolist()))
    summaries=[]
    for name in models:
        for arm in ['Hardy','Random','SourceTrained','TargetTrained']:
            v=[x['physical_test_RRMS'] for x in rows if x['side']==name and x['arm']==arm]
            summaries.append(dict(side=name,arm=arm,mean_RRMS=float(np.mean(v)),all_prescribed_RRMS=v))
    result=dict(scope='exploratory frozen small pilot; no confirmatory population claims or efficiency claims',
                protocol=protocol,reference_quality=refs,rows=rows,summary=summaries,
                interpretation='SourceTrained receives SU2 physical couplings/labels only; shared radial parent map evaluated on unseen SU3 labels. TargetTrained is a separately target-labelled comparator, not zero target observations.')
    (ROOT/'RADIAL_PILOT_RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'reference_quality':refs,'summary':summaries},indent=2))

if __name__=='__main__':main()

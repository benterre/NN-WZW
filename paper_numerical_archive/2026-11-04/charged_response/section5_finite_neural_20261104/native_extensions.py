"""Separately frozen reverse-direction and equal-total target-acquisition checks."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,sys,time
import numpy as np
import torch
import native_learning as N
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'learning/extensions';OUT.mkdir(exist_ok=True)

def freeze():
    p=OUT/'FROZEN_PROTOCOL.json';assert not p.exists()
    spec={'utc':datetime.now(timezone.utc).isoformat(),'status':'Separate prospective extension; forward-native outcomes known',
          'reverse_families':[410201,410202,410203,410204,410205],
          'reverse_frequency_bases':[1210000,1310000,1410000,1510000,1610000],
          'native_target_comparator':'Same128realobservations asforward sourcefit, independentlycontractedtargetview;samearchitecture/optimization/initializationseeds;noNNorcostsuperiorityclaim',
          'reverse_task':'Sourceis3x2array, targetis2x3array; actualsourceprobeγ(s), beta_target=-swapγ(s), noKZ',
          'primary_reverse_gate':'All5familiesx4widths native-targetRRMS<.10, retainallpools',
          'dependencies':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'native_learning.py',ROOT/'construction/finite_probe.py',ROOT/'identification/native_channel_duality.py']}}
    p.write_text(json.dumps(spec,indent=2)+'\n')

def target_comparator(row):
    f=row['family'];old=N.OUT/'confirmation'/f'family{f}';data=np.load(old/'source_data_and_state.npz');coef=data['hidden_preparation_coefficients']
    gamma_coef=-coef@N.T.SWAP.T
    source_seeds=data['source_frequency_seeds'];base=int(source_seeds[0])
    mt,_=N.native_design(N.S_T,base,target=True);mv,_=N.native_design(N.S_V,base+1000,xs=np.resize([.24,.69],8),target=True)
    y=N.apply(mt,N.phi(N.S_T)@gamma_coef);yv=N.apply(mv,N.phi(N.S_V)@gamma_coef)
    model,gamma,history=N.train(N.S_T,N.S_V,mt,mv,y,yv,f+100000)
    out=OUT/'native_target_comparator'/f'family{f}';out.mkdir(parents=True,exist_ok=True)
    torch.save(model.state_dict(),out/'target_model.pt')
    np.savez(out/'data.npz',target_fitting_design=mt,target_validation_design=mv,target_fit=y,target_validation=yv,gamma_prediction=gamma,s_test=N.S_E)
    scores=[]
    for L in [4,16,64,256]:
        pred=[];truth=[]
        for rep in range(3):
            z=np.load(old/f'target_L{L}_rep{rep}.npz');pred.append(N.apply(z['target_design'],gamma));truth.append(z['native_target_truth'])
        scores.append({'L':L,'native_target_only_equal_total_RRMS':N.rrms(np.array(pred),np.array(truth))})
    result={'family':f,'target_observations':128,'source_observations':0,'scores':scores,'selected_model':history}
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n');return result

def reverse_family(family,base):
    coef=np.random.default_rng(family).normal(size=(7,2))*N.STD
    ms,seeds=N.native_design(N.S_T,base,target=True);mv,vseeds=N.native_design(N.S_V,base+1000,xs=np.resize([.24,.69],8),target=True)
    y=N.apply(ms,N.phi(N.S_T)@coef);yv=N.apply(mv,N.phi(N.S_V)@coef)
    model,gamma,history=N.train(N.S_T,N.S_V,ms,mv,y,yv,family+100000)
    fitted=N.exact_source_fit(ms,mv,y,yv);gamma_ls=N.phi(N.S_E)@fitted
    out=OUT/'reverse'/f'family{family}';out.mkdir(parents=True,exist_ok=True)
    torch.save(model.state_dict(),out/'source_model.pt')
    np.savez(out/'source_data.npz',source_design=ms,source_validation_design=mv,source_observations=y,source_validation_observations=yv,
             source_frequency_seeds=seeds,validation_frequency_seeds=vseeds,hidden_coefficients=coef,source_prediction=gamma,
             source_LS_coefficients=fitted,s_train=N.S_T,s_validation=N.S_V,s_test=N.S_E)
    scores=[]
    for L in [4,16,64,256]:
        preds=[];truths=[];least=[];wrong=[]
        for rep in range(3):
            mt,pools=N.native_design(N.S_E,base+20000+L*1000+rep*10000,L,np.linspace(.11,.89,201),target=False)
            truth=N.apply(mt,-(N.phi(N.S_E)@coef)@N.T.SWAP.T);pred=N.apply(mt,-gamma@N.T.SWAP.T)
            ls=N.apply(mt,-gamma_ls@N.T.SWAP.T);bad=N.apply(mt,gamma)
            np.savez(out/f'target_L{L}_rep{rep}.npz',target_design=mt,truth=truth,prediction=pred,source_LS_prediction=ls,wrong_bridge_prediction=bad,target_frequency_seeds=pools)
            preds.append(pred);truths.append(truth);least.append(ls);wrong.append(bad)
        scores.append({'L':L,'native_reverse_RRMS':N.rrms(np.array(preds),np.array(truths)),
                       'source_LS_RRMS':N.rrms(np.array(least),np.array(truths)),
                       'wrong_bridge_RRMS':N.rrms(np.array(wrong),np.array(truths))})
    result={'family':family,'source_view':'3x2','source_real_observations':128,'target_observations':0,'scores':scores,'selected_model':history}
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print('reverse',family,scores,flush=True);return result

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:
        spec=json.loads((OUT/'FROZEN_PROTOCOL.json').read_text())
        for name,h in spec['dependencies'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h
        prior=json.loads((N.OUT/'CONFIRMATION.json').read_text())
        comparisons=[target_comparator(r) for r in prior['results']]
        reverse=[reverse_family(f,b) for f,b in zip(spec['reverse_families'],spec['reverse_frequency_bases'])]
        result={'protocol':spec,'equal_total_native_target':comparisons,'reverse':reverse,
                'reverse_all_cells_pass':all(s['native_reverse_RRMS']<.10 for r in reverse for s in r['scores']),
                'target_only_mean_by_width':{str(L):float(np.mean([r['scores'][i]['native_target_only_equal_total_RRMS'] for r in comparisons])) for i,L in enumerate([4,16,64,256])},
                'reverse_mean_by_width':{str(L):float(np.mean([r['scores'][i]['native_reverse_RRMS'] for r in reverse])) for i,L in enumerate([4,16,64,256])}}
        (OUT/'RESULTS.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['protocol','equal_total_native_target','reverse']},indent=2))

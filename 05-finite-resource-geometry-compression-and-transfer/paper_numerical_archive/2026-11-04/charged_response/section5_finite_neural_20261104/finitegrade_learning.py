"""Actual finite-neural angular charged-polynomial preparation learning.

Source observations and target truth are determinant contractions of the neural
polynomials. Exact KZ is a separate accuracy reference, never a fitted label.
"""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,sys
import numpy as np
import torch
import native_learning as N
ROOT=Path(__file__).resolve().parent
BANKS=ROOT/'identification/highwidth_frozen'
OUT=ROOT/'finitegrade_learning';OUT.mkdir(exist_ok=True)

def evaluate(z,side,x):
    cf=z[f'{side}_coefficients'];alphas=z[f'{side}_alphas'];normalizer=z[f'{side}_normalizer']
    raw=np.stack([np.array([[t**(alpha+n) for n in range(3)] for t in x])@c for c,alpha in zip(cf,alphas)])
    return raw.transpose(1,2,0)@normalizer

def freeze():
    path=OUT/'FROZEN_PROTOCOL.json';assert not path.exists()
    files=[Path(__file__),ROOT/'native_learning.py',BANKS/'REFERENCE.npz',BANKS/'PROTOCOL.json']+sorted(BANKS.glob('L*.npz'))
    spec={'utc':datetime.now(timezone.utc).isoformat(),'status':'FROZEN before new preparation-family outcomes; physical-bank diagnostic outcomes known',
          'families_forward':[510101,510102,510103,510104,510105],
          'families_reverse':[510201,510202,510203,510204,510205],
          'source_frequency_seed':940331,'heldout_target_frequency_seeds':[940332,940333,940334],
          'frequency_roles':'first-bank assignment fixed before its response scores; all four banks retained',
          'source_width':524288,'target_width':524288,'grade':2,
          'regulator':{'epsilon':.02,'lower':.001,'upper':400,'R':1.,'S':.5},
          'actual_probe':'Conditional-Wick-ordered charge+2/-2 physical Riesz polynomials, actual neural angular modes; x^alpha+n grade weights explicitly supplied',
          'source_observations':'96realfit+32realvalidation from24+8controlpreparations and2complexreadouts; no extraGaussianinstrumentnoise',
          'target_observations':'zero in source-transferred fit/selection; equal-totaltargetNN comparator separatelycharged128real',
          'unknown_preparation':'public7Fourierfamily, hidden14realcoefficients; actual sourceoutgoingprobe ell(s), pairedtarget incomingstateP0^-1ell(s)',
          'model':'Unchanged tanh32/tanh32/linear2,Adam.01,2000steps,sourcevalidationevery25',
          'test':'201heldoutpreparationcontrols;30heldoutxnodes from.105 to.395; eachcontrolpairedwithcyclingx;3heldoutneuralfrequencybanks',
          'primary_rule':'Native target RRMS<.10 in every new family/heldout-bank cell, both directions',
          'physical_reference_check':'Report actualnative and learnedprediction errors against independentlyintegratedfullKZ; report5%and10%rateswithoutchanginggates',
          'limits':'finitegradeangularsewnreadout, not allgrade or original barepointcharge6functional; no exactfiniteLaffine/KZclaim',
          'dependencies':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    path.write_text(json.dumps(spec,indent=2)+'\n')

def run_family(family,direction):
    reverse=direction=='B_to_A';side='target' if reverse else 'source';other='source' if reverse else 'target'
    trainbank=np.load(BANKS/'L524288_seed940331.npz');ref=np.load(BANKS/'REFERENCE.npz')
    pairing=ref['P0'].T if reverse else ref['P0'];inverse=np.linalg.inv(pairing)
    xs=np.resize([.1,.25,.4],len(N.S_T));xv=np.resize([.2,.345],len(N.S_V))
    # Physical outgoing source covector ell acts on the invariant-index row.
    hs=evaluate(trainbank,side,xs).transpose(0,2,1)
    hsv=evaluate(trainbank,side,xv).transpose(0,2,1)
    # A target-only comparator has the same public theory and preparation prior.
    ht=evaluate(trainbank,other,xs)@inverse;htv=evaluate(trainbank,other,xv)@inverse
    coef=np.random.default_rng(family).normal(size=(7,2))*N.STD
    ell=N.phi(N.S_T)@coef;ellv=N.phi(N.S_V)@coef
    ys=N.apply(hs,ell);ysv=N.apply(hsv,ellv)
    model,estimate,history=N.train(N.S_T,N.S_V,hs,hsv,ys,ysv,family+100000)
    exactcoef=N.exact_source_fit(hs,hsv,ys,ysv);exactell=N.phi(N.S_E)@exactcoef
    targetmodel,targetestimate,targethistory=N.train(N.S_T,N.S_V,ht,htv,N.apply(ht,ell),N.apply(htv,ellv),family+100000)
    out=OUT/direction/f'family{family}';out.mkdir(parents=True,exist_ok=True)
    torch.save(model.state_dict(),out/'source_model.pt');torch.save(targetmodel.state_dict(),out/'target_equal_total_model.pt')
    np.savez(out/'source_data.npz',source_design=hs,source_validation_design=hsv,source_values=ys,source_validation_values=ysv,
             target_only_design=ht,target_only_validation_design=htv,target_only_values=N.apply(ht,ell),target_only_validation_values=N.apply(htv,ellv),
             hidden_preparation_coefficients=coef,source_prediction=estimate,target_only_prediction=targetestimate,
             source_LS_coefficients=exactcoef,s_train=N.S_T,s_validation=N.S_V,s_test=N.S_E,P0=pairing)
    # Use exact archived target x nodes; no interpolation of KZ solutions.
    indices=np.array([i for i,x in enumerate(ref['x']) if .105-1e-12<=x<=.395+1e-12 and abs(x-.2)>1e-12 and abs(x-.25)>1e-12])
    chosen=np.resize(indices,len(N.S_E));xe=ref['x'][chosen]
    truth_ell=N.phi(N.S_E)@coef
    exactH=ref[f'{other}_full_KZ'][chosen]@inverse
    fulltruth=N.apply(exactH,truth_ell)
    rows=[]
    for seed in [940332,940333,940334]:
        bank=np.load(BANKS/f'L524288_seed{seed}.npz');nativeH=evaluate(bank,other,xe)@inverse
        truth=N.apply(nativeH,truth_ell);pred=N.apply(nativeH,estimate)
        ls=N.apply(nativeH,exactell);direct=N.apply(nativeH,targetestimate)
        wrongH=evaluate(bank,other,xe)@inverse@np.diag([1.,-1.]);wrong=N.apply(wrongH,estimate)
        per=np.linalg.norm(pred-truth,axis=1)/np.maximum(np.linalg.norm(truth,axis=1),1e-30)
        rows.append({'target_frequency_seed':seed,'native_prediction_RRMS':N.rrms(pred,truth),
                     'source_LS_native_RRMS':N.rrms(ls,truth),'equal_total_target_NN_RRMS':N.rrms(direct,truth),
                     'wrong_pairing_RRMS':N.rrms(wrong,truth),
                     'actual_native_to_full_KZ_RRMS':N.rrms(truth,fulltruth),
                     'prediction_to_full_KZ_RRMS':N.rrms(pred,fulltruth),
                     'maximum_per_preparation_native_relative_error':float(per.max()),
                     'native_preparations_above_10percent':int(np.count_nonzero(per>.1))})
        np.savez(out/f'target_seed{seed}.npz',x=xe,target_design=nativeH,native_target_truth=truth,
                 transferred_prediction=pred,source_LS_prediction=ls,target_only_prediction=direct,
                 full_KZ_reference=fulltruth,wrong_pairing_prediction=wrong)
    result={'direction':direction,'family':family,'source_fit_real_observations':96,'source_validation_real_observations':32,
            'source_primary_target_observations':0,'target_comparator_real_observations':128,
            'selected_source_model':history,'selected_target_model':targethistory,'rows':rows}
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(direction,family,[(r['target_frequency_seed'],round(r['native_prediction_RRMS'],5),round(r['prediction_to_full_KZ_RRMS'],5)) for r in rows],flush=True)
    return result

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:
        spec=json.loads((OUT/'FROZEN_PROTOCOL.json').read_text())
        for n,h in spec['dependencies'].items():assert hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h,n
        results=[]
        for direction,families in [('A_to_B',spec['families_forward']),('B_to_A',spec['families_reverse'])]:
            for family in families:results.append(run_family(family,direction))
        summary=[]
        for direction in ['A_to_B','B_to_A']:
            rows=[row for family in results if family['direction']==direction for row in family['rows']]
            summary.append({'direction':direction,'five_families':True,'heldout_frequency_banks':3,
                            'mean_native_prediction_RRMS':float(np.mean([r['native_prediction_RRMS'] for r in rows])),
                            'mean_prediction_to_full_KZ_RRMS':float(np.mean([r['prediction_to_full_KZ_RRMS'] for r in rows])),
                            'mean_actual_native_to_KZ_RRMS':float(np.mean([r['actual_native_to_full_KZ_RRMS'] for r in rows])),
                            'mean_equal_total_target_NN_RRMS':float(np.mean([r['equal_total_target_NN_RRMS'] for r in rows])),
                            'maximum_native_prediction_RRMS':float(max(r['native_prediction_RRMS'] for r in rows)),
                            'primary_all_family_bank_cells_pass':all(r['native_prediction_RRMS']<.10 for r in rows)})
        report={'status':'COMPLETED_FROZEN_ACTUAL_FINITE_NEURAL_CHARGED_PROBE_STUDY','protocol':spec,'results':results,'summary':summary}
        (OUT/'RESULTS.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(summary,indent=2))

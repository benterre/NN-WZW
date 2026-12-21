"""Full two-stage finite-L NNFT charged mode-sewing preparation learning.

No conditional-only labels and no Wick-of-mean substitution. All finite-L
operator expectations include shared-frequency collision partitions.
"""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,sys
import numpy as np
import torch
import native_learning as N
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'ensemble_learning';OUT.mkdir(exist_ok=True)
EXPECT=ROOT/'ensemble_mode/FINITE_L_MODE_EXPECTATIONS.npz'
REFERENCE=ROOT/'identification/highwidth_frozen/REFERENCE.npz'
WIDTHS=[4,16,64,256,32768,131072,524288,2097152]

def matrix(z,ref,side,L,x):
    name='su2_3' if side=='source' else 'su3_2'
    cf=z[f'L{L}_{name}_coefficients'];aa=ref[f'{side}_alphas'];norm=ref[f'{side}_normalizer']
    raw=np.stack([np.array([[t**(alpha+n) for n in range(3)] for t in x])@c for c,alpha in zip(cf,aa)])
    return raw.transpose(1,2,0)@norm

def freeze():
    path=OUT/'FROZEN_PROTOCOL.json';assert not path.exists()
    files=[Path(__file__),ROOT/'native_learning.py',EXPECT,REFERENCE,ROOT/'ensemble_mode/exact_mode_expectation.py',ROOT/'ensemble_mode/MODE_POLYNOMIALS.npz']
    spec={'utc':datetime.now(timezone.utc).isoformat(),'status':'Prospective fullNNFTensemblepreparationconfirmation; priorconditionallearning andbasisaccuracyoutcomes known',
          'source_width':131072,'target_widths':WIDTHS,
          'families_forward':[610101,610102,610103,610104,610105],
          'families_reverse':[610201,610202,610203,610204,610205],
          'source_measurements':'48nonzerorealsfit+16nonzerorealsvalidation; frequencyaveragedmode-sewingobservablesaretheoreticallyreal;knownzeroimaginarychannelsarenotadditionalmeasurements',
          'primary_target_preparation_measurements':0,'equal_total_target_comparator_measurements':64,
          'basis_cost':'bothsourceandtargetunitpreparationresponseoperatorscomputedfrompublicfieldlaw;notzero targetbasiscomputation',
          'neural_model':'samechosen tanh32/tanh32/linear2,Adam.01,2000steps,validation25;no settingsweep',
          'latent_family':'samepublic7Fourierfamily;hidden14realcoefficientsofactualprobe-pairtensorweights;newindependentfamilies',
          'source_x':'cycle.1,.25,.4;validation.2,.345',
          'test':'201newpreparationcontrols;cyclingstrictlyunseengeometrynodesfromexistingrefgrid,excludeallfit/valx',
          'primary_prediction_gate':'nativefulltwo-stageNNFTtargetRRMS<.10 inallfamilies,widths,directions',
          'physical_reference_gate':'atpredeclaredhighwidths>=32768 reportboth5%and10%native+predictionvsKZ;lowwidthfailuresretained;noallwidthCFTclaim',
          'scope':'actualfinitegradeconditionallyWickorderedchargedangularpolynomialsaveragedoveroriginalfrequencylaw;suppliedgradepowers;notallgradebarepointidentity',
          'dependencies':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    path.write_text(json.dumps(spec,indent=2)+'\n')

def family_run(family,direction):
    reverse=direction=='B_to_A';side='target' if reverse else 'source';other='source' if reverse else 'target'
    z=np.load(EXPECT);ref=np.load(REFERENCE);pair=ref['P0'].T if reverse else ref['P0'];inverse=np.linalg.inv(pair)
    xs=np.resize([.1,.25,.4],24);xv=np.resize([.2,.345],8)
    hs=matrix(z,ref,side,131072,xs).transpose(0,2,1);hv=matrix(z,ref,side,131072,xv).transpose(0,2,1)
    ht=matrix(z,ref,other,131072,xs)@inverse;htv=matrix(z,ref,other,131072,xv)@inverse
    assert max(abs(hs.imag).max(),abs(hv.imag).max(),abs(ht.imag).max(),abs(htv.imag).max())<1e-12
    coef=np.random.default_rng(family).normal(size=(7,2))*N.STD
    values=N.phi(N.S_T)@coef;validation=N.phi(N.S_V)@coef
    y=N.apply(hs,values);yv=N.apply(hv,validation)
    model,prediction,history=N.train(N.S_T,N.S_V,hs,hv,y,yv,family+100000)
    exactcoef=N.exact_source_fit(hs,hv,y,yv);least=N.phi(N.S_E)@exactcoef
    target_model,target_prediction,target_history=N.train(N.S_T,N.S_V,ht,htv,N.apply(ht,values),N.apply(htv,validation),family+100000)
    out=OUT/direction/f'family{family}';out.mkdir(parents=True,exist_ok=True)
    torch.save(model.state_dict(),out/'source_model.pt');torch.save(target_model.state_dict(),out/'target_equal_total.pt')
    np.savez(out/'source_data.npz',source_design=hs,source_validation_design=hv,source_values=y,source_validation_values=yv,
             target_design=ht,target_validation_design=htv,target_values=N.apply(ht,values),target_validation_values=N.apply(htv,validation),
             hidden_preparation_coefficients=coef,source_prediction=prediction,target_prediction=target_prediction,
             source_LS_coefficients=exactcoef,s_train=N.S_T,s_validation=N.S_V,s_test=N.S_E,P0=pair)
    keep=np.array([i for i,x in enumerate(ref['x']) if .105-1e-12<=x<=.395+1e-12 and not any(np.isclose(x,v) for v in [.1,.2,.25,.345,.4])])
    indices=np.resize(keep,len(N.S_E));xe=ref['x'][indices]
    ell=N.phi(N.S_E)@coef;KZ=ref[f'{other}_full_KZ'][indices]@inverse;kztruth=N.apply(KZ,ell)
    rows=[]
    for L in WIDTHS:
        h=matrix(z,ref,other,L,xe)@inverse
        truth=N.apply(h,ell);pred=N.apply(h,prediction);ls=N.apply(h,least);direct=N.apply(h,target_prediction)
        bad=N.apply(matrix(z,ref,other,L,xe)@inverse@np.diag([1.,-1.]),prediction)
        per=np.linalg.norm(pred-truth,axis=1)/np.maximum(np.linalg.norm(truth,axis=1),1e-30)
        rows.append({'L':L,'native_full_ensemble_target_RRMS':N.rrms(pred,truth),
                     'prediction_to_full_KZ_RRMS':N.rrms(pred,kztruth),'actual_native_to_full_KZ_RRMS':N.rrms(truth,kztruth),
                     'exact_source_LS_native_RRMS':N.rrms(ls,truth),'equal_total_target_NN_RRMS':N.rrms(direct,truth),
                     'wrong_pairing_native_RRMS':N.rrms(bad,truth),'maximum_per_preparation_native_relative_error':float(per.max()),
                     'preparations_above_10percent':int(np.count_nonzero(per>.1))})
        np.savez(out/f'target_L{L}.npz',x=xe,target_operator=h,native_target_truth=truth,
                 transferred_prediction=pred,source_LS_prediction=ls,direct_target_prediction=direct,
                 full_KZ_reference=kztruth,wrong_pairing_prediction=bad)
    result={'direction':direction,'family':family,'source_fit_measurements':48,'source_validation_measurements':16,
            'target_preparation_measurements':0,'target_comparator_measurements':64,
            'source_model':history,'target_model':target_history,'rows':rows}
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(direction,family,'highwidth',[(r['L'],round(r['native_full_ensemble_target_RRMS'],5),round(r['prediction_to_full_KZ_RRMS'],5)) for r in rows if r['L']>=32768],flush=True)
    return result

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:
        spec=json.loads((OUT/'FROZEN_PROTOCOL.json').read_text())
        for p,h in spec['dependencies'].items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p
        results=[family_run(f,d) for d,ff in [('A_to_B',spec['families_forward']),('B_to_A',spec['families_reverse'])] for f in ff]
        summary=[]
        for direction in ['A_to_B','B_to_A']:
            for L in WIDTHS:
                rows=[r for f in results if f['direction']==direction for r in f['rows'] if r['L']==L]
                summary.append({'direction':direction,'L':L,'native_RRMS':float(np.mean([r['native_full_ensemble_target_RRMS'] for r in rows])),
                                'prediction_KZ_RRMS':float(np.mean([r['prediction_to_full_KZ_RRMS'] for r in rows])),
                                'actual_native_KZ_RRMS':float(np.mean([r['actual_native_to_full_KZ_RRMS'] for r in rows])),
                                'equal_total_target_NN_RRMS':float(np.mean([r['equal_total_target_NN_RRMS'] for r in rows])),
                                'all_five_families_native_pass':all(r['native_full_ensemble_target_RRMS']<.10 for r in rows)})
        report={'status':'COMPLETED_TRUE_TWO_STAGE_FINITE_NEURAL_PREPARATION_LEARNING',
                'protocol':spec,'results':results,'summary':summary,
                'all_primary_native_cells_pass':all(r['native_full_ensemble_target_RRMS']<.10 for f in results for r in f['rows'])}
        (OUT/'RESULTS.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps([r for r in summary if r['L']>=32768],indent=2))

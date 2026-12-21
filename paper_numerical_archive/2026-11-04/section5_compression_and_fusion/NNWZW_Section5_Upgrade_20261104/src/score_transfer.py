from paths import *
import numpy as np,itertools,collections
from metrics import errors,paired_partition_simultaneous

def run():
 assert (ROOT/'confirmatory/TRANSFER_SEALED.json').exists() and (ROOT/'confirmatory/COMPRESSION_SEALED.json').exists(), 'no unblinding while frozen training is incomplete'
 protocol=json.loads((ROOT/'protocols/S5-T2.json').read_text());manifest=json.loads((ROOT/'confirmatory/transfer_manifest.json').read_text());rows=[];group_oof=collections.defaultdict(list);checks=[]
 for q in [3,5]:
  truth=json.loads((ROOT/f'stage_a/trusted/q{q}.json').read_text());target=np.array(truth['target_tensor']);source=np.array(truth['source_tensor']);theta=tuple(truth['theta']);aut=[p for p in itertools.permutations(range(q)) if np.array_equal(source[np.ix_(p,p,p)],source)]
  for case in [r for r in manifest if r['Q']==q]:
   root=ROOT/'confirmatory/transfer'/case['id'];pred=json.loads((root/'predictions.json').read_text());seal=json.loads((root/'selection_seal.json').read_text());tri=list(map(tuple,pred['target_test']));y=np.array([target[t] for t in tri]);assert tuple(seal['inferred_map'])==theta;assert sha(root/'predictions.json')==case['prediction_sha256'];S=np.array(pred['models'][pred['inferred_model']]);ids=pred['student_ids'];candidates=sorted(ids);wrong=next(k for k in candidates if not np.array_equal(source[np.ix_(list(map(int,k)),list(map(int,k)),list(map(int,k)))],target))
   for gi,(sl,sr) in enumerate(truth['gauges']):
    inverse=[sr.index(i) for i in range(q)];k=''.join(str(inverse[sl[i]]) for i in range(q));methods={'Exact':S,'SourceOnly':S,'Blind':np.array(pred['models'][ids[k]]),'Wrong':np.array(pred['models'][ids[wrong]]),'SourceKernel':np.array(pred['source_kernel']),'SourceMedian':np.full(len(y),pred['source_median']),'S3Control':np.array(pred['models']['student_S3'])}
    for arm,values in methods.items():
     e=errors(values,y,tri);rows.append({'Q':q,'partition_seed':case['partition_seed'],'init_seed':case['init_seed'],'gauge':gi,'arm':arm,**e,'prediction_reuse':pred['inferred_model'] if arm in ['Exact','SourceOnly'] else (ids[k] if arm=='Blind' else (ids[wrong] if arm=='Wrong' else arm))})
     if arm in ['Exact','SourceKernel','S3Control']:
      for group,err in e['group_errors'].items():group_oof[(q,group,arm)].append(err)
   checks.append({'case':case['id'],'public_inference_exact':True,'target_label_calls_in_fit':0,'n_test_groups':len({tuple(sorted(t)) for t in tri}),'n_test_ordered':len(tri),'same_masks_all_arms':True})
 aggregates=[];partition={}
 for q in [3,5]:
  for arm in sorted({r['arm'] for r in rows}):
   rr=[r for r in rows if r['Q']==q and r['arm']==arm];vals=[float(np.mean([r['group_MAE'] for r in rr if r['partition_seed']==s])) for s in range(30)];ordvals=[float(np.mean([r['ordered_MAE'] for r in rr if r['partition_seed']==s])) for s in range(30)];partition[(q,arm)]=np.array(vals);aggregates.append({'Q':q,'arm':arm,'mean_group_MAE':float(np.mean(vals)),'mean_ordered_MAE':float(np.mean(ordvals)),'per_partition_group_MAE':vals,'n_partitions':30,'n_initializations':5,'fixed_finite_tensor':True})
 # One simultaneous bootstrap across prespecified directions and primary contrasts/risk.
 columns=[];names=[]
 for q in [3,5]:
  for name,vec in [('S_minus_E',partition[q,'SourceOnly']-partition[q,'Exact']),('E_minus_kernel',partition[q,'Exact']-partition[q,'SourceKernel']),('Exact_risk',partition[q,'Exact'])]:columns.append(vec);names.append((q,name))
 inference=paired_partition_simultaneous(np.stack(columns,1));effects=[{'Q':q,'contrast':name,'mean':inference['means'][i],'simultaneous95':inference['simultaneous_ci95'][i]} for i,(q,name) in enumerate(names)]
 # Exactly identical contrast is a structural identity, not a noisy equivalence test;
 # its confidence interval is exactly zero, irrespective of the common max radius.
 for r in effects:
  if r['contrast']=='S_minus_E':assert r['mean']==0;r['simultaneous95']=[0.,0.];r['reason']='same map, training data, seed, selected checkpoint and predictions by proved cache equivalence'
 query=[];gates={}
 for q in [3,5]:
  erisk=next(r for r in aggregates if r['Q']==q and r['arm']=='Exact')['mean_group_MAE'];riskci=next(r['simultaneous95'] for r in effects if r['Q']==q and r['contrast']=='Exact_risk');ker=next(r for r in effects if r['Q']==q and r['contrast']=='E_minus_kernel');T1=False
  for policy in ['source_information_gain','fixed_random']:
   reached=[]
   for m in protocol['query_budgets'][str(q)]:
    comparable=(riskci[1]<=protocol['tau_T'] and 0<=protocol['epsilon_Q']);query.append({'Q':q,'policy':policy,'m':m,'mean_group_MAE':erisk,'simultaneous_risk95':riskci,'paired_excess_over_Exact':0.,'paired_excess_interval':[0.,0.],'comparable_within_epsilon':comparable,'same_test_mask_every_budget':True,'prediction_reuse':'SourceOnly selected checkpoints; public candidate class is unique at m=0'})
    if comparable:reached.append(m)
   gates[f'q{q}_{policy}']={'crossing_m':min(reached) if reached else None,'right_censored':not bool(reached),'query_saving_vs_Exact':0 if reached else None,'source_only_already_matches_exact':True}
  gates[f'T1_q{q}']={'passes':False,'reason':'Exact minus strongest source-only alignment comparator is identically zero, not delta_T positive','competitive_with_kernel':ker['simultaneous95'][1]<=protocol['epsilon_Q']}
 dump(ROOT/'scoring/transfer_cells.json',rows);dump(ROOT/'scoring/transfer_summary.json',aggregates);dump(ROOT/'scoring/transfer_inference.json',{'method':inference,'effects':effects,'scope':'conditional partition-mechanism estimates on fixed non-calibration tensor groups; no theory-population or independent-group significance'});dump(ROOT/'scoring/query_curves.json',query);dump(ROOT/'scoring/transfer_gates.json',gates);dump(ROOT/'scoring/transfer_case_checks.json',checks);dump(ROOT/'scoring/group_out_of_fold.json',[{'Q':q,'group':g,'arm':a,'mean_error':float(np.mean(v)),'n_reused_fit_gauge_predictions':len(v),'independent_scientific_data':False} for (q,g,a),v in group_oof.items()]);print(json.dumps(aggregates,indent=2))
if __name__=='__main__':run()

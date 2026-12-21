"""Isolated post-training target scorer. Does not train or change predictions."""
from common import *
from scipy.stats import t as student_t
from collections import defaultdict
OUT=BASE/'new_grouped';t0=time.time();cpu=time.process_time()
preds=json.loads((OUT/'predictions.json').read_text());cells=[];splits=[];logs=[]
for run in preds:
 label=run['pair'];rec=next(x for x in PAIRS if x[0]==label);_,L,R,q,_=rec;p=G.load_pair(label,L,R);tri=list(map(tuple,run['triples']));idx={u:i for i,u in enumerate(tri)};test=list(map(tuple,run['target_test']));ii=[idx[u] for u in test];y=np.array([p['ML'][u] for u in test]);cache={r['model_id']:np.array(r['predictions']) for r in run['cache']}
 c=float(np.mean(abs(cache[run['certified_model']][ii]-y)));vals=[]
 for reuse in run['reuse']:
  b=float(np.mean(abs(cache[reuse['blind']][ii]-y)));vals.append(b);cells.append({'pair':label,'split_seed':run['split_seed'],'gauge':reuse['gauge'],'certified_mae':c,'blind_mae':b,'blind_minus_certified':b-c,'n_test':len(test),'certified_model':reuse['certified'],'blind_model':reuse['blind']})
 grouped=defaultdict(list)
 for u,v in zip(test,y):grouped[group(u)].append(v)
 floors={'symmetry_oracle_mae':float(sum(abs(np.array(v)-np.median(v)).sum() for v in grouped.values())/len(y)),'symmetry_oracle_mse':float(sum(((np.array(v)-np.mean(v))**2).sum() for v in grouped.values())/len(y))}
 splits.append({'pair':label,'split_seed':run['split_seed'],'certified_mae':c,'blind_mae':float(np.mean(vals)),'blind_minus_certified':float(np.mean(vals))-c,'group_counts':run['group_counts'],'ordered_counts':run['ordered_counts'],'source_fitted_constant_mae':float(abs(y-run['source_train_median']).mean()),'fixed_zero_constant_mae':float(abs(y).mean()),'fixed_one_constant_mae':float(abs(y-1).mean()),'eval_oracle_constant_mae':float(abs(y-np.median(y)).mean()),'eval_oracle_constant':float(np.median(y)),**floors})
 logs.append({'pair':label,'split_seed':run['split_seed'],'stage':'FINAL_SCORER_AFTER_ALL_MODELS_FROZEN','target_labels_read':test,'learner_receives_scores':False,'predictions_sha256':sha(OUT/'predictions.json')})
summary=[]
for label,*_ in PAIRS:
 rr=[r for r in splits if r['pair']==label];x=np.array([r['blind_minus_certified'] for r in rr]);half=float(student_t.ppf(.975,4)*x.std(ddof=1)/np.sqrt(5))
 summary.append({'pair':label,'certified_mae':float(np.mean([r['certified_mae'] for r in rr])),'blind_mae':float(np.mean([r['blind_mae'] for r in rr])),'paired_mean':float(x.mean()),'paired_ci95':[float(x.mean()-half),float(x.mean()+half)],'per_split_effect':x.tolist(),'splits_positive':int((x>0).sum()),'source_fitted_constant_mae':float(np.mean([r['source_fitted_constant_mae'] for r in rr])),'eval_oracle_constant_mae':float(np.mean([r['eval_oracle_constant_mae'] for r in rr])),'fixed_zero_constant_mae':float(np.mean([r['fixed_zero_constant_mae'] for r in rr])),'symmetry_oracle_mae':float(np.mean([r['symmetry_oracle_mae'] for r in rr])),'uncertainty_unit':'5 split means; Student t df4; fixed gauge set and one initialization per split; finite fixed data; approximate conditional variability, no population or equivalence guarantee'})
write(OUT/'scored_cells.json',cells);write(OUT/'per_split_scores.json',splits);write(OUT/'summary.json',summary);write(OUT/'scorer_access_log.json',logs);write(OUT/'scoring_execution.json',{'wall_seconds':time.time()-t0,'cpu_seconds':time.process_time()-cpu,'gauge_cells_scored':len(cells),'target_test_label_reads_with_repeated_splits':sum(r['ordered_counts'][2] for r in splits),'distinct_model_fits_from_manifest':len(json.loads((OUT/'model_manifest.json').read_text()))})
print(json.dumps(summary,indent=2))

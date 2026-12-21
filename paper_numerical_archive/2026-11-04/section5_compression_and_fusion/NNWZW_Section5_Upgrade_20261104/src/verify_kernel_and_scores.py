from paths import *
import numpy as np,math,time,collections
start=time.perf_counter();cpu=time.process_time();manifest=json.loads((ROOT/'confirmatory/transfer_manifest.json').read_text());cells=json.loads((ROOT/'scoring/transfer_cells.json').read_text());index={}
for row in cells:index.setdefault((row['Q'],row['partition_seed'],row['init_seed']),[]).append(row)
records=[]
for job in manifest:
 out=ROOT/'confirmatory/transfer'/job['id'];cap=json.loads((ROOT/'confirmatory/transfer_capabilities'/job['id']/'job.json').read_text());pred=json.loads((out/'predictions.json').read_text());seal=json.loads((out/'selection_seal.json').read_text());state=np.load(out/'kernel_state.npz');source=cap['metadata']['source'];x=(np.array(source['features'])-state['mean'])/state['scale'];rng=np.random.default_rng(4152026);W=rng.standard_normal((x.shape[1],32));phase=rng.uniform(0,2*np.pi,32);enc=np.cos(x@W+phase);embedding=np.stack([enc[o].mean(0) for o in source['orbits']]);assert np.max(abs(embedding-state['embedding']))<1e-12
 k=seal['inferred_map'];ts=[tuple(k[a] for a in t) for t in pred['target_test']];a,b,c=[embedding[np.array(ts)[:,i]] for i in range(3)];features=np.column_stack((a+b,a*b,c));K=np.exp(-np.mean((features[:,None,:]-state['train_x'][None,:,:])**2,axis=2)/float(state['kernel_scale']));calculated=K@state['alpha'];kerr=float(max(abs(calculated-pred['source_kernel'])));assert kerr<1e-10
 # Independent metric on every saved arm/gauge row.
 truth=json.loads((ROOT/f'stage_a/trusted/q{job["Q"]}.json').read_text());y=np.array([truth['target_tensor'][t[0]][t[1]][t[2]] for t in pred['target_test']]);scored=index[job['Q'],job['partition_seed'],job['init_seed']];maximum=0.
 for row in scored:
  arm=row['arm']
  if arm=='SourceKernel':values=calculated
  elif arm=='SourceMedian':values=np.full(len(y),pred['source_median'])
  elif arm=='S3Control':values=np.array(pred['models']['student_S3'])
  else:values=np.array(pred['models'][row['prediction_reuse']])
  groups=collections.defaultdict(list)
  for t,p,v in zip(pred['target_test'],values,y):groups[tuple(sorted(t))].append(abs(p-v))
  metric=math.fsum(math.fsum(v)/len(v) for v in groups.values())/len(groups);maximum=max(maximum,abs(metric-row['group_MAE']))
 assert maximum<1e-10
 # A source-fitted median may have nonunique minimizers; verify loss optimality.
 labels=np.array(cap['source_fit_labels']);g=[tuple(sorted(t)) for t in cap['source_fit']];counts=collections.Counter(g);weights=np.array([1/counts[key]/len(counts) for key in g]);loss=lambda c:float(weights@abs(labels-c));assert loss(pred['source_median'])<=min(loss(c) for c in set(labels))+1e-12
 records.append({'job':job['id'],'kernel_prediction_max':kerr,'all_arm_score_max':maximum,'source_median_is_permitted_weighted_minimizer':True})
dump(ROOT/'replay/kernel_and_scores.json',{'jobs':records,'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,'all_scored_rows_verified':len(cells),'method':'separate RFF/kernel forward and Python fsum metrics; no training loss/metric function imported'})
# Verify both frozen protocol inputs after all execution without changing them.
for name in ['S5-T2','S5-C2']:
 protocol=json.loads((ROOT/f'protocols/{name}.json').read_text())
 for p,h in protocol['dependencies_sha256'].items():assert sha(ROOT/p)==h,p
print('Kernel and score replay complete:',len(records),'jobs;',len(cells),'scored rows')

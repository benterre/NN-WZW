from common import *
import csv
from scipy.stats import t as student_t
OUT=BASE/'corrected'
def interval(values):
 x=np.array(values,float);half=float(student_t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)));return {'mean':float(x.mean()),'ci95':[float(x.mean()-half),float(x.mean()+half)],'n_split_clusters':len(x),'per_split':x.tolist(),'method':'paired split-mean Student t, df4; initialization and fixed gauge ensemble averaged within split; conditional descriptive uncertainty with only five splits and one fixed finite dataset'}
rows=list(csv.DictReader((ORIGINAL/'campaigns/level_rank_gauge_transfer_confirmation_v1/mlp_results.csv').open()));means=[];effects=[];byinit=[]
for pair in sorted(set(r['pair'] for r in rows)):
 rr=[r for r in rows if r['pair']==pair];idx={(r['method'],int(r['gauge']),int(r['split_seed']),int(r['init_seed'])):float(r['target_mae']) for r in rr}
 for method in C.METHODS:
  mean=float(np.mean([float(r['target_mae']) for r in rr if r['method']==method]));means.append({'pair':pair,'experiment':'original_calibration_excluded','method':method,'mean_mae':mean,'source':'mlp_results.csv target_mae; identical-mask within gauge'})
  for ss in range(5):
   for ini in range(5):
    arr=[float(r['target_mae']) for r in rr if r['method']==method and int(r['split_seed'])==ss and int(r['init_seed'])==ini];byinit.append({'pair':pair,'method':method,'split_seed':ss,'init_seed':ini,'mean_over_relabelings':float(np.mean(arr))})
 for a,b in [('BLIND_IDENTITY','CERTIFIED'),('WRONG_RANDOM','CERTIFIED'),('GREEDY_MSTAR','CERTIFIED'),('WRONG_RANDOM','BLIND_IDENTITY')]:
  vals=[]
  for ss in range(5):
   ds=[v-idx[(b,gi,s,i)] for (m,gi,s,i),v in idx.items() if m==a and s==ss];vals.append(float(np.mean(ds)))
  effects.append({'pair':pair,'experiment':'original_calibration_excluded','contrast':a+' - '+b,**interval(vals),'equivalence':'not asserted; old pooled-cell bootstrap invalidates independent-cell interpretation'})
late=json.loads((BASE/'original/oct23/frozen_gauge_threeway_summary.json').read_text())
for r in late['results']:
 effects.append({'pair':r['pair'],'experiment':'original_ordered_heldout','contrast':'BLIND_IDENTITY - CERTIFIED',**interval(r['by_split_effect']),'evidence_limit':'computed from saved per-split effects in summary; original 280-row CSV and checkpoints absent from searched locations'})
 for method,key in [('CERTIFIED','certified_mean_test_mae'),('BLIND_IDENTITY','blind_mean_test_mae')]:means.append({'pair':r['pair'],'experiment':'original_ordered_heldout','method':method,'mean_mae':r[key],'source':'saved Oct23 summary; not newly generated predictions'})
write(OUT/'original_score_means.json',means);write(OUT/'original_clustered_effects.json',effects);write(OUT/'confirmation_per_split_initialization.json',byinit)
# Oracle symmetry floors on precisely the scored subsets (uniform orbit-triple weighting).
gm=json.loads((OUT/'gauge_mappings_and_masks.json').read_text());parts=json.loads((OUT/'partition_assertions.json').read_text());floorrows=[]
def floor(M,triples):
 ys=defaultdict(list)
 for u in triples:ys[group(tuple(u))].append(M[tuple(u)])
 return {'symmetric_oracle_mae':float(sum(np.abs(np.array(v)-np.median(v)).sum() for v in ys.values())/len(triples)),'symmetric_oracle_mse':float(sum(((np.array(v)-np.mean(v))**2).sum() for v in ys.values())/len(triples))}
from collections import defaultdict
for lab,L,R,q,_ in C.PAIRS:
 gl=f'SU({L[0]})_{L[1]} <-> SU({R[0]})_{R[1]}';p=G.load_pair(gl,L,R)
 for r in gm[gl]:floorrows.append({'pair':lab,'experiment':'calibration_excluded','gauge':r['gauge'],**floor(p['ML'],r['evaluation_original'])})
 for r in parts:
  if r['pair']==gl and r['experiment']=='ordered_heldout':floorrows.append({'pair':lab,'experiment':'ordered_heldout','split_seed':r['split_seed'],**floor(p['ML'],r['target']['test'])})
write(OUT/'identical_mask_symmetry_floors.json',floorrows)
print(json.dumps(effects,indent=2))

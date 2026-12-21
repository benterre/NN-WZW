"""Trusted data/partition preparation. Never imported by learner processes."""
from paths import *
import numpy as np,itertools,math,collections
import run_gauge_transfer_v1 as G
import run_level_rank_alignment_atlas_v1 as A
from public_alignment import infer_map,mask_consistent_maps,multiset,map_triple
from transfer_model import Model,pool_matrix,group_weights

def prepare():
 private=ROOT/'stage_a/trusted';public=ROOT/'stage_a/public';rows=[]
 trials=json.loads((OLD/'campaigns/level_rank_gauge_transfer_v1/gauge_trials.json').read_text())
 for q,L,R in [(3,(2,5),(5,2)),(5,(3,4),(4,3))]:
  label=f'SU({L[0]})_{L[1]} <-> SU({R[0]})_{R[1]}';p=G.load_pair(label,L,R);tri=p['TRI'];theta=p['theta'];groups=sorted(set(map(multiset,tri)));rng=np.random.default_rng(440211+q)
  # Pool chosen without fusion values or effect scores. Q3 uses the sole all-distinct group.
  calibration=[(0,1,2)] if q==3 else [groups[i] for i in rng.permutation(len(groups))[:7]]
  available=[g for g in groups if g not in calibration];ntest=2 if q==3 else 7;nvalid=2 if q==3 else 5
  canonical_pool=[t for t in tri if multiset(t) in calibration and t[0]<=t[1]];assert len(canonical_pool)>=3
  meta={}
  for side,nk,d in [('target',L,p['left']),('source',R,p['right'])]:
   meta[side]={'N':nk[0],'K':nk[1],'parts':d.parts,'orbits':d.orbits,'features':A.side_features(*nk,d).tolist(),'feature_convention':'unscaled full_local, C2/index doubled; train-only primary centering/scaling and learned orbit pooling'}
  inferred=infer_map(meta['target'],meta['source']);assert inferred==theta
  gauges=trials[label]['trials'][:36 if q==3 else 20];gcheck=[]
  for sl,sr in gauges:
   def relabel(m,s):
    r={**m};r['orbits']=[None]*q
    for a,o in enumerate(m['orbits']):r['orbits'][s[a]]=o
    return r
   expected=G.comp(tuple(sr),G.comp(theta,G.inv(tuple(sl))));got=infer_map(relabel(meta['target'],sl),relabel(meta['source'],sr));assert got==expected;gcheck.append({'source_labels':sr,'target_labels':sl,'recovered':got})
  partitions=[];identities=[]
  for seed in list(range(30))+list(range(1000,1005)):
   r=np.random.default_rng(52100+seed);order=r.permutation(len(available));test=[available[i] for i in order[:ntest]];valid=[available[i] for i in order[ntest:ntest+nvalid]];train=[g for g in available if g not in test+valid]
   # Teacher validation is carved out of target TRAIN groups, keeping all target
   # validation/test counterparts excluded from any exact source label use.
   ii=r.permutation(len(train));nsv=max(1,round(.2*len(train)));sv=[train[i] for i in ii[:nsv]];sf=[g for g in train if g not in sv]
   select=lambda gs:[t for t in tri if multiset(t) in gs]
   sourcefit=[map_triple(theta,t) for t in select(sf)];sourceval=[map_triple(theta,t) for t in select(sv)]
   visible_src=sourcefit+sourceval;maskmaps=mask_consistent_maps(visible_src,select(train),q)
   assert theta in maskmaps
   rec={'seed':seed,'target_fit':select(train),'target_validation':select(valid),'target_test':select(test),'calibration_pool':canonical_pool,'source_fit':sourcefit,'source_validation':sourceval,'groups':{'target_fit':train,'target_validation':valid,'target_test':test,'calibration':calibration},'mask_compatible_map_count':len(maskmaps),'mask_compatible_maps':maskmaps,'teacher_fitting_labels':[float(p['MR'][t]) for t in sourcefit],'teacher_validation_labels':[float(p['MR'][t]) for t in sourceval]}
   for st in [sourcefit,sourceval]:assert not set(map(multiset,st))&set(multiset(map_triple(theta,t)) for t in select(test+valid)+canonical_pool)
   partitions.append(rec)
   if seed<30:identities.append(json.dumps(rec['groups'],sort_keys=True))
  # Files with theta/labels are trusted, and never handed to S/Q learner.
  dump(private/f'q{q}.json',{'Q':q,'theta':theta,'target_tensor':p['ML'],'source_tensor':p['MR'],'metadata':meta,'partitions':partitions,'gauges':gauges})
  dump(public/f'q{q}_metadata.json',meta)
  # General repaired architecture symmetry and gradient fixtures.
  features=np.array(meta['target']['features']);model=Model(features.shape[1],7102,'S2');mu=features.mean(0);sd=features.std(0);sd[sd<1e-12]=1;xx=(features-mu)/sd;pool=pool_matrix(meta['target']['orbits'],len(xx));pred,cache=model.fwd(xx,pool,tri);sw,_=model.fwd(xx,pool,[(b,a,c) for a,b,c in tri]);outputswap,_=model.fwd(xx,pool,[(c,b,a) for a,b,c in tri]);assert max(abs(pred-sw))<1e-12;assert max(abs(pred-outputswap))>1e-3
  y=np.sin(np.arange(len(tri)));w=group_weights(tri);grad=model.grad(xx,pool,cache,2*w*(pred-y));v=model.p['W1'][0,0];eps=1e-6
  def objective():return float(w@((model.fwd(xx,pool,tri)[0]-y)**2))
  model.p['W1'][0,0]=v+eps;fp=objective();model.p['W1'][0,0]=v-eps;fm=objective();model.p['W1'][0,0]=v;assert abs((fp-fm)/(2*eps)-grad['W1'][0,0])<1e-7
  orbit=cache[1];mind=min(float(np.linalg.norm(orbit[i]-orbit[j])) for i in range(q) for j in range(i));assert mind>1e-6
  rows.append({'Q':q,'inferred_map_equals_exact':True,'hidden_gauge_checks':len(gcheck),'metadata_identifies_map_without_target_coefficients':True,'metadata_also_mathematically_determines_fusion_if_Verline_recomputed':'YES; operational learner forbids backend/label generation; no information-theoretic unknown-theory claim','raw_target_counts':dict(collections.Counter(p['ML'].ravel().tolist())),'calibration_groups':calibration,'calibration_distinct_S2_coefficients':len(canonical_pool),'group_count':len(groups),'available_group_count':len(available),'target_counts_groups':[len(partitions[0]['groups'][k]) for k in ['target_fit','target_validation','target_test']],'partition_count':30,'unique_partition_identities':len(set(identities)),'feasible_ordered_partition_count':math.comb(len(available),ntest)*math.comb(len(available)-ntest,nvalid),'input_pair_symmetry_max':float(max(abs(pred-sw))),'distinguished_output_residual':float(max(abs(pred-outputswap))),'gradient_difference':float(abs((fp-fm)/(2*eps)-grad['W1'][0,0])),'min_orbit_encoding_distance':mind,'mask_compatible_map_counts':[p['mask_compatible_map_count'] for p in partitions[:30]],'gauge_details':gcheck})
 dump(ROOT/'stage_a/transfer_checks.json',rows);return rows
if __name__=='__main__':print(json.dumps(prepare(),indent=2))

from common import *
from collections import defaultdict
OUT=BASE/'new_grouped';first=OUT/'initial_loader_verification_run';a=json.loads((first/'predictions.json').read_text());b=json.loads((OUT/'predictions.json').read_text());maxdiff=0.
for r,s in zip(a,b):
 assert r['pair']==s['pair'] and r['split_seed']==s['split_seed'] and r['reuse']==s['reuse']
 maxdiff=max(maxdiff,float(np.max(abs(np.array(r['teacher_predictions'])-s['teacher_predictions']))))
 for x,y in zip(r['cache'],s['cache']):maxdiff=max(maxdiff,float(np.max(abs(np.array(x['predictions'])-y['predictions']))))
assert maxdiff<1e-12
checks=[];collision=[]
parts=json.loads((BASE/'corrected/partition_assertions.json').read_text());models=json.loads((OUT/'model_manifest.json').read_text())
for label,L,R,q,_ in PAIRS:
 meta=json.loads((OUT/f'public_metadata_q{q}.json').read_text());targetparts=meta['target_parts'];targetorbits=meta['target_orbits'];d=A.BACKEND._load_theory(*R)
 from types import SimpleNamespace
 left=SimpleNamespace(parts=targetparts,orbits=targetorbits);fL=A.side_features(*L,left);fR=A.side_features(*R,d);dims={'left':fL.shape[1],'right':fR.shape[1]}
 for s in [r for r in b if r['pair']==label]:
  gs=[set(map(lambda u:group(tuple(u)),s[k])) for k in ['target_train','target_select','target_test']];assert not(gs[0]&gs[1] or gs[0]&gs[2] or gs[1]&gs[2]);theta=tuple(meta['theta']);testsrc=set(map(lambda g:group(map_t(theta,g)),gs[2]));teacher=next(m for m in models if m['id']==s['teacher_id']);seen=set(map(lambda u:group(tuple(u)),teacher['source_train']+teacher['source_select']));assert not seen&testsrc
  checks.append({'pair':label,'split_seed':s['split_seed'],'no_target_group_partition_overlap':True,'no_true_source_test_group_in_labelled_fit_or_select':True,'group_counts':s['group_counts'],'ordered_counts':s['ordered_counts'],'teacher':teacher['id']})
 # Check all selected final models, all six permutations on all primary multisets.
 for rec in [m for m in models if m['id'].startswith(f'q{q}_')]:
  side='right' if rec['id'].endswith('teacher') else 'left';feats=fR if side=='right' else fL;orbits=d.orbits if side=='right' else targetorbits;orb={i:o for o,ids in enumerate(orbits) for i in ids};prim=list(itertools.combinations_with_replacement(range(len(feats)),3));z=[feats[[t[j] for t in prim]] for j in range(3)];model=C.T.MLP(dims,0,symmetric=True);model.p={k:v for k,v in np.load(BASE/rec['checkpoint']).items()};e,phi,h,pr=model.fwd(z,side);sym=max(float(np.max(abs(pr-model.fwd([z[i] for i in pm],side)[-1]))) for pm in itertools.permutations(range(3)));assert sym<1e-11
  # Learned encoder saturation may identify additional representations. This is
  # a fitted-model property, not preprocessing leakage or grounds to retune.
  exact=defaultdict(set);approx=defaultdict(set)
  for t,row in zip(prim,phi):
   g=group(tuple(orb[i] for i in t));exact[row.tobytes()].add(g);approx[tuple(np.round(row,12))].add(g)
  extra=[sorted(v) for v in exact.values() if len(v)>1];extra_approx=[sorted(v) for v in approx.values() if len(v)>1]
  collision.append({'model':rec['id'],'all_six_permutation_max_abs':sym,'distinct_primary_multisets':len(prim),'extra_exact_encoded_feature_collision_classes_between_orbit_multisets':len(extra),'extra_round12_collision_classes_between_orbit_multisets':len(extra_approx),'note':'learned encoder collapse is recorded post-fit, never used to alter partitions or select runs'})
write(OUT/'partition_checks.json',checks);write(OUT/'trained_model_symmetry_checks.json',collision)
e1=json.loads((first/'execution.json').read_text());e2=json.loads((OUT/'execution.json').read_text());write(OUT/'access_hardening_comparison.json',{'initial_target_loader':'generated and verified full target tensor, not used in fit/select; preserved initial record','final_target_loader':'reads only separately hashed public target metadata; source tensor constructed independently; target coefficients first read by separate scorer','max_prediction_difference':maxdiff,'all_frozen_choices_and_reuse_unchanged':True,'actual_fit_executions':e1['models_fit']+e2['models_fit'],'distinct_training_problems':e2['models_fit'],'total_training_wall_seconds':e1['wall_seconds']+e2['wall_seconds'],'total_training_cpu_seconds':e1['cpu_seconds']+e2['cpu_seconds'],'reason_for_repeat':'specific access-isolation defect; deterministic reexecution, no new seed trials or selection','prospective_amendment_disclosure':'initial outcomes known at access-hardening amendment; experiment design frozen before initial run'})
print('Prediction max difference',maxdiff,'partition checks',len(checks),'models checked',len(collision),'extra exact collision models',sum(r['extra_exact_encoded_feature_collision_classes_between_orbit_multisets']>0 for r in collision))

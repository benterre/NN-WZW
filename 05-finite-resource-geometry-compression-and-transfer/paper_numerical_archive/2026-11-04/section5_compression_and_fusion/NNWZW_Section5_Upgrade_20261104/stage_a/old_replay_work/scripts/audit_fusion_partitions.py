from common import *
from collections import Counter,defaultdict
import csv
OUT=BASE/'corrected';start=time.time();cpu=time.process_time()
records=[];data_records=[];gauges_all={};baseline_rows=[];collision_rows=[]
for label,L,R in A.PAIRS:
 p=G.load_pair(label,L,R);q=p['Q'];tri=p['TRI'];theta=p['theta']
 sides={}
 for side,nk,d,M in [('target',L,p['left'],p['ML']),('source',R,p['right'],p['MR'])]:
  feats=A.side_features(*nk,d)
  # Charge conjugation from identity coefficient N_{lambda,mu}^{0}.
  dualprim=[int(np.argmax(d.fusion_int[i,:,0])) for i in range(len(d.parts))]
  dualorbit=[d.orbit_of[dualprim[o[0]]] for o in d.orbits]
  oraw=np.array([sum(d.fusion[np.ix_(d.orbits[a],d.orbits[b],d.orbits[c])].ravel())/(len(d.orbits[a])*len(d.orbits[b])) for a,b,c in tri])
  sides[side]={'NK':nk,'partitions_in_backend_order':d.parts,'orbits':d.orbits,'orbit_sizes':list(map(len,d.orbits)),'dual_primary':dualprim,'dual_orbit':dualorbit,'simple_current_index':d.simple_current_index,'simple_current_permutation':d.simple_current_perm,'simple_current_order':d.simple_current_order,'features':feats,'backend_diagnostics':d.backend_diag,'primary_rounding_residual':float(np.max(abs(d.fusion-np.rint(d.fusion)))),'orbit_float_vs_exact_residual':float(np.max(abs(oraw-M.reshape(-1)))),'values':dict(Counter(M.ravel().tolist())),'full_six_permutation_target_residual':max(int(np.max(abs(M-M.transpose(perm)))) for perm in itertools.permutations(range(3))),'symmetric_oracle_mse':float(np.mean([(M[t]-np.mean([M[u] for u in tri if group(u)==group(t)]))**2 for t in tri])),'symmetric_oracle_mae':float(np.mean([abs(M[t]-np.median([M[u] for u in tri if group(u)==group(t)])) for t in tri]))}
  # Representative registry explicitly gives each primary tuple once per orbit triple.
  registry=[{'orbit_triple':t,'multiset':group(t),'primary_tuples':list(itertools.product(*[d.orbits[a] for a in t]))} for t in tri]
  write(OUT/f'representatives_{nk[0]}_{nk[1]}.json',registry)
  units,z,_=C.mlp_rows(d.orbits,feats,{t:0 for t in tri},q)
  model=C.T.MLP({'left':feats.shape[1]},seed=20261104,symmetric=True)
  pr=model.fwd(z,'left')[-1]
  resid=max(float(np.max(abs(pr-model.fwd([z[i] for i in perm],'left')[-1]))) for perm in itertools.permutations(range(3)))
  assert resid<1e-12
  # Detect additional raw-map collisions beyond primary multisets.
  prim=list(itertools.product(range(len(d.parts)),repeat=3));prim.sort()
  raw=C.T.triple_map(*z);keys=defaultdict(set)
  for t,v in zip(prim,raw):keys[tuple(np.round(v,10))].add(group(t))
  extra=[list(v) for v in keys.values() if len(v)>1]
  collision_rows.append({'theory':nk,'six_permutation_model_max_abs':resid,'additional_raw_symmetric_feature_collision_classes_at_round_1e10':extra,'note':'raw feature polynomial rounding collision check; not an exhaustive symbolic proof for trained encoder collisions'})
 write(OUT/f'fusion_arrays_{L[0]}_{L[1]}.json',{'pair':label,'theta_target_to_source':theta,'target_tensor':p['ML'],'source_tensor':p['MR'],'sides':sides})
 data_records.append({'pair':label,'theta':theta,'sides':sides})
 if q not in (3,5) or L not in [(2,5),(3,4)]:continue
 gauges=[(tuple(sl),tuple(sr)) for sl,sr in TRIALS[label]['trials'][:C.N_GAUGES[q]]]
 an0=G.analyse(p['ML'],p['MR'],q);gauge_rows=[]
 for gi,(sl,sr) in enumerate(gauges):
  sli,sri=G.inv(sl),G.inv(sr);an=G.analyse(p['ML'][np.ix_(sli,sli,sli)],p['MR'][np.ix_(sri,sri,sri)],q)
  th=G.comp(sr,G.comp(theta,sli));oracle=G.CalibrationOracle(p['ML'][np.ix_(sli,sli,sli)],an['m_star']);gtri=[tri[i] for i in an['greedy']];alive=G.survivors_from(oracle,p['MR'][np.ix_(sri,sri,sri)],an['keys'],an['classes'],gtri)
  wrong=an['wrong'][int(np.random.default_rng(90000+13*gi+q).integers(len(an['wrong'])))];methods={'CERTIFIED':th,'BLIND_IDENTITY':tuple(range(q)),'GREEDY_MSTAR':G.pick(alive),'WRONG_RANDOM':wrong}
  orig={m:G.comp(sri,G.comp(k,sl)) for m,k in methods.items()};cal=[map_t(sli,t) for t in gtri];ev=[t for t in tri if t not in cal]
  gauge_rows.append({'gauge':gi,'sigma_target':sl,'sigma_source':sr,'mapping_gauged':methods,'mapping_original':orig,'calibration_original':cal,'evaluation_original':ev,'query_selection_used_full_target_tensor':True,'logged_oracle_reads':gtri,'n_survivors':len(alive)})
  for ss in range(5):
   tr,va,te=split(p,'calibration_excluded',ss);sf=np.median([p['MR'][t] for t in tr]);y=np.array([p['ML'][t] for t in ev])
   baseline_rows.append({'pair':label,'experiment':'calibration_excluded','gauge':gi,'split_seed':ss,'n_eval':len(ev),'source_train_median':float(sf),'source_fitted_mae':float(abs(y-sf).mean()),'fixed_zero_mae':float(abs(y).mean()),'fixed_one_mae':float(abs(y-1).mean()),'eval_oracle_median':float(np.median(y)),'eval_oracle_mae':float(abs(y-np.median(y)).mean())})
 gauges_all[label]=gauge_rows
 for kind in ['calibration_excluded','ordered_heldout','grouped']:
  for ss in range(5):
   tr,va,te=split(p,kind,ss);sets=[set(tr),set(va),set(te)];gs=[set(map(group,s)) for s in sets]
   # Original source partitions use same numerical tuples; corrected source uses theta.
   src=[sorted(map(lambda t:map_t(theta,t),s)) if kind=='grouped' else sorted(s) for s in sets]
   sgr=[set(map(group,s)) for s in src]
   overlap={'train_select':sorted(gs[0]&gs[1]),'train_test':sorted(gs[0]&gs[2]),'select_test':sorted(gs[1]&gs[2])}
   true_test=[map_t(theta,t) for t in te];teacher_overlap={'exact_source_train':sum(t in set(src[0]) for t in true_test),'exact_source_select':sum(t in set(src[1]) for t in true_test),'equivalent_source_train':sum(group(t) in sgr[0] for t in true_test),'equivalent_source_select':sum(group(t) in sgr[1] for t in true_test)}
   if kind=='grouped':assert not any(overlap.values()) and not any(teacher_overlap.values())
   rec={'pair':label,'experiment':kind,'split_seed':ss,'partition_evidence':'NEW_PROSPECTIVE' if kind=='grouped' else 'RECONSTRUCTED_FROM_SAVED_DRIVER_AND_FIXED_SEED; no contemporaneous tuple manifest recovered','target':{'fit':sorted(tr),'select':sorted(va),'test':sorted(te)},'source':dict(zip(['fit','select','test'],src)),'counts':list(map(len,sets)),'group_counts':list(map(len,gs)),'tuple_overlap':False,'symmetry_overlap':overlap,'true_source_counterparts_of_target_test':true_test,'teacher_true_test_overlap':teacher_overlap,'init_seeds':list(range(5)) if kind=='calibration_excluded' else [0],'teacher_seed_formula':'7000+100*split_seed+init_seed','student_seed_formula':'90000+100*split_seed+init_seed','teacher_checkpoint':'not persisted; original selected epoch unavailable','student_checkpoint':'not persisted; confirmation selected epochs in original CSV; heldout absent'}
   records.append(rec)
   if kind=='ordered_heldout':
    y=np.array([p['ML'][t] for t in te]);sf=np.median([p['MR'][t] for t in tr]);baseline_rows.append({'pair':label,'experiment':kind,'gauge':-1,'split_seed':ss,'n_eval':len(te),'source_train_median':float(sf),'source_fitted_mae':float(abs(y-sf).mean()),'fixed_zero_mae':float(abs(y).mean()),'fixed_one_mae':float(abs(y-1).mean()),'eval_oracle_median':float(np.median(y)),'eval_oracle_mae':float(abs(y-np.median(y)).mean())})
write(OUT/'partition_assertions.json',records);write(OUT/'gauge_mappings_and_masks.json',gauges_all);write(OUT/'fusion_data_checks.json',data_records);write(OUT/'predictor_collision_checks.json',collision_rows);write(OUT/'matched_mask_constants.json',baseline_rows)
write(OUT/'audit_timing.json',{'wall_seconds':time.time()-start,'cpu_seconds':time.process_time()-cpu})
for r in records:
 if r['experiment']=='ordered_heldout':print(r['pair'],r['split_seed'],r['counts'],'group overlaps', {k:len(v) for k,v in r['symmetry_overlap'].items()},'teacher',r['teacher_true_test_overlap'])

"""Prospectively frozen correction. Writes predictions, never scores target labels."""
from common import *
import resource
OUT=BASE/'new_grouped';protocol=json.loads((OUT/'prospective_protocol.json').read_text())
assert sha(Path(__file__))==protocol['runner_sha256']
assert sha(BASE/'corrected/partition_assertions.json')==protocol['partition_file_sha256']
t0=time.time();c0=time.process_time();all_preds=[];access=[];models=[]
for label,L,R,q,_ in PAIRS:
 # Load target metadata only. Target fusion coefficients are unavailable here.
 from types import SimpleNamespace
 meta=json.loads((OUT/f'public_metadata_q{q}.json').read_text())
 d=A.BACKEND._load_theory(*R)  # SOURCE labels only
 MRf,_=A.exact_tensor(d)
 p={'L':L,'R':R,'Q':q,'theta':tuple(meta['theta']),'TRI':list(itertools.product(range(q),repeat=3)),
    'left':SimpleNamespace(parts=[tuple(x) for x in meta['target_parts']],orbits=meta['target_orbits']),
    'right':d,'MRf':MRf}
 theta=p['theta'];tri=p['TRI']
 uL,zL,uR,zR,yR,dims=target_data(p)
 gl=f'SU({L[0]})_{L[1]} <-> SU({R[0]})_{R[1]}'
 gauges=TRIALS[gl]['trials'][:C.N_GAUGES[q]]
 blind=[G.comp(G.inv(tuple(sr)),tuple(sl)) for sl,sr in gauges]
 need=sorted(set(blind+[theta]))
 for ss in range(5):
  tr,va,te=map(set,split(p,'grouped',ss));str_=set(map(lambda t:map_t(theta,t),tr));sva=set(map(lambda t:map_t(theta,t),va));ste=set(map(lambda t:map_t(theta,t),te))
  assert not set(map(group,str_|sva))&set(map(group,ste))
  mtrR=np.array([u in str_ for u in uR]);mvaR=np.array([u in sva for u in uR]);mtrL=np.array([u in tr for u in uL]);mvaL=np.array([u in va for u in uL])
  # Only permitted source labels are supplied to fit().
  permitted=np.full_like(yR,np.nan);permitted[mtrR|mvaR]=yR[mtrR|mvaR]
  tm,tsel=C.fit(zR,permitted,'right',dims,7000+100*ss,mtrR,mvaR)
  teacher,_,_,_=C.predict_units(tm,zR,'right',uR,tri)
  tid=f'q{q}_split{ss}_teacher';ck=OUT/'checkpoints'/f'{tid}.npz';ck.parent.mkdir(exist_ok=True);np.savez(ck,**tm.p)
  models.append({'id':tid,'checkpoint':str(ck.relative_to(BASE)),'sha256':sha(ck),'seed':7000+100*ss,'selection':tsel,'source_train':sorted(str_),'source_select':sorted(sva),'n_train_primary':int(mtrR.sum()),'n_select_primary':int(mvaR.sum()),'target_label_reads':0})
  access.append({'pair':label,'split':ss,'stage':'source_fit_select','exact_labels_read':{'fit':sorted(str_),'select':sorted(sva)},'excluded_true_test':sorted(ste),'test_overlap':False})
  cache={}
  for k in need:
   pseudo={t:teacher[map_t(k,t)] for t in tri};labels=np.array([pseudo[u] for u in uL])
   sm,sel=C.fit(zL,labels,'left',dims,90000+100*ss,mtrL,mvaL);mu,_,_,_=C.predict_units(sm,zL,'left',uL,tri)
   mid=f'q{q}_split{ss}_student_'+''.join(map(str,k));ck=OUT/'checkpoints'/f'{mid}.npz';np.savez(ck,**sm.p)
   models.append({'id':mid,'teacher':tid,'alignment_original':k,'checkpoint':str(ck.relative_to(BASE)),'sha256':sha(ck),'seed':90000+100*ss,'selection':sel,'target_train':sorted(tr),'target_select':sorted(va),'n_train_primary':int(mtrL.sum()),'n_select_primary':int(mvaL.sum()),'target_label_reads':0})
   cache[k]={'model_id':mid,'predictions':[mu[t] for t in tri]}
  all_preds.append({'pair':label,'Q':q,'split_seed':ss,'init_seed':0,'triples':tri,'target_train':sorted(tr),'target_select':sorted(va),'target_test':sorted(te),'source_train_median':float(np.median(yR[mtrR])),'group_counts':[len(set(map(group,x))) for x in [tr,va,te]],'ordered_counts':list(map(len,[tr,va,te])),'teacher_id':tid,'teacher_predictions':[teacher[t] for t in tri],'certified_model':cache[theta]['model_id'],'cache':list(cache.values()),'reuse':[{'gauge':i,'sigma_target':sl,'sigma_source':sr,'certified':cache[theta]['model_id'],'blind':cache[blind[i]]['model_id'],'blind_alignment_original':blind[i]} for i,(sl,sr) in enumerate(gauges)]})
  access.append({'pair':label,'split':ss,'stage':'student_fit_select','exact_target_labels_read':0,'teacher_prediction_inputs':tri,'fit':sorted(tr),'select':sorted(va),'final_target_scoring':'separate score_grouped.py; not executed by trainer'})
  print(label,'split',ss,'complete;',len(need),'students; elapsed',round(time.time()-t0,2),flush=True)
write(OUT/'predictions.json',all_preds);write(OUT/'model_manifest.json',models);write(OUT/'access_log.json',access)
write(OUT/'execution.json',{'wall_seconds':time.time()-t0,'cpu_seconds':time.process_time()-c0,'models_fit':len(models),'teachers':10,'students':len(models)-10,'epochs_per_fit':500,'checkpoint_evaluations_per_fit':20,'target_test_scores_read_by_trainer':0,'max_rss_platform_units':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'prospective_protocol_sha256':sha(OUT/'prospective_protocol.json')})

#!/usr/bin/env python3
"""Previously frozen gauge ensemble, genuine held-out zero-target-label transfer.
No target fusion labels used by teacher/student for fitting/model-selection.
For computational economy, one frozen initialization per five split seeds; models cached
by original-coordinate concrete semantic permutation. All frozen gauges evaluated.
Raw output-index fusion target as in canonical manuscript and historical training.
"""
import os,sys,csv,json,itertools,time
from pathlib import Path
import numpy as np
ROOT=Path(os.environ.get('NNWZW_SOURCE_REPO', Path(__file__).resolve().parent)).resolve()
OUT=Path(os.environ.get('NNWZW_OUTPUT_DIR', Path(__file__).resolve().parent)).resolve()
OUT.mkdir(parents=True,exist_ok=True)
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import run_gauge_confirmation_v1 as C
import run_level_rank_alignment_atlas_v1 as A
import run_gauge_transfer_v1 as G
TRIALS=json.loads((ROOT/'campaigns/level_rank_gauge_transfer_v1/gauge_trials.json').read_text())
SPLITS=[0,1,2,3,4]
INIT=0
PAIRS=[('SU(5)_2 -> SU(2)_5',(2,5),(5,2)),('SU(4)_3 -> SU(3)_4',(3,4),(4,3))]
t0=time.time()
rows=[]
for label,L,R in PAIRS:
  p=G.load_pair(label,L,R);Q,theta=p['Q'],p['theta'];TRI=p['TRI'];ML=p['ML'];MR=p['MR']
  gl=f'SU({L[0]})_{L[1]} <-> SU({R[0]})_{R[1]}'
  gauges=TRIALS[gl]['trials'][:{3:36,5:20}[Q]]
  ks=[G.comp(G.inv(tuple(sr)),tuple(sl)) for sl,sr in gauges]
  dist=[float(np.mean(np.abs(ML-MR[np.ix_(k,k,k)]))) for k in ks]
  unique=sorted(set(ks+[theta]));print('PAIR',label,'gauges',len(gauges),'distinct',len(unique),flush=True)
  fL=A.side_features(*L,p['left']);fR=A.side_features(*R,p['right'])
  uL,zL,yL=C.mlp_rows(p['left'].orbits,fL,p['MLf'],Q)
  uR,zR,yR=C.mlp_rows(p['right'].orbits,fR,p['MRf'],Q)
  dims={'left':fL.shape[1],'right':fR.shape[1]}
  exactL={t:float(ML[t]) for t in TRI};exactR={t:float(MR[t]) for t in TRI}
  for ss in SPLITS:
    rng=np.random.default_rng(1000+ss);order=rng.permutation(len(TRI));nt=int(round(.60*len(TRI)));nv=int(round(.20*len(TRI)))
    train={TRI[i] for i in order[:nt]};valid={TRI[i] for i in order[nt:nt+nv]};test={TRI[i] for i in order[nt+nv:]}
    assert len(train|valid|test)==len(TRI) and not (train&valid or train&test or valid&test)
    mtrL=np.array([u in train for u in uL]);mvaL=np.array([u in valid for u in uL]);mtrR=np.array([u in train for u in uR]);mvaR=np.array([u in valid for u in uR]);
    tm,selT=C.fit(zR,yR,'right',dims,7000+100*ss+INIT,mtrR,mvaR)
    teacher,_,_,_=C.predict_units(tm,zR,'right',uR,TRI)
    pred_cache={}
    for j,k in enumerate(unique):
      pseudo={t:teacher[(k[t[0]],k[t[1]],k[t[2]])] for t in TRI}
      labels=np.array([pseudo[u] for u in uL],float)
      sm,selS=C.fit(zL,labels,'left',dims,90000+100*ss+INIT,mtrL,mvaL)
      mu,_,_,_=C.predict_units(sm,zL,'left',uL,TRI)
      pred_cache[k]=float(np.mean([abs(mu[t]-exactL[t]) for t in test]))
      if (j+1)%5==0 or j+1==len(unique):print(' ',label,'split',ss,'perm',j+1,'/',len(unique),'elapsed',round(time.time()-t0),flush=True)
    cm=pred_cache[theta]
    cbaseline=float(np.mean([abs(np.median([exactL[t] for t in train])-exactL[t]) for t in test]))
    teach_mae=float(np.mean([abs(teacher[t]-exactR[t]) for t in test]))
    for gi,k in enumerate(ks):
      bm=pred_cache[k]
      rows.append({'pair':label,'Q':Q,'split_seed':ss,'init_seed':INIT,'gauge_index':gi,
           'n_train':len(train),'n_select':len(valid),'n_test':len(test),
           'certified_mae':cm,'blind_mae':bm,'blind_minus_certified':bm-cm,
           'source_teacher_mae':teach_mae,'constant_mae':cbaseline,
           'blind_exact_tensor_distortion':dist[gi],'blind_same_class':dist[gi]==0,
           'n_exact_target_labels_read':0})
    print('COMPLETE',label,'split',ss,'elapsed',round(time.time()-t0),flush=True)
with (OUT/'frozen_gauge_threeway.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
report=[]
for label,*_ in PAIRS:
  rr=[r for r in rows if r['pair']==label]
  def avg(key):return float(np.mean([r[key] for r in rr]))
  by_seed=[float(np.mean([r['blind_minus_certified'] for r in rr if r['split_seed']==ss])) for ss in SPLITS]
  by_gauge={str(gi):float(np.mean([r['blind_minus_certified'] for r in rr if r['gauge_index']==gi])) for gi in sorted(set(r['gauge_index'] for r in rr))}
  report.append({'pair':label,'n_gauges':len(by_gauge),'n_splits':len(SPLITS),'n_cells':len(rr),
        'certified_mean_test_mae':avg('certified_mae'),'blind_mean_test_mae':avg('blind_mae'),
        'paired_mean_blind_minus_certified':avg('blind_minus_certified'),
        'by_split_effect':by_seed,'by_gauge_effect':by_gauge,
        'split_effect_positive_count':int(sum(d>0 for d in by_seed)),
        'gauge_effect_positive_count':int(sum(d>0 for d in by_gauge.values())),
        'zero_distortion_gauges':int(sum(r['blind_same_class'] for r in rr if r['split_seed']==0)),
        'source_teacher_mean_test_mae':avg('source_teacher_mae'),'train_only_constant_mean_test_mae':avg('constant_mae')})
(OUT/'frozen_gauge_threeway_summary.json').write_text(json.dumps({'elapsed_seconds':time.time()-t0,'protocol':'Frozen gauge suite, 5 independent 60/20/20 semantic split seeds, one fixed initialization, original raw fusion target and model, all exact target labels withheld; student distilled from source teacher only.', 'results':report},indent=2))
print('SUMMARY',json.dumps(report,indent=2),flush=True)

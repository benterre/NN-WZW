from common import *
import torch,importlib.util,csv
spec=importlib.util.spec_from_file_location('p2f',ORIGINAL/'scripts/run_phase2f_charged_training.py');F=importlib.util.module_from_spec(spec);spec.loader.exec_module(F)
CP=F.CP;OUT=BASE/'corrected';t0=time.time();c0=time.process_time();rng=np.random.default_rng(20261104)
# Independent complex one-particle identities and exact small Fock CAR.
y=rng.normal(size=(9,4))+1j*rng.normal(size=(9,4));q=np.linalg.qr(y)[0];P=q@q.conj().T;A0=rng.normal(size=(9,9))+1j*rng.normal(size=(9,9));A0=A0+A0.conj().T;B=rng.normal(size=(9,9))+1j*rng.normal(size=(9,9));B=B+B.conj().T
AQ=q.conj().T@A0@q;BQ=q.conj().T@B@q;lhs=AQ@BQ-BQ@AQ-q.conj().T@(A0@B-B@A0)@q;rhs=-q.conj().T@A0@(np.eye(9)-P)@B@q+q.conj().T@B@(np.eye(9)-P)@A0@q
ann=[]
for j in range(4):
 a=np.zeros((16,16))
 for s in range(16):
  if (s>>j)&1:a[s^(1<<j),s]=(-1)**((s&((1<<j)-1)).bit_count())
 ann.append(a)
car=max(np.max(abs(a@b.T+b.T@a-(np.eye(16) if i==j else 0))) for i,a in enumerate(ann) for j,b in enumerate(ann))
small={'isometry_max':float(np.max(abs(q.conj().T@q-np.eye(4)))),'projector_idempotence_max':float(np.max(abs(P@P-P))),'retained_Fock_CAR_max':float(car),'commutator_identity_max':float(np.max(abs(lhs-rhs))),'commutator_op':float(np.linalg.norm(lhs,2)),'bound':float(2*np.linalg.norm((np.eye(9)-P)@A0@q,2)*np.linalg.norm((np.eye(9)-P)@B@q,2))}
assert small['commutator_identity_max']<1e-10 and car<1e-14 and small['commutator_op']<=small['bound']+1e-10
protocol=json.loads((ORIGINAL/'campaigns/phase2_test1_common_observable_v1/cross_ratio_protocol.json').read_text());grid=np.array(protocol['grid']);bo=np.clip(np.searchsorted([b[1] for b in protocol['contiguous_blocks']],grid,side='left'),0,4);itr=np.where(np.isin(bo,F.TRAIN_BLOCKS))[0];ite=np.where(np.isin(bo,F.HELDOUT_BLOCKS))[0]
saved=json.loads((ORIGINAL/'level-rank-metric/phase2f_charged_training/training_summary.json').read_text());hardy=[]
for side,mm,mp in [('su2_3',6,6),('su2_3',8,6),('su2_3',10,6),('su3_2',6,6),('su3_2',8,6)]:
 F.N_REF=F.N_REF_BY_SIDE[side];task,blk,_,_=F.build_task(F.side_data(side),mm,mp);F.calibrate_primaries(task,blk);task.freeze_quotient({l:blk[l].module for l,_ in task.channels},F.TAU);cof,_=F.reference_coefficients(task,blk);ref=F.reference_curves(cof,task.alphas,grid);qh=torch.tensor(task.ref.hardy_isometry(mm,mp),dtype=CP.TORCH_DTYPE);tr,he,_=F.evaluate(task,qh,ref,grid,itr,ite);v=F.affine_violation(task,qh);key=f'{side}_m{mm}+{mp}';delta=he-saved[key]['hardy_heldout'];assert abs(delta)<1e-9
 # Independent grading identity; no inference about the central term from it.
 h=task.ref.energy;grading=max(float(np.max(abs(h@task.ref.symbol(g,p)-task.ref.symbol(g,p)@h+p*task.ref.symbol(g,p)))) for g in task.gmats for p in [-2,-1,0,1,2])
 hardy.append({'config':key,'train_rrms':tr,'heldout_rrms':he,'saved_difference':delta,'affine':v,'grading_commutator_max':grading,'fock_states':task.pattern.n_states,'depth':task.n_max})
 print(key,he,'difference',delta,flush=True)
# Rescore saved unrounded scalar records; no invented optimized projectors.
reconciled=[]
for key,s in saved.items():
 den=s['hardy_heldout']-s['oracle_heldout'];row={'configuration':key,**s,'error_definition':'relative root sum square; not squared loss','gap_denominator':den,'eta_direct_recomputed':(s['hardy_heldout']-s['direct_heldout'])/den if den>0 else None,'eta_o9_recomputed':(s['hardy_heldout']-s['o9_heldout'])/den if den>0 else None}
 for name in ['direct','o9']:
  rs=list(csv.DictReader((ORIGINAL/f'level-rank-metric/phase2f_charged_training/{"direct_grassmann" if name=="direct" else "o9_training"}.csv').open()));rs=[r for r in rs if r['side']==s['side'] and int(r['m'])==s['m']];sel=min(rs,key=lambda r:float(r['train_error']));row[name+'_selected_seed']=int(sel['seed']);assert abs(float(sel['heldout_error'])-s[name+'_heldout'])<1e-14
 reconciled.append(row)
write(OUT/'compression_checks.json',{'small_independent_tests':small,'reproduced_hardy':hardy,'n_train_nodes':len(itr),'n_eval_nodes':len(ite),'wall_seconds':time.time()-t0,'cpu_seconds':time.process_time()-c0,'optimized_evaluation_status':'NOT_REEXECUTABLE_FROM_SAVED_PROJECTORS: trainer did not persist Q/checkpoints or per-node predictions. Scalars reanalysed only; no replacement optimization run.'});write(OUT/'compression_reconciled.json',reconciled)

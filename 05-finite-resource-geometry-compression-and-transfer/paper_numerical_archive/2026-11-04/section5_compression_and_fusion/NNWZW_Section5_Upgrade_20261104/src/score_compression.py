from compression_jobs import *
from metrics import rrms,seed_interval
import scipy.linalg

def run():
 assert (ROOT/'confirmatory/TRANSFER_SEALED.json').exists() and (ROOT/'confirmatory/COMPRESSION_SEALED.json').exists()
 protocol=json.loads((ROOT/'protocols/S5-C2.json').read_text());records=[];summaries=[];totalstart=time.perf_counter()
 for name,mm,mp in CONFIGS:
  prep=time.perf_counter();r=ReducedTask(name,mm,mp,tau=protocol['tau']);tag=f'{name}_m{mm}+{mp}';root=ROOT/'confirmatory/compression'/tag;out=ROOT/'scoring/compression'/tag;out.mkdir(parents=True,exist_ok=True);ref=r.reference_curves(GRID);cert=r.certified_curves(GRID,180);certcheck=r.certified_curves(np.array([.1,.9]),220);seriesdiff=max(float(np.max(abs(cert[l][[0,-1]]-certcheck[l]))) for l in cert);targets={f'ref_{l}':v for l,v in ref.items()};targets.update({f'cert_{l}':v for l,v in cert.items()});targets.update({'x':GRID,'block':BLOCK});np.savez(out/'targets.npz',**targets);condition_prep=time.perf_counter()-prep
  reference_quality_error=max(float(np.max(np.linalg.norm(ref[l]-cert[l],axis=1)/np.maximum(np.linalg.norm(cert[l],axis=1),1e-14))) for l in ref);quality_pass=reference_quality_error<=protocol['reference_quality_tolerance'];refs=rrms(ref,cert,TEST);cases=[('H',None,root/'Hardy_frame.npz')]+[('R',s,root/f'Random_seed{s}.npz') for s in range(5)]+[(a,s,root/f'{a}_seed{s}/frame.npz') for a in ['D','N','P'] for s in range(5)];by={}
  for arm,seed,path in cases:
   t0=time.perf_counter();Q=np.load(path)['Q'];q=torch.tensor(Q,dtype=DT)
   with torch.no_grad():coef,diag=r.coefficients(q,return_diagnostics=True);curves=r.curves(coef,GRID);pred={l:v.numpy() for l,v in curves.items()}
   elapsed=time.perf_counter()-t0;identifier=f'{arm}_seed{seed}' if seed is not None else 'H';np.savez(out/(identifier+'_predictions.npz'),**{f'pred_{l}':v for l,v in pred.items()},**{f'coeff_{l}':v.numpy() for l,v in coef.items()})
   Pm=Q[:,:mm]@Q[:,:mm].T;Pp=Q[:,mm:]@Q[:,mm:].T;structure=F.affine_violation(r.task,q)
   error=rrms(pred,ref,TEST);physical=rrms(pred,cert,TEST);block_scores={str(b):{'reference_RRMS':rrms(pred,ref,np.where(BLOCK==b)[0]),'total_physical_RRMS':rrms(pred,cert,np.where(BLOCK==b)[0])} for b in range(5)};channels={l:rrms({l:pred[l]},{l:ref[l]},TEST) for l in ref}
   rec={'configuration':tag,'arm':arm,'seed':seed,'test_RRMS':error,'total_physical_test_RRMS':physical,'reference_truncation_test_RRMS':refs,'per_block':block_scores,'per_channel_test_RRMS':channels,'isometry_max':float(abs(Q.T@Q-np.eye(r.m)).max()),'sea_idempotence_max':float(abs(Pm@Pm-Pm).max()),'particle_idempotence_max':float(abs(Pp@Pp-Pp).max()),'sea_particle_orthogonality_max':float(abs(Pm@Pp).max()),'affine':structure,'readout_diagnostics':diag,'frame_path':str(path.relative_to(ROOT)),'prediction_path':str((out/(identifier+'_predictions.npz')).relative_to(ROOT)),'frame_sha256':sha(path),'prediction_sha256':sha(out/(identifier+'_predictions.npz')),'cold_evaluation_seconds':elapsed,'KZ180_vs220_endpoint_max':seriesdiff,'reference_quality_tolerance':.05,'reference_quality_full_endpoint_gate':quality_pass}
   if arm in ['D','N','P']:
    runmeta=json.loads((root/f'{arm}_seed{seed}/run.json').read_text());rec['optimization']=runmeta
   by[(arm,seed)]=rec;records.append(rec)
  # Named distances of both projectors to paired same-rank proxy.
  for arm in ['D','N']:
   for seed in range(5):
    q=np.load(root/f'{arm}_seed{seed}/frame.npz')['Q'];p=np.load(root/f'P_seed{seed}/frame.npz')['Q'];dist={}
    for group,sl in [('sea',slice(0,mm)),('particle',slice(mm,r.m))]:
     qa=q[:,sl];pa=p[:,sl];delta=qa@qa.T-pa@pa.T;dist[group]={'frobenius':float(np.linalg.norm(delta,'fro')),'operator':float(np.linalg.norm(delta,2)),'principal_angles_radians':scipy.linalg.subspace_angles(qa,pa)}
    by[arm,seed]['distances_to_paired_evaluation_informed_proxy']=dist
    denom=by['H',None]['test_RRMS']-by['P',seed]['test_RRMS'];by[arm,seed]['eta_gap']=None if denom<=1e-6 else (by['H',None]['test_RRMS']-by[arm,seed]['test_RRMS'])/denom
  H=by['H',None]['test_RRMS'];R=np.array([by['R',s]['test_RRMS'] for s in range(5)]);D=np.array([by['D',s]['test_RRMS'] for s in range(5)]);N=np.array([by['N',s]['test_RRMS'] for s in range(5)]);P=np.array([by['P',s]['test_RRMS'] for s in range(5)])
  adaptive={a:bool(np.all(H-v>=protocol['delta_C']) and np.all(R-v>=protocol['delta_C'])) for a,v in [('D',D),('N',N)]}
  # Equivalent, optimized cached polynomial evaluation for both paths.
  coefD=np.load(out/'D_seed0_predictions.npz');arrays={l:coefD[f'coeff_{l}'] for l in ref}
  t=time.perf_counter()
  for _ in range(200):F.reference_curves(arrays,r.task.alphas,GRID)
  warmD=(time.perf_counter()-t)/200;t=time.perf_counter()
  for _ in range(200):F.reference_curves(r.reference,r.task.alphas,GRID)
  warmRef=(time.perf_counter()-t)/200
  summaries.append({'configuration':tag,'Hardy':H,'Random_mean':float(R.mean()),'Direct':seed_interval(D),'Neural':seed_interval(N),'Proxy_mean':float(P.mean()),'D_improvement_over_H':seed_interval(H-D),'N_improvement_over_D':seed_interval(D-N),'C1_finite_seed_gate':adaptive,'C2_accuracy_gate':bool(np.all(D-N>=protocol['delta_C'])),'C2_noninferiority_all_seeds':bool(np.all(N-D<=protocol['epsilon_C'])),'C2_cost_gate':'ADJUDICATED_AFTER_REPLAY_COST','reference_truncation_test_RRMS':refs,'reference_quality_max_node_error':reference_quality_error,'reference_quality_gate':quality_pass,'C3_physical_accuracy_gate':quality_pass,'condition_scoring_setup_seconds':condition_prep,'cached_compressed_polynomial_seconds':warmD,'cached_reference_polynomial_seconds':warmRef,'finite_seed_scope':'all five frozen starts, no seed/population significance or universal rank statement'})
  print(tag,'scored',flush=True)
 dump(ROOT/'scoring/compression_cells.json',records);dump(ROOT/'scoring/compression_summary.json',summaries);dump(ROOT/'scoring/compression_execution.json',{'wall_seconds':time.perf_counter()-totalstart,'frames_evaluated':len(records),'full_node_predictions_saved':True})
if __name__=='__main__':run()

from compression_v2 import *
import copy,resource
GRID=np.linspace(.1,.9,161)
BLOCK=np.clip(np.searchsorted([.26,.42,.58,.74,.9],GRID,side='left'),0,4)
TRAIN=np.where(np.isin(BLOCK,[0,1]))[0];VALID=np.where(BLOCK==3)[0];TEST=np.where(np.isin(BLOCK,[2,4]))[0]

def initialize(r,seed):
 q0,pairs=flag_chart(r.task);z=np.random.default_rng(9200+seed).normal(size=len(pairs));z*= (0. if seed==0 else .2)/(max(np.linalg.norm(z),1e-300)*np.sqrt(2));return q0,pairs,z

def fit(r,arm,seed,lr,steps,indices,valid_indices,out,select_every=8):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);t0=time.perf_counter();cpu0=time.process_time();q0,pairs,z0=initialize(r,seed);model=FlagModel(arm,z0,84200+seed);optimizer=torch.optim.Adam(model.parameters(),lr=lr);ref={l:torch.tensor(v,dtype=DT) for l,v in r.reference_curves(GRID[indices]).items()};vref={l:torch.tensor(v,dtype=DT) for l,v in r.reference_curves(GRID[valid_indices]).items()};history=[];best=np.inf;beststate=None;bestopt=None;bestq=None;beststep=0;grad_calls=0;obj_calls=0;failures=[];minnorm=np.inf
 def checkpoint(step):
  nonlocal best,beststate,bestopt,bestq,beststep,obj_calls,minnorm
  with torch.no_grad():
   q=frame(model(),q0,pairs,r.m);coef,diag=r.coefficients(q,return_diagnostics=True);obj_calls+=1;tv=float(squared_error(r.curves(coef,GRID[indices]),ref));vv=float(squared_error(r.curves(coef,GRID[valid_indices]),vref));minnorm=min(minnorm,*diag['primary_raw_norm'].values());history.append({'step':step,'train_squared_loss':tv,'validation_squared_loss':vv,'primary_raw_norm':diag['primary_raw_norm']})
   if np.isfinite(vv) and vv<best:
    best=vv;beststate=copy.deepcopy(model.state_dict());bestopt=copy.deepcopy(optimizer.state_dict());bestq=q.numpy().copy();beststep=step
 try:checkpoint(0)
 except Exception as e:failures.append({'step':0,'error':repr(e)})
 for step in range(1,steps+1):
  try:
   optimizer.zero_grad();q=frame(model(),q0,pairs,r.m);coef=r.coefficients(q);loss=squared_error(r.curves(coef,GRID[indices]),ref);obj_calls+=1;grad_calls+=1
   if not torch.isfinite(loss):raise FloatingPointError('nonfinite objective')
   loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
   if not torch.isfinite(norm):raise FloatingPointError('nonfinite gradient')
   optimizer.step()
   if step%select_every==0 or step==steps:checkpoint(step)
  except (RuntimeError,FloatingPointError,np.linalg.LinAlgError) as e:
   failures.append({'step':step,'error':repr(e)});break
 if beststate is None:
  dump(out/'failure.json',{'arm':arm,'seed':seed,'failures':failures,'wall_seconds':time.perf_counter()-t0});return {'status':'NO_FINITE_CHECKPOINT','arm':arm,'seed':seed,'failures':failures}
 model.load_state_dict(beststate)
 with torch.no_grad():
  q=frame(model(),q0,pairs,r.m);coef=r.coefficients(q);saved_loss=float(squared_error(r.curves(coef,GRID[valid_indices]),vref));assert abs(saved_loss-best)<1e-12*max(1.,abs(best));assert abs(q.numpy()-bestq).max()<1e-12
  initial=frame(torch.tensor(z0,dtype=DT),q0,pairs,r.m).numpy()
 np.savez(out/'frame.npz',Q=bestq,Q_minus=bestq[:,:r.mm],Q_plus=bestq[:,r.mm:],P_minus=bestq[:,:r.mm]@bestq[:,:r.mm].T,P_plus=bestq[:,r.mm:]@bestq[:,r.mm:].T,initial_Q=initial,z0=z0,selected_z=model().detach().numpy(),q0=q0,pairs=np.array(pairs))
 torch.save({'model_state':beststate,'optimizer_state':bestopt,'selected_step':beststep,'arm':arm,'lr':lr,'seed':seed},out/'optimizer_and_parameters.pt')
 rec={'status':'COMPLETED_WITH_FAILURE' if failures else 'COMPLETED','arm':arm,'seed':seed,'lr':lr,'steps_budget':steps,'selected_step':beststep,'validation_squared_loss':best,'validation_RRMS':np.sqrt(best),'selected_frame_post_update_loss_verified':True,'objective_evaluations':obj_calls,'gradient_evaluations':grad_calls,'selection_evaluations':len(history),'history':history,'failures':failures,'min_primary_raw_norm_at_checkpoints':minnorm,'wall_seconds':time.perf_counter()-t0,'cpu_seconds':time.process_time()-cpu0,'n_parameters':sum(p.numel() for p in model.parameters()),'frame_sha256':sha(out/'frame.npz'),'parameter_state_sha256':sha(out/'optimizer_and_parameters.pt'),'training_nodes':indices,'selection_nodes':valid_indices}
 dump(out/'run.json',rec);return rec

def persist_reference(r,out):
 arrays={};schema={'configuration':[r.name,r.mm,r.mp],'D':r.task.n_max,'M':r.task.ref.width,'tau':r.tau,'reference_spectra':r.spectra,'primary_reference_trace':{l:float(t) for l,t in r.task._primary_trace.items()},'normalization':'sqrt(reference_primary_trace/sum_v ||primary_Q_v||^2); Q dependent; failure if raw norm <=1e-16','fixed_lift_scope':'reference-reduced Galerkin, not exact compressed null quotient','setup_seconds':r.setup_seconds}
 for l,ls in r.lifts.items():
  for n,L in enumerate(ls):
   for tag,a in [('lift',L),('null',r.nulls[l][n]),('Gref',r.reference_grams[l][n]),('C',r.c[l][n]),('D',r.d[l][n])]:arrays[f'{l}_grade{n}_{tag}']=a
  arrays[f'{l}_reference_coefficients']=r.reference[l];arrays[f'{l}_phi']=r.task.phi[l].numpy()
 np.savez(out/'reference_and_lifts.npz',**arrays);dump(out/'reference.json',schema)

if __name__=='__main__':
 mode=sys.argv[1];records=[]
 if mode=='development':
  for name,mm,mp in CONFIGS:
   r=ReducedTask(name,mm,mp);tag=f'{name}_m{mm}+{mp}'
   for arm,settings in [('D',[.01,.03]),('N',[.001,.003])]:
    for lr in settings:
     for seed in range(100,105):
      out=ROOT/'development/compression_runs'/tag/f'{arm}_lr{lr}_seed{seed}';rec=fit(r,arm,seed,lr,16,TRAIN,VALID,out);records.append({'configuration':tag,**rec});dump(ROOT/'development/compression_results.json',records);print(tag,arm,lr,seed,rec['status'],'val',rec.get('validation_RRMS'),flush=True)
  choice={}
  for arm,settings in [('D',[.01,.03]),('N',[.001,.003])]:
   scores={str(lr):float(np.median([r.get('validation_RRMS',float('inf')) for r in records if r['arm']==arm and r['lr']==lr])) for lr in settings};choice[arm]={'selected_lr':float(min(scores,key=lambda k:(scores[k],float(k)))),'scores_median_validation_RRMS':scores}
  dump(ROOT/'development/compression_choice.json',{'choices':choice,'criterion':'median validation RRMS over all five development starts and five conditions; no test nodes scored','total_fit_attempts':len(records),'gradient_budget_per_fit':16})

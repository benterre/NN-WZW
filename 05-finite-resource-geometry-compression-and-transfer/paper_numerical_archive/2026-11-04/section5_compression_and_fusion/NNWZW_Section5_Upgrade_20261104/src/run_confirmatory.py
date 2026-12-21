from paths import *
import argparse,time,subprocess

def protocol(name):
 p=json.loads((ROOT/f'protocols/{name}.json').read_text());assert p['status']=='FROZEN'
 for path,h in p['dependencies_sha256'].items():assert sha(ROOT/path)==h,path
 return p

def transfer():
 from transfer_jobs import make_job,execute
 p=protocol('S5-T2');records=[];start=time.perf_counter()
 for q in [3,5]:
  for s in p['partition_seeds']:
   for i in p['initialization_seeds']:
    ident=f'q{q}_partition{s:02d}_init{i}';cap=ROOT/'confirmatory/transfer_capabilities'/ident;out=ROOT/'confirmatory/transfer'/ident
    if not (out/'run_record.json').exists():
     make_job(q,s,i,p['learning_rate'],p['epochs'],cap,True);execute(cap,out)
    rr=json.loads((out/'run_record.json').read_text());records.append({'id':ident,'Q':q,'partition_seed':s,'init_seed':i,'wall_seconds':rr['wall_seconds'],'model_fits':rr['model_fits'],'total_epochs':rr['total_epochs'],'selected_state_manifest_sha256':sha(out/'selection_seal.json'),'prediction_sha256':sha(out/'predictions.json')});dump(ROOT/'confirmatory/transfer_manifest.json',records)
    print(ident,'complete; total jobs',len(records),'elapsed',round(time.perf_counter()-start,1),flush=True)
 dump(ROOT/'confirmatory/TRANSFER_SEALED.json',{'utc':utc(),'protocol_sha256':sha(ROOT/'protocols/S5-T2.json'),'manifest_sha256':sha(ROOT/'confirmatory/transfer_manifest.json'),'jobs':len(records),'fits':sum(r['model_fits'] for r in records),'statement':'all selected states and target predictions persisted before scoring or query-risk adjudication'})

def compression():
 from compression_jobs import ReducedTask,CONFIGS,persist_reference,fit,GRID,TRAIN,VALID
 from compression_v2 import DT
 import numpy as np,torch
 p=protocol('S5-C2');records=[];start=time.perf_counter()
 # Adaptive D/N states are frozen before the evaluation-informed proxy is run.
 for name,mm,mp in CONFIGS:
  prepstart=time.perf_counter();r=ReducedTask(name,mm,mp,tau=p['tau']);tag=f'{name}_m{mm}+{mp}';root=ROOT/'confirmatory/compression'/tag;root.mkdir(parents=True,exist_ok=True);persist_reference(r,root)
  qh=r.task.ref.hardy_isometry(mm,mp);np.savez(root/'Hardy_frame.npz',Q=qh)
  for seed in p['initialization_seeds']:
   qr=np.linalg.qr(np.random.default_rng(55200+seed).normal(size=(48,48)))[0][:,:mm+mp];np.savez(root/f'Random_seed{seed}.npz',Q=qr)
  dump(root/'condition_preparation.json',{'wall_seconds':time.perf_counter()-prepstart,'reference_setup_seconds':r.setup_seconds,'includes':'reference/Ward/quotient setup and persistence, Hardy/random initial flag generation and persistence'})
  for seed in p['initialization_seeds']:
   for arm in ['D','N']:
    out=root/f'{arm}_seed{seed}'
    if (out/'run.json').exists():rec=json.loads((out/'run.json').read_text())
    else:rec=fit(r,arm,seed,p['learning_rates'][arm],p['gradient_steps'],TRAIN,VALID,out,p['select_every'])
    records.append({'configuration':tag,'path':str(out.relative_to(ROOT)),**rec});dump(ROOT/'confirmatory/compression_manifest.json',records);print(tag,arm,seed,rec['status'],'selected',rec.get('selected_step'),'elapsed',round(time.perf_counter()-start,1),flush=True)
 dump(ROOT/'confirmatory/COMPRESSION_ADAPTIVE_SEALED.json',{'utc':utc(),'manifest_sha256':sha(ROOT/'confirmatory/compression_manifest.json'),'states':len(records),'no_test_outcomes_scored':True})
 for name,mm,mp in CONFIGS:
  r=ReducedTask(name,mm,mp,tau=p['tau']);tag=f'{name}_m{mm}+{mp}';root=ROOT/'confirmatory/compression'/tag
  for seed in p['initialization_seeds']:
   out=root/f'P_seed{seed}'
   if (out/'run.json').exists():rec=json.loads((out/'run.json').read_text())
   else:rec=fit(r,'P',seed,p['learning_rates']['D'],p['gradient_steps'],np.arange(len(GRID)),np.arange(len(GRID)),out,p['select_every'])
   records.append({'configuration':tag,'path':str(out.relative_to(ROOT)),'evaluation_informed':True,**rec});dump(ROOT/'confirmatory/compression_manifest.json',records);print(tag,'P',seed,rec['status'],'elapsed',round(time.perf_counter()-start,1),flush=True)
 dump(ROOT/'confirmatory/COMPRESSION_SEALED.json',{'utc':utc(),'protocol_sha256':sha(ROOT/'protocols/S5-C2.json'),'manifest_sha256':sha(ROOT/'confirmatory/compression_manifest.json'),'states':len(records),'gradient_evaluations':sum(r.get('gradient_evaluations',0) for r in records),'objective_evaluations':sum(r.get('objective_evaluations',0) for r in records),'statement':'all D/N states sealed before full-node proxy; all frames persisted before independent scoring'})
if __name__=='__main__':
 {'transfer':transfer,'compression':compression}[sys.argv[1]]()

"""Trusted orchestrator; never imported by transfer_worker.py."""
from paths import *
import numpy as np,subprocess,itertools,time
from public_alignment import infer_map
from capabilities import validate_public

def make_job(q,partition_seed,init_seed,lr,epochs,capdir,full_controls=False):
 private=json.loads((ROOT/f'stage_a/partition_records/q{q}.json').read_text());p=next(p for p in private['partitions'] if p['seed']==partition_seed);meta=private['metadata'];candidate=[]
 if full_controls:
  for sl,sr in private['gauges']:
   inv=tuple(sr.index(i) for i in range(q));candidate.append([inv[sl[i]] for i in range(q)])
 else:candidate=[]
 job={'metadata':meta,'source_fit':p['source_fit'],'source_validation':p['source_validation'],'source_fit_labels':p['teacher_fitting_labels'],'source_validation_labels':p['teacher_validation_labels'],'target_fit':p['target_fit'],'target_validation':p['target_validation'],'target_test':p['target_test'],'partition_seed':partition_seed,'init_seed':init_seed,'epochs':epochs,'lr':lr,'candidate_maps':sorted(set(map(tuple,candidate))),'S3_control':full_controls}
 validate_public(job);dump(Path(capdir)/'job.json',job);return job

def execute(cap,out):
 Path(out).mkdir(parents=True,exist_ok=True);start=time.perf_counter();p=subprocess.run([sys.executable,str(ROOT/'src/transfer_worker.py'),str(cap),str(out)],capture_output=True,text=True,env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'});(Path(out)/'process.log').write_text(p.stdout+p.stderr)
 if p.returncode:raise RuntimeError(str(out)+' '+p.stderr[-1500:])
 return time.perf_counter()-start
if __name__=='__main__':
 mode=sys.argv[1];records=[]
 if mode=='fixture':
  cap=ROOT/'stage_a/capability_fixture';dump(cap/'job.json',{'forbidden_fixture':str(ROOT/'stage_a/trusted/q3.json')});out=ROOT/'stage_a/capability_fixture_out';execute(cap,out);assert json.loads((out/'forbidden_read_result.json').read_text())['blocked']
  # A cached target tensor is also forbidden, detecting the old designer's access.
  import run_gauge_transfer_v1 as old
  class ForbiddenTensor:
   def __getitem__(self,key):raise PermissionError('unqueried target tensor')
  try:old.analyse(ForbiddenTensor(),np.zeros((3,3,3)),3)
  except PermissionError:cached=True
  else:raise AssertionError('old query designer escaped forbidden tensor')
  cap=ROOT/'stage_a/cost_fixture_cap';out=ROOT/'stage_a/cost_fixture_out';make_job(5,1000,4000,.01,50,cap);wall=execute(cap,out)
  record=json.loads((out/'run_record.json').read_text());dump(ROOT/'stage_a/capability_checks.json',{'old_full_target_designer_blocked':cached,'protected_file_read_blocked':True,'public_forbidden_field_test':False,'fixture_wall_seconds':wall,'model_fits':record['model_fits'],'epochs':50})
  try:validate_public({'metadata':{'theta':[0,1]}})
  except PermissionError:
   r=json.loads((ROOT/'stage_a/capability_checks.json').read_text());r['public_forbidden_field_test']=True;dump(ROOT/'stage_a/capability_checks.json',r)
 elif mode=='development':
  for q in [3,5]:
   for lr in [.01,.02]:
    for seed in range(4000,4005):
     ident=f'q{q}_lr{lr}_init{seed}';cap=ROOT/'development/transfer_capabilities'/ident;out=ROOT/'development/transfer_runs'/ident;make_job(q,1000,seed,lr,500,cap);wall=execute(cap,out);pred=json.loads((out/'predictions.json').read_text());selection=json.loads((out/'selection_seal.json').read_text());teacher=next(r for r in selection['models'] if r['id']=='teacher_S2')['info']['validation_group_MAE'];student=next(r for r in selection['models'] if r['id'].startswith('student'))['info']['validation_group_MAE'];records.append({'Q':q,'lr':lr,'init':seed,'source_validation_MAE':teacher,'target_pseudo_validation_MAE':student,'criterion':.5*(teacher+student),'wall_seconds':wall,'target_exact_label_calls':0});dump(ROOT/'development/transfer_results.json',records);print(ident,'finished',round(wall,2),flush=True)
  means={str(lr):float(np.mean([r['criterion'] for r in records if r['lr']==lr])) for lr in [.01,.02]};selected=min(means,key=lambda x:(means[x],float(x)));dump(ROOT/'development/transfer_choice.json',{'selected_lr':float(selected),'validation_criteria':means,'selection':'average source validation MAE and student pseudo-validation MAE, all development cases; no target fusion values','distinct_fit_executions':40,'architecture_choices':1})

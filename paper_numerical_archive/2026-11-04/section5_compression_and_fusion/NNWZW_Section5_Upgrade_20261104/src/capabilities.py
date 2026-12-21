"""Runtime read/write guard for learner workers; install after numeric imports."""
import sys,os,json
from pathlib import Path
FORBIDDEN={'theta','target_tensor','source_tensor','exact_map','true_map','true_class','target_labels','answer_dependent_queries'}
def validate_public(value):
 if isinstance(value,dict):
  if FORBIDDEN&set(value):raise PermissionError('forbidden privileged field')
  for v in value.values():validate_public(v)
 elif isinstance(value,list):
  for v in value:validate_public(v)

def install_guard(capdir,outdir):
 capdir=Path(capdir).resolve();outdir=Path(outdir).resolve();outdir.mkdir(parents=True,exist_ok=True);src=Path(__file__).resolve().parent
 safe_code={src/n for n in ['transfer_worker.py','transfer_model.py','public_alignment.py','capabilities.py','query_policy.py']};events=[]
 def hook(event,args):
  if event!='open':return
  path,mode,flags=args
  if isinstance(path,int):return
  try:p=Path(path).resolve()
  except Exception:return
  writing=(isinstance(mode,str) and any(c in mode for c in 'wa+')) or (isinstance(flags,int) and bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT)))
  allowed=(p==outdir or outdir in p.parents) if writing else ((p==capdir or capdir in p.parents) or (p==outdir or outdir in p.parents) or p in safe_code or str(p).startswith(sys.base_prefix+'/lib/'))
  events.append({'path':str(p),'writing':bool(writing),'allowed':bool(allowed)})
  if not allowed:raise PermissionError('capability blocked '+str(p))
 sys.addaudithook(hook);return events

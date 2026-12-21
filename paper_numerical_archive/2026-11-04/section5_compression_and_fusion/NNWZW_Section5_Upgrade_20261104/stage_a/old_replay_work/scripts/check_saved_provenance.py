from common import *
import subprocess,ast
OUT=BASE/'corrected';res={}
# Verify author-supplied hashes, without treating their embedded assertions as tests.
late=BASE/'original/oct23';v=json.loads((late/'verification_manifest.json').read_text());res['oct23_manifest_files']=[{'file':name,'status':'MATCH' if sha(late/name)==r['sha256'] else 'MISMATCH'} if (late/name).exists() else {'file':name,'status':'UNAVAILABLE'} for name,r in v['files'].items()]
f=json.loads((ORIGINAL/'campaigns/level_rank_gauge_transfer_confirmation_v1/frozen_interface.json').read_text());res['confirmation_dependency_hashes']=[]
for label,r in f.items():
 for name,h in r.get('artifact_sha256',{}).items():
  prefix,rel=name.split('/',1);sub={'atlas':'level_rank_alignment_atlas_v1','gauge':'level_rank_gauge_transfer_v1'}[prefix];path=ORIGINAL/'campaigns'/sub/rel;res['confirmation_dependency_hashes'].append({'pair':label,'path':str(path.relative_to(BASE)),'expected':h,'actual':sha(path),'match':sha(path)==h})
repo=Path(os.environ.get('NNWZW_SOURCE_REPO','/Users/brandonrobinson/Jupyter/NN-WZW'))
if (repo/'.git').exists():
 res['git_history']=subprocess.check_output(['git','-C',str(repo),'log','--all','--format=%h %aI %s','--','scripts/run_gauge_confirmation_v1.py','scripts/run_gauge_transfer_v1.py','scripts/run_phase2f_charged_training.py'],text=True)
 res['source_functions_match_campaign_commit']=[]
 for commit,fn,names in [('49a4d05','scripts/run_gauge_confirmation_v1.py',['fit','mlp_rows','run']),('895739e','scripts/run_phase2f_charged_training.py',['train','evaluate','main'])]:
  old=ast.parse(subprocess.check_output(['git','-C',str(repo),'show',commit+':'+fn],text=True));cur=ast.parse((ORIGINAL/fn).read_text())
  for n in names:
   get=lambda m:ast.dump(next(x for x in m.body if isinstance(x,(ast.FunctionDef,ast.ClassDef)) and x.name==n),include_attributes=False)
   res['source_functions_match_campaign_commit'].append({'commit':commit,'file':fn,'function':n,'AST_equal':get(old)==get(cur)})
else:
 res['git_history']='Local Git repository unavailable; delivered saved_provenance_checks.json contains the original verification record. Set NNWZW_SOURCE_REPO to recheck history.'
res['chronology_conclusion']='thresholds and results first committed together in available history; source comments/manifests say predeclared but independent pre-result chronology not established; manuscript removes prespecified wording'
write(OUT/'saved_provenance_checks.json',res);print(json.dumps(res,indent=2))

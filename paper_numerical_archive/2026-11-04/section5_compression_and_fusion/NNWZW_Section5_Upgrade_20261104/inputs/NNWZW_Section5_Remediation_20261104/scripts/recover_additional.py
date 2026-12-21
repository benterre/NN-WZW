from pathlib import Path
import json,hashlib,shutil,subprocess,zipfile
BASE=Path(__file__).resolve().parents[1]; D=Path('/Users/brandonrobinson/Downloads'); R=Path('/Users/brandonrobinson/Jupyter/NN-WZW'); out=BASE/'original'; man=[]
def cp(p,to):
 to.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,to);man.append({'source':str(p),'destination':str(to.relative_to(BASE)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
for name in ['frozen_gauge_threeway.py','frozen_gauge_threeway_portable.py','frozen_gauge_threeway_summary.json','threeway_duality_transfer.py','threeway_duality_transfer_portable.py','new_threeway_summary.json','verification_manifest.json','README_REPRODUCTION.md','NNWZW_LearningFromDuality_Experiment_Report.md','frozen_gauge_threeway.csv','new_threeway_results.csv']:
 if (D/name).exists():cp(D/name,out/'oct23'/name)
 else:man.append({'missing':str(D/name)})
backend=Path('/Users/brandonrobinson/Jupyter/nnwzw_experiments')
for p in backend.rglob('*.py'):
 if 'discovery_v2' not in p.parts:cp(p,out/'nnwzw_experiments'/p.relative_to(backend))
for p in (backend/'outputs').glob('sun_*'):
 if any(s in p.name for s in ['level_rank','primary_certification','affine_current_certification']):cp(p,out/'nnwzw_experiments'/'outputs'/p.name)
# Required cross-ratio data and relevant historical source identities.
for path in ['campaigns/phase2_test1_common_observable_v1/cross_ratio_protocol.json']:
 data=subprocess.check_output(['git','-C',str(R),'show','cbf98f4:'+path]);p=out/'cbf98f4'/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
cp(D/'NNWZW_Section5_Evidence.zip',out/'archives'/'NNWZW_Section5_Evidence.zip')
search=[]
for p in D.glob('*.zip'):
 if any(t in p.name.lower() for t in ['wzw','duality','learning','transfer']):
  try:
   with zipfile.ZipFile(p) as z:
    hits=[n for n in z.namelist() if any(t in n for t in ['frozen_gauge_threeway','new_threeway','split_manifest','checkpoint','phase2f_charged_training'])]
   search.append({'archive':str(p),'hits':hits})
  except Exception as e:search.append({'archive':str(p),'error':str(e)})
(out/'additional_manifest.json').write_text(json.dumps(man,indent=2));(BASE/'logs/archive_search.json').write_text(json.dumps(search,indent=2))
print('Copied',sum('source' in x for x in man),'files;',len(search),'archives searched')

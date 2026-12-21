"""Create the source/data ZIP and independently verify its byte manifest."""
from pathlib import Path
import json,hashlib,zipfile,datetime
B=Path(__file__).resolve().parents[1];target=B.parent/(B.name+'_Source.zip')
def include(p):
 rel=p.relative_to(B)
 if '__pycache__' in rel.parts or p.suffix in {'.pyc','.pdf','.aux','.out','.toc'}:return False
 if rel.parts[:2]==('original','archives'):return False
 if rel.parts[:2]==('logs','tex_syntax'):return False
 if rel.parts[:3]==('new_grouped','initial_loader_verification_run','checkpoints'):return False
 if rel.as_posix() in {'SHA256SUMS','PACKAGE_CONTENTS.json','RELEASE_VERIFICATION.json'}:return False
 return True
files=sorted([p for p in B.rglob('*') if p.is_file() and include(p)])
items=[{'path':p.relative_to(B).as_posix(),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]
(B/'PACKAGE_CONTENTS.json').write_text(json.dumps({'format':'source and experimental-data package; no rendered documents','exclusions':['duplicate initial checkpoint binaries','nested original evidence ZIP','generated TeX build files','Python caches'],'files':items},indent=2)+'\n')
files.append(B/'PACKAGE_CONTENTS.json');hashes={p.relative_to(B).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
(B/'SHA256SUMS').write_text(''.join(h+'  '+n+'\n' for n,h in sorted(hashes.items())))
with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for p in sorted(files+[B/'SHA256SUMS']):z.write(p,arcname=B.name+'/'+p.relative_to(B).as_posix())
with zipfile.ZipFile(target) as z:
 for n,h in hashes.items():assert hashlib.sha256(z.read(B.name+'/'+n)).hexdigest()==h,n
 assert len(z.namelist())==len(hashes)+1
verification={'archive':str(target),'bytes':target.stat().st_size,'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'manifest_entries_verified_from_zip_bytes':len(hashes),'source_repository_modified':False,'status':'archive byte manifest verified; scientific limitations remain in report'}
(B/'RELEASE_VERIFICATION.json').write_text(json.dumps(verification,indent=2)+'\n');print(json.dumps(verification,indent=2))

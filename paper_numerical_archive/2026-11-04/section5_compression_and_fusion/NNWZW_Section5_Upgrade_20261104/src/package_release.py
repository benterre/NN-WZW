"""Build the source/evidence ZIP and SHA256 manifest. No numerical mutations.

Run only after all evidence/report edits are finished. The manifest excludes
itself; the ZIP's external checksum covers its complete contents.
"""
from paths import *
import zipfile

def deliver(path):
    rel=path.relative_to(ROOT)
    if '__pycache__' in rel.parts or rel.parts[:2]==('stage_a','derived_import_cache'):
        return False
    if rel.parts[0]=='fresh_replay_logs':
        return False  # only present in disposable replay copies
    if rel.parts[0]=='logs' and path.suffix in ['.pdf','.aux','.out','.toc']:
        return False
    return path.is_file()

files=sorted(p for p in ROOT.rglob('*') if deliver(p) and p not in [ROOT/'SHA256SUMS',ROOT/'PACKAGE_CONTENTS.json'])
members=sorted([str(p.relative_to(ROOT)) for p in files]+['PACKAGE_CONTENTS.json','SHA256SUMS'])
dump(ROOT/'PACKAGE_CONTENTS.json',{'release':'NNWZW Section 5 upgrade 20261104',
    'files':members,'excluded_generated_only':['**/__pycache__/**','stage_a/derived_import_cache/**',
        'fresh_replay_logs/**','logs/**/*.pdf','logs/**/*.aux','logs/**/*.out','logs/**/*.toc'],
    'manifest_rule':'SHA256SUMS hashes every delivered file except itself; external ZIP SHA256 covers the full archive',
    'numerical_inputs':'self-contained; no external absolute cache; dependencies documented in START_HERE.md',
    'external_build_requirements':'20 absent canonical graphics prevent a full manuscript build'})
files.append(ROOT/'PACKAGE_CONTENTS.json')
(ROOT/'SHA256SUMS').write_text(''.join(sha(p)+'  '+str(p.relative_to(ROOT))+'\n' for p in sorted(files)))
files.append(ROOT/'SHA256SUMS')
archive=ROOT.parent/(ROOT.name+'_Source.zip')
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in sorted(files):
        z.write(p,ROOT.name+'/'+str(p.relative_to(ROOT)))
checksum=sha(archive)
archive.with_suffix('.zip.sha256').write_text(checksum+'  '+archive.name+'\n')
print(json.dumps({'archive':str(archive),'sha256':checksum,'members':len(files),
                  'bytes':archive.stat().st_size},indent=2))

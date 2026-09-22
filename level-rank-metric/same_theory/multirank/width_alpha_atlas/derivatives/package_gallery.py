"""Package the combined original and derivative gallery using a strict allow-list.

Reuses the original package selection, readiness checks and fingerprints. Bulk
maps, full figure collections, pilot work and browser profiles are never visited.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import zipfile
import zlib

HERE=Path(__file__).resolve().parent
ATLAS=HERE.parent
sys.path.insert(0,str(ATLAS.parents[3]))
from direct_wzw_progress import progress_run
spec=importlib.util.spec_from_file_location('original_gallery_packaging',ATLAS/'package_gallery.py')
original=importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)

REPRESENTATIVES=('N3_k4_dJH_dJH_config1','N2_k5_d2JH_d2JH_config1',
                 'N4_k2_dJE_dJF_config1','N3_k4_d2JE_d2JF_config1',
                 'N4_k3_dT_dT_config1','N3_k8_d2T_d2T_config1')
EXCLUDED=('smoke','pilot','benchmark','profile','__pycache__')
SUFFIXES={'.py','.md','.json','.xml','.txt'}
REQUIRED=('derivatives/README.md','derivatives/DERIVATION.md','derivatives/gallery_coverage.json',
          'derivatives/data/manifest.json','derivatives/rendered/plots.json',
          'derivatives/gallery_extension.py','derivatives/browser_verify.py','derivatives/verify_figures.py',
          'derivatives/recipes.pkl','derivatives/current_scaling/results.json',
          'derivatives/stress_work/production/recipes.pkl','derivatives/stress_work/production/results.json')


def selection(root):
    root=root.resolve()
    selected=set(original.selection(root))
    derivative=root/'derivatives'
    def add(path):
        if not path.is_file() or path.is_symlink():return
        resolved=path.resolve()
        if not resolved.is_relative_to(root):raise ValueError('Asset escapes atlas directory')
        relative=resolved.relative_to(root).as_posix().lower()
        if any(word in relative for word in EXCLUDED) or relative.endswith('.zip'):return
        if path.name.startswith(('publication_','gallery_package_plan')):return
        selected.add(resolved)
    def reports(folder):
        for current,directories,filenames in os.walk(folder,followlinks=False):
            current=Path(current)
            directories[:]=[name for name in directories if not any(word in name.lower() for word in EXCLUDED) and not (current/name).is_symlink()]
            for name in filenames:
                path=current/name
                if path.suffix.lower() in SUFFIXES or (path.suffix.lower()=='.png' and path.stat().st_size<=2_000_000):add(path)
    for path in derivative.iterdir():
        if path.is_file() and (path.suffix.lower() in SUFFIXES or path.name=='recipes.pkl'):add(path)
    for directory in ['coefficients','recipes']:
        folder=derivative/directory
        if folder.is_dir():
            for path in folder.rglob('*'):
                if path.suffix.lower() in SUFFIXES|{'.npz','.pkl'}:add(path)
    stress=derivative/'stress_work'
    if stress.is_dir():
        for path in stress.iterdir():
            if path.is_file() and path.suffix.lower() in SUFFIXES:add(path)
        for path in (stress/'production').glob('*'):
            if path.suffix.lower() in SUFFIXES|{'.pkl'}:add(path)
    for relative in ['data/manifest.json','rendered/plots.json','current_scaling/results.json']:
        add(derivative/relative)
    for path in (derivative/'bundles').glob('catalogue_*.json'):
        if path.name!='catalogue_gallery.json':add(path)
    for folder in [*derivative.glob('verification_*'),*derivative.glob('browser_verification*'),*derivative.glob('precision_checks*')]:
        if folder.is_dir() and not any(word in folder.name.lower() for word in EXCLUDED):reports(folder)
    for identifier in REPRESENTATIVES:
        for extension in ['png','pdf']:
            add(derivative/'rendered/figures'/(identifier+'_comparison.'+extension))
    return sorted(selected,key=lambda path:path.relative_to(root).as_posix())


def readiness(root):
    previous=original.readiness(root)
    missing=list(previous['missing'])+[name for name in REQUIRED if not (root/name).is_file()]
    missing += ['derivatives/rendered/figures/'+identifier+'_comparison.'+ext
                for identifier in REPRESENTATIVES for ext in ['png','pdf']
                if not (root/'derivatives/rendered/figures'/(identifier+'_comparison.'+ext)).is_file()]
    issues=list(previous['issues'])
    if not missing:
        coverage=json.loads((root/'derivatives/gallery_coverage.json').read_text(encoding='utf-8'))
        plots=json.loads((root/'derivatives/rendered/plots.json').read_text(encoding='utf-8'))
        if coverage['map_count']!=288 or coverage['pair_count']!=29 or coverage.get('partial_smoke') or coverage.get('unbundled_smoke'):
            issues.append('Derivative gallery is incomplete or a smoke build')
        if plots['running'] or len(plots['maps'])!=288:issues.append('Derivative rendering is incomplete')
        if coverage['gallery_sha256']!=hashlib.sha256((root/'index.html').read_bytes()).hexdigest():issues.append('Gallery changed after derivative coverage was recorded')
    return {'ready':not missing and not issues,'missing':missing,'issues':issues}


GUIDE='''WZW 301 x 301 width/alpha atlas, including current and stress derivatives

VIEWING: Open index.html directly in a browser. It embeds 1,085 matched
comparison previews: the original 797 plus 288 derivative comparisons over
all 29 ordered pairs. Six original and six derivative featured PNG/PDF pairs,
supporting figures and historical figures are included. Every new derivative
panel contains 301 genuinely evaluated alpha coordinates and 301 distinct
integer widths: 90,601 combinations per representation, without interpolation.

FULL DOWNLOADS: Other full-resolution figures and evaluated map arrays are in
the separately published figure/data ZIPs linked by the gallery. Extract both
original and derivative bundles AT THE ATLAS ROOT beside index.html, preserving
their relative paths. Derivative ZIP entries already start with derivatives/;
do not extract them inside the derivatives subdirectory again.

REPRODUCTION: Scripts require the matching repository checkout, the existing
exact coefficient machinery and the project's CPU virtual environment. This
ZIP is not a standalone Python installation. Place its contents at
level-rank-metric/same_theory/multirank/width_alpha_atlas within that checkout.
Read README.md and derivatives/README.md for commands. Follow the user's local
Progress Relay guide for private environment-based configuration. No GPU is used.

The maps measure deterministic finite-width bias against each realization's own
Gaussian-elementary expectation at the same finite annulus. They do not measure
sampling uncertainty, continuum error or stochastic speedup.

INTEGRITY: GALLERY_CONTENTS.json records SHA256 and CRC32 for each source asset.
The external catalogue_gallery.json records the ZIP SHA256 and CRC32 and a full
ZIP CRC check. Bulk maps, full figure collections, browser profiles, pilot work,
credentials, and nested ZIPs are excluded.
'''


def package(root,destination,files,run,name):
    path=destination/name
    records=[]
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as archive:
        with run.task('Combined gallery assets',total=len(files) or None,unit='files') as task:
            for file in files:
                before=file.stat()
                name=file.relative_to(root).as_posix()
                digest,crc,size=hashlib.sha256(),0,0
                info=zipfile.ZipInfo.from_file(file,arcname=name)
                info.compress_type=zipfile.ZIP_DEFLATED
                with file.open('rb') as source,archive.open(info,'w') as target:
                    for block in iter(lambda:source.read(1024*1024),b''):
                        target.write(block)
                        digest.update(block)
                        crc=zlib.crc32(block,crc)
                        size+=len(block)
                after=file.stat()
                if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise RuntimeError('Source changed while packaging: '+name)
                records.append({'file':name,'bytes':size,'sha256':digest.hexdigest(),'crc32':f'{crc&0xffffffff:08x}'})
                task.advance()
        archive.writestr('GALLERY_README.txt',GUIDE)
        archive.writestr('GALLERY_CONTENTS.json',json.dumps({'files':records,'generated_files':['GALLERY_README.txt','GALLERY_CONTENTS.json']},indent=2)+'\n')
    with run.task('Combined archive integrity',total=1,unit='archives') as task:
        with zipfile.ZipFile(path) as check:
            bad=check.testzip()
            if bad is not None:raise RuntimeError('ZIP CRC verification failed: '+bad)
            entries=[{'file':row.filename,'bytes':row.file_size,'compressed_bytes':row.compress_size,'crc32':f'{row.CRC:08x}'} for row in check.infolist()]
            guide=check.read('GALLERY_README.txt').decode('utf-8')
            assert '1,085' in guide and 'AT THE ATLAS ROOT' in guide
        digest,crc=original.fingerprints(path)
        task.advance()
    return {'file':path.name,'bytes':path.stat().st_size,'sha256':digest,'crc32':crc,'crc_verified':True,
            'contents':[row['file'] for row in entries],'entries':entries,'source_files':records}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--atlas',type=Path,default=ATLAS)
    parser.add_argument('--output',type=Path,default=HERE/'bundles')
    parser.add_argument('--archive-name',default='gallery_and_reproduction_derivatives.zip')
    parser.add_argument('--max-mb',type=float,default=100)
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--plan-file',type=Path)
    args=parser.parse_args()
    if Path(args.archive_name).name!=args.archive_name or not args.archive_name.endswith('.zip'):raise ValueError('Archive name must be a plain ZIP filename')
    root=args.atlas.resolve()
    files=selection(root)
    state=readiness(root)
    result={'kind':'combined_gallery','status':'selection_only' if args.dry_run else 'pending',
            'source_file_count':len(files),'uncompressed_source_bytes':sum(path.stat().st_size for path in files),
            'readiness':state,'archives':[],'format':'Extract at atlas root; derivative file entries retain derivatives/ prefix'}
    start=time.perf_counter()
    with progress_run('WZW derivative gallery package','Compact combined gallery and exact derivative reproduction materials') as run:
        result['connected']=run.wait_connected(timeout=10)
        if args.dry_run:
            with run.task('Combined asset selection',total=1,unit='plans') as task:
                result['selected_files']=[path.relative_to(root).as_posix() for path in files]
                task.advance()
        else:
            if not state['ready']:raise RuntimeError('Gallery is incomplete: '+json.dumps(state))
            args.output.mkdir(parents=True,exist_ok=True)
            if (args.output/'catalogue_gallery.json').exists():raise FileExistsError('Refuse to replace a completed catalogue')
            record=package(root,args.output,files,run,args.archive_name)
            result['archives'].append(record)
            if record['bytes']>args.max_mb*1_000_000:raise RuntimeError('ZIP exceeds size cap; retained for inspection without a completed catalogue')
            result['status']='complete'
    result.update(flush=run.flush_ok,seconds=time.perf_counter()-start)
    destination=args.plan_file if args.dry_run else args.output/'catalogue_gallery.json'
    if destination:
        with destination.open('x',encoding='utf-8') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps({key:value for key,value in result.items() if key not in ['selected_files','archives']}|{'archives':[{key:row[key] for key in ['file','bytes','sha256','crc_verified']} for row in result['archives']]}))


if __name__=='__main__':main()

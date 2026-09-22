"""Package lossless atlas figures/data into independent, bounded-size ZIP downloads."""
from __future__ import annotations
import argparse,hashlib,json,sys,time,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parents[3]))
from direct_wzw_progress import progress_run


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--atlas',type=Path,default=HERE);ap.add_argument('--kind',choices=['data','figures'],required=True);ap.add_argument('--pairs',nargs='*');ap.add_argument('--max-mb',type=int,default=85);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();root=a.atlas.resolve();a.output.mkdir(parents=True,exist_ok=True)
    catalog=a.output/('catalogue_'+a.kind+'.json')
    if catalog.exists():raise FileExistsError('Refuse to overwrite a completed bundle catalogue')
    manifest=json.loads((root/'data/manifest.json').read_text(encoding='utf-8'));pairs={}
    for row in manifest['maps']:pairs.setdefault(f"N{row['N']}_k{row['k']}",[]).append(row)
    jobs=[]
    for pair,rows in pairs.items():
        if a.pairs and pair not in a.pairs:continue
        if a.kind=='data':
            files=[root/'coefficients'/(pair+ext) for ext in ['.npz','.json']]
            files += [root/'data'/row['data_file'] for row in rows]
        else:
            files=[root/'rendered/figures'/(row['id']+'_'+layout+'.'+ext) for row in rows for layout in ['comparison','A','B','dominance'] for ext in ['png','pdf']]
            files += [root/'rendered/plot_analysis'/(row['id']+'.npz') for row in rows]
        chunks=[];current=[];size=0
        for file in files:
            if not file.is_file():raise FileNotFoundError(file)
            if size+file.stat().st_size>a.max_mb*1_000_000 and current:chunks.append(current);current=[];size=0
            current.append(file);size+=file.stat().st_size
        if current:chunks.append(current)
        for i,chunk in enumerate(chunks,1):jobs.append((pair,i,chunk))
    result={'kind':a.kind,'format':'Independent standard ZIP files; extract all selected parts into one atlas directory, preserving relative paths','max_uncompressed_bytes_per_part':a.max_mb*1_000_000,'archives':[]};start=time.perf_counter()
    with progress_run('WZW atlas '+a.kind+' downloads','Lossless ZIP archives of the evaluated grids and vector/raster figures') as run:
        result['connected']=run.wait_connected(timeout=10)
        with run.task('Download archives',total=len(jobs) or None,unit='archives') as task:
            for pair,index,files in jobs:
                name=f'{a.kind}_{pair}_part{index:02d}.zip';path=a.output/name
                if path.exists():raise FileExistsError(path)
                with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as archive:
                    for file in files:archive.write(file,file.relative_to(root).as_posix())
                    archive.writestr('BUNDLE_README.txt','Finite-width bias atlas. Every headline error panel is 301 alpha by301 distinct integer-width values. Extract all selected parts alongside index.html. CPU analytic coefficient evaluation; these are not simulated networks. See README.md and data/manifest.json for the physical reference, metrics and uncertainty distinctions.\n')
                with zipfile.ZipFile(path) as check:
                    if check.testzip() is not None:raise RuntimeError('Archive CRC verification failed')
                record={'crc_verified':True,'file':name,'pair':pair,'part':index,'bytes':path.stat().st_size,'sha256':digest(path),'contents':[file.relative_to(root).as_posix() for file in files]};result['archives'].append(record);task.advance()
    result['flush']=run.flush_ok;result['seconds']=time.perf_counter()-start;catalog.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps({'archives':len(jobs),'bytes':sum(r['bytes'] for r in result['archives']),'seconds':result['seconds'],'connected':result['connected'],'flush':result['flush']}))


if __name__=='__main__':main()

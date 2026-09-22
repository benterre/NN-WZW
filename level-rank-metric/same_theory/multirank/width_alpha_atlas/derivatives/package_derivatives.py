"""Unique derivative data/figure archives, extracted at the existing atlas root."""
from __future__ import annotations
import argparse, json, sys, time, zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
ATLAS=HERE.parent
sys.path[:0]=[str(ATLAS),str(ATLAS.parents[3])]
from package_atlas import digest
from direct_wzw_progress import progress_run

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--kind',choices=['data','figures'],required=True)
    ap.add_argument('--output',type=Path,default=HERE/'bundles')
    ap.add_argument('--pairs',nargs='*')
    ap.add_argument('--max-mb',type=float,default=85)
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    catalog=a.output/('catalogue_'+a.kind+'.json')
    if catalog.exists():raise FileExistsError(catalog)
    manifest=json.loads((HERE/'data/manifest.json').read_text(encoding='utf-8'))
    pairs={}
    for row in manifest['maps']:pairs.setdefault(f"N{row['N']}_k{row['k']}",[]).append(row)
    jobs=[]
    for pair,rows in pairs.items():
        if a.pairs and pair not in a.pairs:continue
        if a.kind=='data':
            files=[HERE/'coefficients'/(pair+ext) for ext in ['.npz','.json']]
            files += [HERE/'data'/row['data_file'] for row in rows]
        else:
            files=[HERE/'rendered/figures'/(row['id']+'_'+layout+'.'+ext) for row in rows for layout in ['comparison','A','B','dominance'] for ext in ['png','pdf']]
            files += [HERE/'rendered/plot_analysis'/(row['id']+'.npz') for row in rows]
        group=[];size=0;part=1
        for path in files:
            if not path.is_file():raise FileNotFoundError(path)
            if group and size+path.stat().st_size>a.max_mb*1_000_000:
                jobs.append((pair,part,group));group=[];size=0;part+=1
            group.append(path);size+=path.stat().st_size
        if group:jobs.append((pair,part,group))
    result={'kind':a.kind,'format':'Independent ZIP files; extract at width_alpha_atlas alongside index.html. Entries include derivatives/ prefix.','archives':[]}
    started=time.perf_counter()
    with progress_run('WZW derivative '+a.kind+' downloads','Complete derivative arrays and figures, with unique names preserving previous archives') as run:
        result['connected']=run.wait_connected(timeout=10)
        with run.task('Derivative archives',total=len(jobs) or None,unit='archives') as task:
            for pair,part,files in jobs:
                path=a.output/f'derivative_{a.kind}_{pair}_part{part:02d}.zip'
                with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
                    for source in files:archive.write(source,source.relative_to(ATLAS).as_posix())
                    archive.writestr('DERIVATIVE_BUNDLE_README.txt','Extract at the atlas root alongside index.html. Each map contains301 independent alpha values and301 distinct integer widths. Exact finite-network mean biases from complete inverse-width polynomials, not Monte Carlo realizations. Derivatives are Wirtinger derivatives before physical normalization. See derivatives/REPORT.md and PROTOCOL.json.\n')
                with zipfile.ZipFile(path) as archive:
                    if archive.testzip() is not None:raise RuntimeError('ZIP CRC failed')
                result['archives'].append({'file':path.name,'pair':pair,'part':part,'bytes':path.stat().st_size,'sha256':digest(path),'crc_verified':True,'contents':[p.relative_to(ATLAS).as_posix() for p in files]})
                task.advance()
    result.update(flush=run.flush_ok,seconds=time.perf_counter()-started)
    catalog.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'archives':len(jobs),'bytes':sum(x['bytes'] for x in result['archives']),'connected':result['connected'],'flush':result['flush']}),flush=True)

if __name__=='__main__':main()

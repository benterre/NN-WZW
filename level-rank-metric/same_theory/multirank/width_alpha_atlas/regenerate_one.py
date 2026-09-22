"""Regenerate one full-resolution comparison using its map and saved global scales."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
from plot_atlas import render_map,scale_group,check_grid
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parents[3]))
from direct_wzw_progress import progress_run


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--id',required=True);ap.add_argument('--data',type=Path,required=True);ap.add_argument('--styles',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((a.data/'manifest.json').read_text(encoding='utf-8'));styles=json.loads(a.styles.read_text(encoding='utf-8'));row=next(r for r in manifest['maps'] if r['id']==a.id)
    assert hashlib.sha256((a.data/'manifest.json').read_bytes()).hexdigest()==styles['data_manifest_sha256']
    with progress_run('WZW one-map reproduction','Use the exact evaluated301×301 array and the full-atlas shared colour scale') as run:
        connected=run.wait_connected(timeout=10)
        with run.task('Matched comparison and standalone panels',total=1,unit='map sets') as task:
            with np.load(a.data/row['data_file']) as d:
                check_grid(d['widths'],d['alphas'],d['error_A'],d['error_B'],required_q=301)
                result=render_map(d,row,a.output/'figures',styles['family_limits'][scale_group(row)],dpi=styles['dpi'],law=manifest['law'])
            task.advance()
    result.update(connected=connected,flush=run.flush_ok,styles_sha256=hashlib.sha256(a.styles.read_bytes()).hexdigest(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (a.output/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps({'id':a.id,'Q':result['Q'],'connected':connected,'flush':run.flush_ok}))


if __name__=='__main__':main()

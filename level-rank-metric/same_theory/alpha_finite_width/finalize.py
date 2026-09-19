"""Check completed evidence, preserve provenance, and hash the deliverable files."""
import hashlib,json,os,re,sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from direct_wzw_progress import progress_run


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    here=Path(__file__).resolve().parent;read=lambda p:json.loads((here/p).read_text(encoding='utf-8'))
    completion={'timestamp_UTC':datetime.now(timezone.utc).isoformat(),'device':'CPU','checks':{}}
    with progress_run('WZW alpha completed evidence','Verify completed datasets, links, manuscript preservation and content hashes') as run:
        completion['relay_connected']=run.wait_connected(timeout=10)
        with run.task('Completed evidence checks',total=5,unit='checks') as task:
            samples=read('results/sampling_v2/results.json');cost=read('results/matched_cost_v2/results.json')
            assert len(samples['runs'])==44 and 'relay_flush_ok' in samples
            assert len(cost['runs'])==6 and 'relay_flush_ok' in cost
            completion['raw_networks']=sum(r['S'] for r in samples['runs'] if r['method']=='raw')
            completion['conditional_networks']=sum(r['S'] for r in samples['runs'] if r['method']=='conditional')
            archive=np.load(here/'results/sampling_v2/ensembles.npz')
            for r in samples['runs']:
                key=f"{r['model']}_{r['method']}_{r['width']}_{r['alpha']:g}"
                value=archive[key];assert value.shape[0]==r['S'] and np.isfinite(value).all()
                assert np.allclose(value.mean(axis=0).real,r['statistics']['mean_real'],rtol=1e-12,atol=1e-10)
            archive.close();completion['checks']['all_44_saved_ensembles']=True;task.advance()
            controls=read('results/controls_v1/results.json')
            for path,record in controls['source_hashes'].items():assert digest(Path(path))==record['sha256']
            completion['checks']['read_only_sources_unchanged']=True;task.advance()
            for r in cost['runs']:
                assert r['chosen']['bias_rms']<=.003 and r['exact_uncertainty_rms']<=.0015
            completion['checks']['all_six_cost_gates']=True;task.advance()
            for f in here.glob('*.md'):
                text=f.read_text(encoding='utf-8')
                assert not any(ord(c)<32 and c not in '\n\r\t' for c in text),f.name
                assert '\u00c3' not in text and '\ufffd' not in text,f.name
                for match in re.finditer(r'\]\(([^)]+)\)',text):
                    link=match.group(1)
                    if not link.startswith(('http','mailto:','#')):assert (f.parent/link).exists(),(f.name,link)
            completion['checks']['report_links_and_text']=True;task.advance()
            assert '43 passed' in (here/'results/tests_final.txt').read_text()
            precision=read('results/path_precision/results.json')
            assert max(r['double_precision_relative_difference'] for r in precision['runs'])<1e-8
            completion['checks']['tests_and_path_precision']=True;task.advance()
    completion['relay_flush_ok']=run.flush_ok
    (here/'results/completion.json').write_text(json.dumps(completion,indent=2)+'\n',encoding='utf-8')
    event={'event':'completed_ensembles_and_deliverables','evidence':'results/completion.json',
           'raw_networks':completion['raw_networks'],'conditional_networks':completion['conditional_networks'],
           'result':'44 saved finite-law ensemble cells and six cost runs verified. All report links resolve; original source hashes unchanged.'}
    evidence=here/'RESEARCH_EVIDENCE.jsonl'
    lines=[json.loads(x) for x in evidence.read_text().splitlines() if x.strip()]
    lines=[x for x in lines if x.get('event')!=event['event']]+[event]
    evidence.write_text(''.join(json.dumps(x)+'\n' for x in lines),encoding='utf-8')
    secret=os.environ.get('PROGRESS_RELAY_PRODUCER_TOKEN','')
    records={}
    for f in sorted(here.rglob('*')):
        if not f.is_file() or '__pycache__' in f.parts or f.suffix in {'.pyc','.aux','.log'} or f.name=='MANIFEST.json':continue
        if secret and f.suffix in {'.py','.json','.jsonl','.md','.txt'}:assert secret.encode() not in f.read_bytes(),f.name
        records[f.relative_to(here).as_posix()]={'bytes':f.stat().st_size,'sha256':digest(f)}
    manifest={'generated_UTC':datetime.now(timezone.utc).isoformat(),'exclusions':['MANIFEST.json','Python bytecode','auxiliary TeX logs'],
              'manuscript_sha256':'88905fdab37128aa4c4dde48e0ea8fed6f21a7dfc730ad7ccbf6577e6333e91b','files':records}
    (here/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'files_hashed':len(records),'raw_networks':completion['raw_networks'],'conditional_networks':completion['conditional_networks'],'all_checks':True}))


if __name__=='__main__':main()

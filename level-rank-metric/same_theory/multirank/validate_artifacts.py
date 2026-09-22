"""End-to-end evidence integrity checks; no scientific claims inferred from tests."""
import argparse,hashlib,json,os,re,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];sys.path.insert(0,str(ROOT))
from direct_wzw_progress import progress_run


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);a=ap.parse_args();out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=False)
    result={'baseline_hashes':{},'arrays':{},'markdown_issues':[],'credential_matches':[],'oversized_files':[],'intentional_infinite_width_labels':[]};manifest={}
    baseline=json.loads((HERE/'BASELINE_MANIFEST.json').read_text(encoding='utf-8'))
    for name,want in baseline['sources'].items():
        p=Path(name);p=p if p.is_absolute() else ROOT/p
        actual=hashlib.sha256(p.read_bytes()).hexdigest();result['baseline_hashes'][name]=actual==want;assert actual==want,name
    files=[p for p in HERE.rglob('*') if p.is_file() and not any(s in p.parts for s in ['__pycache__','.pytest_cache']) and out not in p.parents]
    token=os.environ.get('PROGRESS_RELAY_PRODUCER_TOKEN','').encode()
    with progress_run('WZW final evidence checks','Read-only baseline hashes, numerical arrays, document links and secret exclusion') as run:
        result['connected']=run.wait_connected(10)
        with run.task('Evidence files checked',total=len(files),unit='files') as task:
            for p in files:
                raw=p.read_bytes();rel=p.relative_to(HERE).as_posix();manifest[rel]={'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
                if len(raw)>95_000_000:result['oversized_files'].append(rel)
                if token and len(token)>8 and token in raw:result['credential_matches'].append(rel)
                if p.suffix=='.npz':
                    with np.load(p,allow_pickle=False) as data:
                        for key in data.files:
                            arr=data[key]
                            if np.issubdtype(arr.dtype,np.number):
                                count=int(np.count_nonzero(~np.isfinite(arr)))
                                if count:
                                    if key=='widths' and np.all(np.isfinite(arr)|np.isposinf(arr)):
                                        result['intentional_infinite_width_labels'].append({'file':rel,'count':count,'meaning':'exact Gaussian infinite-width label, not a sampled network'})
                                    else:result['arrays'][rel+'::'+key]={'nonfinite':count,'shape':list(arr.shape)}
                if p.suffix=='.md':
                    s=raw.decode('utf-8')
                    controls=sorted(set(ord(c) for c in s if ord(c)<32 and c not in '\r\n\t'))
                    if controls:result['markdown_issues'].append({'file':rel,'controls':controls})
                    for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',s):
                        if target.startswith(('http:','https:','#','mailto:')):continue
                        target=target.split('#')[0].strip('<>')
                        if target and not (p.parent/target).exists():result['markdown_issues'].append({'file':rel,'missing_link':target})
                task.advance()
    result['flush']=run.flush_ok
    registry=json.loads((HERE/'algebra/results/registry.json').read_text(encoding='utf-8'));result['pairs']=len(registry);assert len(registry)==29
    learning=json.loads((HERE/'learning/production_v2/results.json').read_text(encoding='utf-8'));result['response_fits']=len(learning['runs']);assert result['response_fits']==240
    result['files']=len(manifest);result['total_bytes']=sum(r['bytes'] for r in manifest.values())
    result['passed']=not any([result['arrays'],result['markdown_issues'],result['credential_matches'],result['oversized_files']])
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    (out/'MANIFEST.json').write_text(json.dumps({'scope':'Campaign files excluding this validation output and caches; baseline hashes checked separately','files':manifest},indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['baseline_hashes']},indent=2))
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()

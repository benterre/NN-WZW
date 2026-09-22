"""Hash the delivered noise sources, documents and numerical evidence."""
import hashlib,json
from pathlib import Path


def main():
    here=Path(__file__).resolve().parent;rows=[]
    for p in sorted(here.rglob('*')):
        if not p.is_file() or p.name=='MANIFEST.json' or any(x in p.parts for x in ['__pycache__','.pytest_cache']):continue
        data=p.read_bytes()
        rows.append({'path':p.relative_to(here).as_posix(),'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
    (here/'MANIFEST.json').write_text(json.dumps({'scope':'owned multirank/noise outputs only; excludes caches and this manifest',
        'file_count':len(rows),'total_bytes':sum(x['bytes'] for x in rows),'files':rows},indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'files':len(rows),'bytes':sum(x['bytes'] for x in rows)}))


if __name__=='__main__':main()

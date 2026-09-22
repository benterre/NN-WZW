"""Publish atlas ZIP assets to the authorized repository; credentials stay in memory."""
from __future__ import annotations
import argparse,hashlib,json,os,subprocess,sys,time,urllib.error,urllib.parse,urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parents[3]))
from direct_wzw_progress import progress_run


def git_token():
    env=os.environ.copy();env['GIT_TERMINAL_PROMPT']='0';env['GCM_INTERACTIVE']='Never'
    r=subprocess.run(['git','credential','fill'],input='protocol=https\nhost=github.com\n\n',capture_output=True,text=True,env=env)
    if r.returncode:raise RuntimeError('Existing GitHub credential could not be loaded noninteractively')
    pairs=dict(line.split('=',1) for line in r.stdout.splitlines() if '=' in line)
    if not pairs.get('password'):raise RuntimeError('GitHub credential has no password/token field')
    return pairs['password']


def api(token,url,method='GET',data=None,content_type='application/json'):
    if not url.startswith(('https://api.github.com/','https://uploads.github.com/')):raise ValueError('Unexpected publication host')
    headers={'Authorization':'Bearer '+token,'Accept':'application/vnd.github+json','User-Agent':'WZW-width-alpha-atlas','X-GitHub-Api-Version':'2022-11-28'}
    if data is not None:headers['Content-Type']=content_type
    payload=json.dumps(data).encode() if isinstance(data,dict) else data
    request=urllib.request.Request(url,data=payload,method=method,headers=headers)
    try:
        with urllib.request.urlopen(request,timeout=300) as response:return json.load(response)
    except urllib.error.HTTPError as exc:
        # Never print headers, request objects or credential-manager output.
        if exc.code==404:return None
        raise RuntimeError(f'GitHub API HTTP status {exc.code}') from None


def upload(token,release,file):
    raw=file.read_bytes();sha=hashlib.sha256(raw).hexdigest()
    url=release['upload_url'].split('{',1)[0]+'?'+urllib.parse.urlencode({'name':file.name})
    result=api(token,url,'POST',raw,'application/zip' if file.suffix=='.zip' else 'application/octet-stream')
    if result is None or result['size']!=len(raw):raise RuntimeError('Uploaded asset size check failed')
    if result.get('digest') and result['digest']!='sha256:'+sha:raise RuntimeError('Uploaded asset digest mismatch')
    return {'file':file.name,'bytes':len(raw),'sha256':sha,'asset_id':result['id'],'url':result['browser_download_url'],'remote_digest':result.get('digest'),'state':result['state']}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repository',default='benterre/NN-WZW');ap.add_argument('--tag',default='width-alpha-atlas-301-2026-09-22');ap.add_argument('--target',default='main');ap.add_argument('--notes',type=Path);ap.add_argument('--assets',type=Path);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--check',action='store_true');ap.add_argument('--publish',action='store_true');a=ap.parse_args()
    if a.repository!='benterre/NN-WZW':raise ValueError('Only the user-authorized project repository is allowed')
    base='https://api.github.com/repos/'+a.repository;token=git_token();result={'repository':a.repository,'tag':a.tag,'assets':[]};a.output.parent.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    with progress_run('WZW atlas repository downloads','Authenticated upload of complete reproducible figure and numerical bundles') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        with run.task('Repository access',total=1,unit='checks') as task:
            repo=api(token,base)
            if not repo or not repo.get('permissions',{}).get('push'):raise RuntimeError('Repository write permission unavailable')
            result['repository_access_verified']=True;task.advance()
        if not a.check:
            release=api(token,base+'/releases/tags/'+urllib.parse.quote(a.tag))
            if release is None:
                all_releases=api(token,base+'/releases?per_page=100');release=next((r for r in all_releases if r['tag_name']==a.tag),None)
            body=a.notes.read_text(encoding='utf-8-sig') if a.notes else 'Dense301×301 multirank finite-width bias figures and exact coefficient data.'
            if release is None:
                release=api(token,base+'/releases','POST',{'tag_name':a.tag,'target_commitish':a.target,'name':'WZW width-alpha atlas —301×301 grids','body':body,'draft':True,'prerelease':False})
            result['release_id']=release['id'];result['release_url']=release['html_url']
            existing=[];page=1
            while True:
                batch=api(token,release['assets_url']+f'?per_page=100&page={page}');existing.extend(batch)
                if len(batch)<100:break
                page+=1
            byname={r['name']:r for r in existing};files=sorted(a.assets.glob('*.zip')) if a.assets else []
            with run.task('Downloadable assets',total=len(files) or None,unit='archives') as task:
                pending=[]
                for file in files:
                    previous=byname.get(file.name)
                    if previous:
                        sha=hashlib.sha256(file.read_bytes()).hexdigest()
                        if previous['size']!=file.stat().st_size or (previous.get('digest') and previous['digest']!='sha256:'+sha):raise RuntimeError('Existing remote archive differs; refusing overwrite')
                        result['assets'].append({'file':file.name,'bytes':file.stat().st_size,'sha256':sha,'asset_id':previous['id'],'url':previous['browser_download_url'],'remote_digest':previous.get('digest'),'state':previous['state'],'reused':True});task.advance()
                    else:pending.append(file)
                with ThreadPoolExecutor(max_workers=2) as workers:
                    futures={workers.submit(upload,token,release,file):file for file in pending}
                    for future in as_completed(futures):
                        result['assets'].append(future.result());a.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');task.advance()
            if a.publish:
                release=api(token,base+'/releases/'+str(release['id']),'PATCH',{'draft':False,'target_commitish':a.target,'body':body})
            result['draft']=release['draft'];result['release_url']=release['html_url']
    result['relay_flush_ok']=run.flush_ok;result['seconds']=time.perf_counter()-started;a.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps({k:v for k,v in result.items() if k!='assets'}))


if __name__=='__main__':main()

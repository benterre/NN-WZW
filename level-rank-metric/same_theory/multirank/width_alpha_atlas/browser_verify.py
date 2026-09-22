"""CPU headless-browser check of our local gallery; no user browser profile is used."""
from __future__ import annotations
import argparse,asyncio,base64,json,os,subprocess,sys,time
from pathlib import Path
import websockets
from websockets.exceptions import ConnectionClosed
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parents[3]))
from direct_wzw_progress import progress_run


class Browser:
    def __init__(self,ws):self.ws=ws;self.counter=0
    async def call(self,method,params=None,session=None):
        self.counter+=1;request={'id':self.counter,'method':method,'params':params or {}}
        if session:request['sessionId']=session
        await self.ws.send(json.dumps(request))
        deadline=time.monotonic()+45
        while True:
            remaining=deadline-time.monotonic()
            if remaining<=0:raise TimeoutError('Browser command timed out: '+method)
            response=json.loads(await asyncio.wait_for(self.ws.recv(),timeout=remaining))
            if response.get('id')!=self.counter:continue
            if 'error' in response:raise RuntimeError(response['error']['message'])
            return response.get('result',{})
    async def evaluate(self,expression,session,await_promise=False):
        r=await self.call('Runtime.evaluate',{'expression':expression,'returnByValue':True,'awaitPromise':await_promise},session)
        if r.get('exceptionDetails'):raise RuntimeError('Gallery JavaScript evaluation failed')
        return r['result'].get('value')


async def verify(args,reporter):
    executable=Path('C:/Program Files/Google/Chrome/Application/chrome.exe')
    if not executable.exists():executable=Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')
    if not executable.exists():raise FileNotFoundError('No installed Chrome/Edge browser')
    profile=args.output/'isolated_browser_profile';profile.mkdir()
    startup=subprocess.STARTUPINFO();startup.dwFlags|=subprocess.STARTF_USESHOWWINDOW;startup.wShowWindow=0
    process=subprocess.Popen([str(executable),'--headless=new','--disable-gpu','--use-angle=swiftshader','--disable-background-networking','--disable-extensions','--disable-sync','--no-first-run','--no-default-browser-check','--remote-debugging-address=127.0.0.1','--remote-debugging-port=0','--user-data-dir='+str(profile.resolve()),'about:blank'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,startupinfo=startup)
    result={'browser':'installed Chrome/Edge, headless, GPU disabled, isolated new profile','screenshots':[]}
    try:
        active=profile/'DevToolsActivePort'
        with reporter.task('Start isolated CPU browser',total=1,unit='phases') as task:
            deadline=time.monotonic()+30
            while not active.exists():
                if process.poll() is not None:raise RuntimeError('Headless browser exited before readiness')
                if time.monotonic()>deadline:raise TimeoutError('Headless browser did not become ready')
                await asyncio.sleep(.1)
            port,path=active.read_text().splitlines()[:2];task.advance()
        async with websockets.connect('ws://127.0.0.1:'+port+path,max_size=None,open_timeout=10) as ws:
            browser=Browser(ws);target=await browser.call('Target.createTarget',{'url':'about:blank'});attached=await browser.call('Target.attachToTarget',{'targetId':target['targetId'],'flatten':True});session=attached['sessionId']
            await browser.call('Page.enable',session=session)
            await browser.call('Emulation.setDeviceMetricsOverride',{'width':1500,'height':1150,'deviceScaleFactor':1,'mobile':False},session)
            with reporter.task('Load and inspect local gallery',total=1,unit='pages') as task:
                gallery_url=args.gallery.resolve().as_uri()
                navigation=await browser.call('Page.navigate',{'url':gallery_url},session)
                if navigation.get('errorText'):raise RuntimeError(navigation['errorText'])
                deadline=time.monotonic()+120
                ready_expression='document.readyState==="complete" && location.href==='+json.dumps(gallery_url)+' && document.querySelectorAll(".pair-group article").length===797'
                while not await browser.evaluate(ready_expression,session):
                    if time.monotonic()>deadline:raise TimeoutError('Gallery load timed out')
                    await asyncio.sleep(.2)
                await browser.evaluate('document.fonts.ready.then(()=>true)',session,True)
                state=await browser.evaluate("({title:document.title,maps:document.querySelectorAll('.pair-group article').length,featured:document.querySelectorAll('article[id^=featured]').length,groups:document.querySelectorAll('.pair-group').length,supporting:document.querySelectorAll('.supporting-gallery article').length,duplicateIds:(()=>{const x=[...document.querySelectorAll('[id]')].map(n=>n.id);return x.length-new Set(x).size})()})",session)
                assert state['maps']==797 and state['featured']==6 and state['groups']==29 and state['supporting']==42 and state['duplicateIds']==0,state
                decoded=await browser.evaluate("Promise.all([...document.querySelectorAll('article[id^=featured] img,.supporting-gallery img')].map(async x=>{x.loading='eager';await x.decode();return {width:x.naturalWidth,height:x.naturalHeight}}))",session,True)
                assert len(decoded)==48 and all(x['width']>0 and x['height']>0 for x in decoded),decoded
                result['embedded_preview_decode_count']=len(decoded)
                result['page']=state;shot=await browser.call('Page.captureScreenshot',{'format':'png','captureBeyondViewport':False},session);(args.output/'gallery_top.png').write_bytes(base64.b64decode(shot['data']));result['screenshots'].append('gallery_top.png');task.advance()
            with reporter.task('Check pair and correlator filters',total=2,unit='filters') as task:
                await browser.evaluate("(()=>{const p=document.getElementById('pair');p.value='N3_k4';p.dispatchEvent(new Event('change'));return true})()",session)
                state=await browser.evaluate("({groups:[...document.querySelectorAll('.pair-group')].filter(x=>!x.hidden).length,visible:[...document.querySelectorAll('.pair-group article')].filter(x=>!x.hidden).map(x=>x.id)})",session)
                assert state['groups']==1 and state['visible'] and all(x.startswith('N3_k4_') for x in state['visible']);result['pair_filter']=state;task.advance()
                await browser.evaluate("(()=>{const f=document.getElementById('family');f.value='TJJ';f.dispatchEvent(new Event('change'));document.querySelector('.pair-group:not([hidden])').scrollIntoView();return true})()",session)
                state=await browser.evaluate("({visible:[...document.querySelectorAll('.pair-group article')].filter(x=>!x.hidden).map(x=>({id:x.id,family:x.dataset.family}))})",session)
                assert len(state['visible'])==3 and all(x['family']=='TJJ' for x in state['visible']);result['correlator_filter']=state
                decoded=await browser.evaluate("Promise.all([...document.querySelectorAll('.pair-group:not([hidden]) article:not([hidden]) img')].map(async x=>{x.loading='eager';await x.decode();return x.naturalWidth>0&&x.naturalHeight>0}))",session,True)
                assert len(decoded)==3 and all(decoded),decoded
                result['filtered_preview_decode_count']=len(decoded)
                shot=await browser.call('Page.captureScreenshot',{'format':'png','captureBeyondViewport':False},session);(args.output/'gallery_filtered.png').write_bytes(base64.b64decode(shot['data']));result['screenshots'].append('gallery_filtered.png');task.advance()
            with reporter.task('Check non-Cartan maps and direct links',total=3,unit='checks') as task:
                await browser.evaluate("(()=>{const b=document.getElementById('show-noncartan');if(!b)throw Error('Missing non-Cartan button');b.click();return true})()",session)
                state=await browser.evaluate("({selection:document.getElementById('content').value,groups:[...document.querySelectorAll('.pair-group')].filter(x=>!x.hidden).map(x=>({id:x.id,open:x.open})),visible:[...document.querySelectorAll('.pair-group article')].filter(x=>!x.hidden).map(x=>({id:x.id,content:x.dataset.content,family:x.dataset.family}))})",session)
                assert state['selection']=='noncartan' and len(state['groups'])==14 and all(x['open'] for x in state['groups']),state
                assert len(state['visible'])==128 and all(x['content']=='noncartan' for x in state['visible']),state
                from collections import Counter
                import re
                components=Counter(re.fullmatch(r'N[0-9]+_k[0-9]+_(.+)_config[0-9]+',x['id']).group(1) for x in state['visible'])
                assert components=={'EF':28,'HEF':28,'EFEF':28,'root_cycle':16,'TEF':28},components
                cycle_pairs={re.match(r'N[0-9]+_k[0-9]+',x['id']).group(0) for x in state['visible'] if '_root_cycle_' in x['id']}
                assert len(cycle_pairs)==8 and all(int(x.split('_')[0][1:])>=3 for x in cycle_pairs),cycle_pairs
                result['noncartan_filter']={'map_count':len(state['visible']),'pair_count':len(state['groups']),'component_counts':dict(components),'root_cycle_pairs':sorted(cycle_pairs)};task.advance()
                await browser.evaluate("(()=>{const f=document.getElementById('family');f.value='JJJ';f.dispatchEvent(new Event('change'));document.querySelector('.pair-group:not([hidden])').scrollIntoView();return true})()",session)
                state=await browser.evaluate("({groups:[...document.querySelectorAll('.pair-group')].filter(x=>!x.hidden).length,visible:[...document.querySelectorAll('.pair-group article')].filter(x=>!x.hidden).map(x=>({id:x.id,content:x.dataset.content,family:x.dataset.family}))})",session)
                assert state['groups']==14 and len(state['visible'])==44 and all(x['family']=='JJJ' and x['content']=='noncartan' for x in state['visible']),state
                result['noncartan_JJJ_filter']={'map_count':len(state['visible']),'pair_count':state['groups']};task.advance()
                await browser.evaluate("(()=>{document.getElementById('pair').value='N2_k3';const f=document.getElementById('family');f.value='TT';f.dispatchEvent(new Event('change'));return true})()",session)
                assert await browser.evaluate("document.getElementById('N3_k4_root_cycle_config1').hidden",session)
                await browser.evaluate("(()=>{const a=document.querySelector('#non-cartan a[href=\"#N3_k4_root_cycle_config1\"]');if(!a)throw Error('Missing root-cycle sample link');a.click();return true})()",session)
                deadline=time.monotonic()+10
                while not await browser.evaluate("(()=>{const a=document.getElementById('N3_k4_root_cycle_config1');const g=a&&a.closest('.pair-group');return location.hash==='#N3_k4_root_cycle_config1'&&a&&!a.hidden&&g&&!g.hidden&&g.open})()",session):
                    if time.monotonic()>deadline:raise TimeoutError('Non-Cartan sample link did not reveal its destination')
                    await asyncio.sleep(.1)
                state=await browser.evaluate("(()=>{const a=document.getElementById('N3_k4_root_cycle_config1');const g=a.closest('.pair-group');return {hash:location.hash,id:a.id,content:a.dataset.content,family:a.dataset.family,pair_visible:!g.hidden,pair_open:g.open,target_visible:!a.hidden}})()",session)
                assert state['content']=='noncartan' and state['family']=='JJJ' and state['pair_visible'] and state['pair_open'] and state['target_visible'],state
                decoded=await browser.evaluate("(async()=>{const x=document.querySelector('#N3_k4_root_cycle_config1 img');x.loading='eager';await x.decode();return x.naturalWidth>0&&x.naturalHeight>0})()",session,True)
                assert decoded
                geometry=await browser.evaluate("(()=>{const a=document.getElementById('N3_k4_root_cycle_config1');const controls=document.getElementById('gallery-controls');return {target_top:a.getBoundingClientRect().top,controls_bottom:controls.getBoundingClientRect().bottom,scroll_margin:a.style.scrollMarginTop}})()",session)
                assert geometry['target_top']>=geometry['controls_bottom'],geometry
                result['noncartan_anchor_geometry']=geometry
                result['noncartan_root_cycle_anchor']=state
                shot=await browser.call('Page.captureScreenshot',{'format':'png','captureBeyondViewport':False},session);(args.output/'gallery_noncartan_root_cycle.png').write_bytes(base64.b64decode(shot['data']));result['screenshots'].append('gallery_noncartan_root_cycle.png');task.advance()
            try:await browser.call('Browser.close')
            except ConnectionClosed:pass
    finally:
        if process.poll() is None:
            process.terminate()
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:process.kill();process.wait(timeout=5)
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--gallery',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    with progress_run('WZW local gallery browser verification','CPU-only rendering, embedded previews, pair/correlator/non-Cartan filtering and direct links') as reporter:
        connected=reporter.wait_connected(timeout=10);result=asyncio.run(verify(args,reporter))
    result.update(connected=connected,flush=reporter.flush_ok);(args.output/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps({k:v for k,v in result.items() if k not in ['pair_filter','correlator_filter']}))


if __name__=='__main__':main()

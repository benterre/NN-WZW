"""Check the derivative gallery in a fresh, CPU-only local browser session."""
from __future__ import annotations
import argparse
import asyncio
import base64
from collections import Counter
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
import websockets
from websockets.exceptions import ConnectionClosed

HERE=Path(__file__).resolve().parent
ATLAS=HERE.parent
sys.path.insert(0,str(ATLAS.parents[3]))
from direct_wzw_progress import progress_run
spec=importlib.util.spec_from_file_location('original_atlas_browser',ATLAS/'browser_verify.py')
original=importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
Browser=original.Browser


async def verify(args,run):
    executable=Path('C:/Program Files/Google/Chrome/Application/chrome.exe')
    if not executable.exists():executable=Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')
    if not executable.exists():raise FileNotFoundError('No installed Chrome/Edge browser')
    profile=args.output/'isolated_browser_profile'
    profile.mkdir()
    startup=subprocess.STARTUPINFO()
    startup.dwFlags|=subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow=0
    process=subprocess.Popen([str(executable),'--headless=new','--disable-gpu','--use-angle=swiftshader',
        '--disable-background-networking','--disable-extensions','--disable-sync','--no-first-run',
        '--no-default-browser-check','--remote-debugging-address=127.0.0.1','--remote-debugging-port=0',
        '--user-data-dir='+str(profile.resolve()),'about:blank'],stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,startupinfo=startup)
    result={'browser':'installed Chrome/Edge, headless, GPU disabled, isolated new profile','screenshots':[]}
    try:
        active=profile/'DevToolsActivePort'
        deadline=time.monotonic()+30
        while not active.exists():
            if process.poll() is not None:raise RuntimeError('Headless browser exited before readiness')
            if time.monotonic()>deadline:raise TimeoutError('Headless browser did not become ready')
            await asyncio.sleep(.1)
        port,path=active.read_text().splitlines()[:2]
        async with websockets.connect('ws://127.0.0.1:'+port+path,max_size=None,open_timeout=10) as ws:
            browser=Browser(ws)
            target=await browser.call('Target.createTarget',{'url':'about:blank'})
            attached=await browser.call('Target.attachToTarget',{'targetId':target['targetId'],'flatten':True})
            session=attached['sessionId']
            await browser.call('Page.enable',session=session)
            await browser.call('Emulation.setDeviceMetricsOverride',{'width':1500,'height':1150,'deviceScaleFactor':1,'mobile':False},session)
            with run.task('Derivative page and embedded previews',total=2,unit='checks') as task:
                url=args.gallery.resolve().as_uri()
                navigation=await browser.call('Page.navigate',{'url':url},session)
                if navigation.get('errorText'):raise RuntimeError(navigation['errorText'])
                expression='document.readyState==="complete"&&location.href==='+json.dumps(url)+'&&document.querySelectorAll(".derivative-pair-group article").length==='+str(args.expected_maps)
                deadline=time.monotonic()+120
                while not await browser.evaluate(expression,session):
                    if time.monotonic()>deadline:raise TimeoutError('Derivative gallery load timed out')
                    await asyncio.sleep(.2)
                await browser.evaluate('document.fonts.ready.then(()=>true)',session,True)
                state=await browser.evaluate("({oldMaps:document.querySelectorAll('.pair-group article').length,oldNoncartan:document.querySelectorAll('.pair-group article[data-content=noncartan]').length,maps:document.querySelectorAll('.derivative-pair-group article').length,groups:document.querySelectorAll('.derivative-pair-group').length,featured:document.querySelectorAll('.derivative-showcase article').length,duplicateIds:(()=>{const ids=[...document.querySelectorAll('[id]')].map(x=>x.id);return ids.length-new Set(ids).size})()})",session)
                assert state['oldMaps']==797 and state['oldNoncartan']==128 and state['maps']==args.expected_maps and state['duplicateIds']==0,state
                if args.expected_maps==288:assert state['groups']==29 and state['featured']==6,state
                result['page']=state
                task.advance()
                decoded=await browser.evaluate("Promise.all([...document.querySelectorAll('#derivative-correlators img')].map(async x=>{x.loading='eager';await x.decode();return {width:x.naturalWidth,height:x.naturalHeight}}))",session,True)
                assert len(decoded)==args.expected_maps+state['featured'] and all(x['width']>0 and x['height']>0 for x in decoded),len(decoded)
                result['decoded_derivative_previews']=len(decoded)
                await browser.evaluate("document.getElementById('derivative-correlators').scrollIntoView()",session)
                shot=await browser.call('Page.captureScreenshot',{'format':'png','captureBeyondViewport':False},session)
                (args.output/'derivative_section.png').write_bytes(base64.b64decode(shot['data']))
                result['screenshots'].append('derivative_section.png')
                task.advance()
            with run.task('Derivative filters and direct links',total=3,unit='checks') as task:
                await browser.evaluate("(()=>{const x=document.getElementById('derivative-content');x.value='noncartan';x.dispatchEvent(new Event('change'));return true})()",session)
                state=await browser.evaluate("({groups:[...document.querySelectorAll('.derivative-pair-group')].filter(x=>!x.hidden).length,visible:[...document.querySelectorAll('.derivative-pair-group article')].filter(x=>!x.hidden).map(x=>({id:x.id,content:x.dataset.content,derivative:x.dataset.derivative}))})",session)
                assert all(x['content']=='noncartan' for x in state['visible']),state
                if args.expected_maps==288:assert len(state['visible'])==56 and state['groups']==14,state
                result['root_current_filter']={'map_count':len(state['visible']),'pair_count':state['groups']}
                task.advance()
                await browser.evaluate("(()=>{document.getElementById('derivative-content').value='stress';const p=document.getElementById('derivative-pair');p.value='N3_k4';p.dispatchEvent(new Event('change'));document.getElementById('derivative-controls').scrollIntoView();return true})()",session)
                state=await browser.evaluate("({visible:[...document.querySelectorAll('.derivative-pair-group article')].filter(x=>!x.hidden).map(x=>({id:x.id,content:x.dataset.content}))})",session)
                if args.expected_maps==288:assert len(state['visible'])==4 and all(x['content']=='stress' and x['id'].startswith('N3_k4_') for x in state['visible']),state
                result['pair_stress_filter']=state
                shot=await browser.call('Page.captureScreenshot',{'format':'png','captureBeyondViewport':False},session)
                (args.output/'derivative_stress_filter.png').write_bytes(base64.b64decode(shot['data']))
                result['screenshots'].append('derivative_stress_filter.png')
                task.advance()
                await browser.evaluate("(()=>{const a=document.querySelector('.derivative-showcase a[href^=\"#\"]');a.click();return a.hash})()",session)
                deadline=time.monotonic()+10
                while not await browser.evaluate("(()=>{const x=document.getElementById(location.hash.slice(1));return x&&x.matches('.derivative-pair-group article')&&!x.hidden&&!x.closest('details').hidden&&x.closest('details').open})()",session):
                    if time.monotonic()>deadline:raise TimeoutError('Derivative example did not reveal its map')
                    await asyncio.sleep(.1)
                state=await browser.evaluate("(()=>{const x=document.getElementById(location.hash.slice(1));const nav=document.getElementById('derivative-controls');return {id:x.id,open:x.closest('details').open,visible:!x.hidden,target_top:x.getBoundingClientRect().top,controls_bottom:nav.getBoundingClientRect().bottom}})()",session)
                assert state['open'] and state['visible'] and state['target_top']>=state['controls_bottom'],state
                result['example_anchor']=state
                task.advance()
            try:await browser.call('Browser.close')
            except ConnectionClosed:pass
    finally:
        if process.poll() is None:
            process.terminate()
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:process.kill();process.wait(timeout=5)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gallery',type=Path,default=ATLAS/'index.html')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--expected-maps',type=int,default=288,help='Use a smaller value only for an explicitly partial smoke gallery')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    with progress_run('WZW derivative browser checks','CPU-only embedded-preview, filter and direct-link validation') as run:
        connected=run.wait_connected(timeout=10)
        result=asyncio.run(verify(args,run))
    result.update(relay_connected=connected,relay_flush_ok=run.flush_ok)
    (args.output/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':
    main()

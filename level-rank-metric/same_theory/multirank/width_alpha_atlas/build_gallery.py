"""Build the directly viewable atlas gallery, coverage matrix and figure index."""
from __future__ import annotations
import argparse,base64,hashlib,html,io,json,sys
from PIL import Image
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parents[3]))
from direct_wzw_progress import progress_run

REPRESENTATIVES=[('JJ','N4_k2_EF_config1'),('JJJ','N3_k4_HEF_config1'),('JJJJ','N2_k5_EFEF_config1'),('connected JJJJ','N5_k2_connected_HHHH_7_config1'),('TT','N4_k3_TT_config1'),('TJJ','N2_k4_TEF_config1')]


def supporting_cards(root, release_base, byfile, run, gallery_bundle='gallery_and_reproduction.zip'):
    metadata=json.loads((root/'supporting/results.json').read_text(encoding='utf-8'))
    entries=[]
    for row in metadata['curves']:
        entries.append((row, 'Cross-pair alpha minima: '+row['family']+' ('+row['scope']+')',
                        'Restricted-grid alpha minima, separated by correlator family and physical-bank scope.'))
    for row in metadata['equal_features']:
        entries.append((row, row['pair']+' — equal total features',
                        row['scope']+'. Direct and parent widths use their actual pool counts. Deterministic bias, not timing or stochastic cost.'))
    assert len(entries)==42
    cards=[];records=[]
    with run.task('Supporting comparison previews',total=len(entries),unit='figures') as task:
        for row,title,description in entries:
            paths=['supporting/'+name for name in row['files']]
            png=next(name for name in paths if name.endswith('.png'))
            identifier='supporting-'+Path(png).stem
            webp=root/'gallery_previews'/(identifier+'.webp')
            with Image.open(root/png) as image:
                image=image.convert('RGB');image.thumbnail((1100,1100));image.save(webp,format='WEBP',quality=84,method=6)
            embedded='data:image/webp;base64,'+base64.b64encode(webp.read_bytes()).decode('ascii')
            links=[]
            for filename in paths:
                if not (root/filename).is_file():raise FileNotFoundError(filename)
                bundle=byfile.get(filename,gallery_bundle)
                links.append(f'<a href="{filename}" data-fallback="{release_base}/{bundle}">{Path(filename).suffix[1:].upper()}</a>')
            links.append(f'<a href="{release_base}/{gallery_bundle}">Gallery and reproduction ZIP</a>')
            cards.append(f'<article class="supporting-card" id="{identifier}"><h3>{html.escape(title)}</h3><p>{html.escape(description)}</p><img loading="lazy" src="{embedded}" alt="{html.escape(title)}"><div class="links">'+''.join(links)+'</div></article>')
            records.append({'id':identifier,'title':title,'files':paths,'preview':str(webp.relative_to(root)).replace('\\','/')})
            task.advance()
    return ''.join(cards),records


NONCARTAN_KEYS = frozenset({'EF', 'HEF', 'EFEF', 'root_cycle', 'TEF'})


def current_content(row):
    """Classify explicit current insertions; sector averages remain separate."""
    if row['kind'] != 'component':
        return 'summary'
    keys = set(row['keys'])
    if keys & NONCARTAN_KEYS:
        return 'noncartan'
    if keys == {'TT'}:
        return 'stress'
    return 'cartan'


def noncartan_section(rows):
    selected = [row for row in rows if current_content(row) == 'noncartan']
    pairs = sorted({(row['N'], row['k']) for row in selected})
    examples = [
        ('JJ', 'J[E01], J[E10]', 'N4_k2_EF_config1'),
        ('Mixed JJJ', 'J[H0], J[E01], J[E10]', 'N3_k4_HEF_config1'),
        ('Root-cycle JJJ', 'J[E01], J[E12], J[E20]', 'N3_k4_root_cycle_config1'),
        ('JJJJ (full moment)', 'J[E01], J[E10], J[E01], J[E10]', 'N2_k5_EFEF_config1'),
        ('TJJ', 'T, J[E01], J[E10]', 'N2_k4_TEF_config1'),
    ]
    available = {row['id'] for row in selected}
    assert all(identifier in available for _, _, identifier in examples)
    links = ''.join(f'<tr><td>{label}</td><td>{html.escape(operators)}</td><td><a href="#{identifier}">View matched 301 × 301 comparison</a></td></tr>' for label, operators, identifier in examples)
    section = f'''<section id="non-cartan"><h2>Beyond the Cartan subsector</h2><p><strong>{len(selected)} individual non-Cartan comparisons across {len(pairs)} ordered pairs</strong> are already evaluated at 301 × 301 points, with both position configurations. Each contains at least one off-diagonal matrix-unit current J[Eij], i ≠ j. H labels diagonal Cartan currents; mixed HEF therefore also lies outside the Cartan-only set. Root cycles require N ≥ 3.</p><button id="show-noncartan">Show all non-Cartan current correlators</button><table><thead><tr><th>Family</th><th>Insertions</th><th>Example</th></tr></thead><tbody>{links}</tbody></table><p>The 12 core pairs and two identity controls contain these root-current components. The 15 larger extensions remain Cartan-sector only. The existing connected-four-current maps also use Cartan insertions; EFEF above is the full fourth moment. Stress-only TT is listed separately from non-Cartan current insertions. No additional integrations are needed for these existing maps.</p></section>'''
    return section, {'map_count': len(selected), 'pair_count': len(pairs), 'pairs': pairs,
                     'component_keys': sorted(NONCARTAN_KEYS), 'map_ids': [r['id'] for r in selected]}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--atlas',type=Path,default=HERE);ap.add_argument('--release-base',required=True);ap.add_argument('--gallery-bundle',default='gallery_and_reproduction.zip');a=ap.parse_args();root=a.atlas.resolve()
    m=json.loads((root/'data/manifest.json').read_text(encoding='utf-8'));plots=json.loads((root/'rendered/plots.json').read_text(encoding='utf-8'));byplot={r['id']:r for r in plots['maps']};byid={r['id']:r for r in m['maps']}
    assert len(byplot)==len(byid)==797 and not plots['running']
    representatives=[]
    for family,identifier in REPRESENTATIVES:
        if identifier not in byid and family=='connected JJJJ':identifier=next(key for key in byid if key.startswith('N5_k2_connected_HHHH_') and key.endswith('_config1'))
        representatives.append({'family':family,'id':identifier})
    catalogues=[json.loads((root/'bundles'/('catalogue_'+kind+'.json')).read_text(encoding='utf-8')) for kind in ['figures','data']]
    archives=[r for c in catalogues for r in c['archives']];byfile={name:r['file'] for r in archives for name in r['contents']}
    coverage=[];cards=[];pairrows={};progress_result={}
    (root/'gallery_previews').mkdir(exist_ok=True)
    with progress_run('WZW atlas gallery','Embed previews and verify all supported map and archive links') as run:
        progress_result['connected']=run.wait_connected(timeout=10)
        with run.task('Gallery comparisons',total=len(m['maps']),unit='maps') as task:
            for row in m['maps']:
                identifier=row['id'];entry=byplot[identifier];pair=f"N{row['N']}_k{row['k']}";pairrows.setdefault(pair,[]).append(row)
                preview=root/'rendered'/entry['preview_file']
                if not preview.exists():preview=root/'rendered/figures'/(identifier+'_preview.png')
                webp=root/'gallery_previews'/(identifier+'.webp')
                with Image.open(preview) as im:im.convert('RGB').save(webp,format='WEBP',quality=82,method=6)
                image='data:image/webp;base64,'+base64.b64encode(webp.read_bytes()).decode('ascii')
                files={layout:{ext:'rendered/figures/'+filename for ext,filename in names.items()} for layout,names in entry['files'].items()}
                with np.load(root/'data'/row['data_file']) as d:
                    statuses={rep:{str(int(code)):int(np.sum(d['cell_status_'+rep]==code)) for code in range(4)} for rep in 'AB'}
                    minima={rep:{str(code):int(np.sum(d['minimum_status_'+rep]==code)) for code in np.unique(d['minimum_status_'+rep])} for rep in 'AB'}
                numerical='exact zero' if all(statuses[r]['1']==301**2 for r in 'AB') else ('failed cells' if any(statuses[r]['3'] for r in 'AB') else ('resolved with masked cells' if any(statuses[r]['2'] for r in 'AB') else 'resolved'))
                datum='data/'+row['data_file'];figure_archive=byfile[files['comparison']['png']];data_archive=byfile[datum]
                record=dict(row,current_content=current_content(row),Q=301,cells_per_panel=90601,numerical_status=numerical,status_counts=statuses,minima_status_counts=minima,images=files,preview=str(preview.relative_to(root)).replace('\\','/'),figure_bundle=figure_archive,data_bundle=data_archive)
                coverage.append(record)
                links=[]
                for layout,label in [('comparison','A/B'),('A','Direct square'),('B','Parent square'),('dominance','Bias dominance')]:
                    for ext in ['png','pdf']:links.append(f'<a href="{files[layout][ext]}" data-fallback="{a.release_base}/{byfile[files[layout][ext]]}">{label} {ext.upper()}</a>')
                links += [f'<a href="{a.release_base}/{figure_archive}">Figure ZIP</a>',f'<a href="{a.release_base}/{data_archive}">Numerical ZIP</a>']
                card=f'''<article id="{identifier}" data-pair="{pair}" data-family="{row['family']}" data-kind="{row['kind']}" data-content="{current_content(row)}"><h3>{html.escape(pair+' · '+row['component_label'])}</h3><p>{html.escape(row['scope']+' · '+row['config_label'])}<br>301 × 301 evaluated cells per panel · {html.escape(numerical)}</p><img loading="lazy" src="{image}" alt="{html.escape(row['component_label'])} — matched direct and parent finite-width bias"><div class="links">{' '.join(links)}</div><p class="metric">{html.escape(row['metric_label'])}</p></article>'''
                cards.append((identifier,card));task.advance()
        supporting_html,supporting_records=supporting_cards(root,a.release_base,byfile,run,a.gallery_bundle)
    progress_result['flush']=run.flush_ok
    cardmap=dict(cards);showcase=''.join(cardmap[r['id']].replace('id=\"'+r['id']+'\"','id=\"featured-'+r['id']+'\"',1) for r in representatives)
    noncartan_html,noncartan_records=noncartan_section(m['maps'])
    groups=[]
    for pair,rows in pairrows.items():
        scope=rows[0]['scope'];groups.append(f'<details class="pair-group"><summary>{pair} — {html.escape(scope)} ({len(rows)} comparisons)</summary><div class="grid">'+''.join(cardmap[r['id']] for r in rows)+'</div></details>')
    links=''.join(f'<li><a href="{a.release_base}/{r["file"]}">{r["file"]}</a> ({r["bytes"]/1e6:.1f} MB)</li>' for r in archives)
    links='<li><a href="'+a.release_base+'/'+a.gallery_bundle+'">Gallery and reproduction ZIP (HTML, scripts, supporting figures)</a></li>'+links
    style='''body{font:16px/1.5 system-ui,sans-serif;color:#202c38;background:#f2f4f6;margin:0}main{max-width:1500px;margin:auto;padding:24px}h1{font-size:30px;line-height:1.2}h2{margin-top:36px}.intro{max-width:1100px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(600px,100%),1fr));gap:18px}article{background:white;padding:16px;border:1px solid #d4dde4;border-radius:8px}h3{font-size:16px;margin:0;overflow-wrap:anywhere}article p{font-size:13px;margin:8px 0}img{width:100%;height:auto;display:block}.links{display:flex;flex-wrap:wrap;gap:8px;font-size:12px}.links a{padding:4px 7px;background:#e8f0f8;color:#15446d;border-radius:4px;text-decoration:none}.metric{color:#526474}table{border-collapse:collapse;width:100%;max-width:1100px}th,td{text-align:left;padding:8px;border-bottom:1px solid #d4dde4}summary{cursor:pointer;padding:18px;background:#dfe8ee;margin-top:12px;font-weight:600}select,input,button{font:inherit;padding:7px;margin:4px}nav{position:sticky;top:0;background:#f2f4f6ee;padding:10px 0;z-index:2}.hidden{display:none}code{background:#e6eaf0;padding:2px 4px}.notice{border-left:4px solid #ce9144;padding:10px 18px;background:#fff7e9}a{color:#145585}'''
    script="const pair=document.getElementById('pair'),family=document.getElementById('family'),kind=document.getElementById('kind'),content=document.getElementById('content');function filter(){document.querySelectorAll('.pair-group article').forEach(x=>x.hidden=Boolean((pair.value&&x.dataset.pair!==pair.value)||(family.value&&x.dataset.family!==family.value)||(kind.value&&x.dataset.kind!==kind.value)||(content.value&&x.dataset.content!==content.value)));document.querySelectorAll('.pair-group').forEach(d=>{d.hidden=!Array.from(d.querySelectorAll('article')).some(a=>!a.hidden);if(pair.value||family.value||content.value)d.open=!d.hidden;});}for(const x of[pair,family,kind,content])x.onchange=filter;document.getElementById('expand').onclick=()=>document.querySelectorAll('.pair-group:not([hidden])').forEach(d=>d.open=true);document.getElementById('show-noncartan').onclick=()=>{pair.value='';family.value='';kind.value='component';content.value='noncartan';filter();document.getElementById('gallery-controls').scrollIntoView();};function revealHash(){const target=document.getElementById(decodeURIComponent(location.hash.slice(1)));if(target&&target.matches('.pair-group article')){pair.value=target.dataset.pair;family.value='';kind.value='';content.value='';filter();target.closest('details').open=true;target.style.scrollMarginTop=(document.getElementById('gallery-controls').offsetHeight+20)+'px';target.scrollIntoView();}}window.addEventListener('hashchange',revealHash);if(location.hash)revealHash();document.querySelectorAll('a[data-fallback]').forEach(a=>{a.addEventListener('click',async e=>{if(location.protocol==='http:'||location.protocol==='https:'){e.preventDefault();try{const r=await fetch(a.href,{method:'HEAD'});location.href=r.ok?a.href:a.dataset.fallback;}catch{location.href=a.dataset.fallback;}}});});"
    doc=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>WZW 301 × 301 width–alpha atlas</title><style>{style}</style><main><h1>WZW finite-width bias: 301 × 301 landscapes</h1><div class="intro"><p><strong>797 matched comparisons · 29 ordered pairs · 305 supported components per representation.</strong> Every panel uses 301 independently evaluated alpha values on [-2,2] and exactly 301 distinct integer widths from 1 to 262,144, including all powers of two. Dense error arrays contain 90,601 evaluated cells; these are analytic finite-network expectations, not simulated networks or image interpolation.</p><p>Direct SU(N)<sub>k</sub> is compared with its physical sector in SU(Nk)<sub>1</sub>/SU(k)<sub>N</sub>. The baseline coset stress is retained. Each reference is its own Gaussian-elementary expectation at the same finite annulus: pIR=.03, pUV=24, momentum damping=.3, p0=1. Distinct elementary pools are independent.</p><p>Component maps use complete complex magnitudes and fixed engineering/generator scales. Sector maps retain realified RMS factors. Aggregate maps weight included sectors equally. White cells are exact recipe zeros; grey cells are below numerical resolution. Alpha minima are restricted-grid results. The yellow boundary marks the disconnected 5%-plus-numerical-floor region. No sampling error or speedup is encoded.</p><p class="notice">This HTML embeds every preview and works offline by itself. Full-resolution PNG/PDF links work after extracting the corresponding figure ZIPs beside this file. All archive parts are independent ZIPs; keep their relative paths. Numerical ZIPs contain coefficients, 301×301 errors, floors and minima. Figure ZIPs also contain the saved dominance arrays. Private repository downloads require your GitHub sign-in.</p><p><a href="README.md">Scientific interpretation and reproduction</a> · <a href="coverage.json">Full coverage matrix</a> · <a href="COVERAGE.md">Coverage summary</a></p></div>{noncartan_html}<h2>Six representative comparisons</h2><div class="grid">{showcase}</div><h2>Complete gallery</h2><nav id="gallery-controls"><label for="pair">Pair</label><select id="pair"><option value="">All pairs</option>{''.join(f'<option>{p}</option>' for p in pairrows)}</select><label for="family">Correlator</label><select id="family"><option value="">All correlators</option>{''.join(f'<option>{f}</option>' for f in sorted(set(r['family'] for r in m['maps'])))}</select><label for="kind">Map type</label><select id="kind"><option value="">All map types</option><option>component</option><option>sector</option><option>aggregate</option></select><label for="content">Current insertions</label><select id="content"><option value="">All insertions</option><option value="noncartan">Non-Cartan currents</option><option value="cartan">Cartan currents (may include T)</option><option value="stress">Stress only</option><option value="summary">Sector / aggregate summaries</option></select><button id="expand">Expand matching pairs</button></nav>{''.join(groups)}<h2>Cross-pair minima and equal-total-feature comparisons</h2><p>These 42 supporting figures retain the distinction between current/stress banks and Cartan-only extensions. Feature budgets use the actual independent pool counts.</p><div class="grid supporting-gallery">{supporting_html}</div><h2>Downloads</h2><ul>{links}</ul></main><script>{script}</script></html>'''
    (root/'index.html').write_text(doc,encoding='utf-8')
    (root/'coverage.json').write_text(json.dumps({'Q':301,'law':m['law'],'positions':m['positions'],'maps':coverage,'representatives':representatives,'supporting':supporting_records,'archives':archives,'gallery_reproduction_bundle':a.gallery_bundle,'noncartan':noncartan_records,'progress':progress_result},indent=2)+'\n',encoding='utf-8')
    lines=['# Coverage of the width/alpha atlas','','All displayed arrays are 301×301. Component rows have separate configuration 1 and 2 maps; sector/aggregate rows average both positions using the fixed metric. Every image filename and numerical status is in [coverage.json](coverage.json).','','| Pair | Scope | Components per representation | Component-position comparisons | Sector/aggregate comparisons | JJ | JJJ | JJJJ | Connected JJJJ | TJ | TT | TJJ |','|---|---|---:|---:|---:|---|---|---|---|---|---|---|']
    for pair,rows in pairrows.items():
        cs=[r for r in rows if r['kind']=='component'];sectors={r['family']:r for r in rows if r['kind']=='sector'};cells=[]
        for family in ['JJ','JJJ','JJJJ','connected_JJJJ','TJ','TT','TJJ']:
            if family not in sectors:cells.append('Unavailable')
            else:
                identifier=sectors[family]['id'];status=next(r['numerical_status'] for r in coverage if r['id']==identifier);cells.append(f'[{status}](index.html#{identifier})')
        lines.append('| '+pair+' | '+rows[0]['scope']+' | '+str(len(cs)//2)+' | '+str(len(cs))+' | '+str(len(rows)-len(cs))+' | '+' | '.join(cells)+' |')
    (root/'COVERAGE.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'gallery_bytes':(root/'index.html').stat().st_size,'maps':len(coverage),'embedded_previews':len(cards)+6+len(supporting_records),'supporting_figures':len(supporting_records),'connected':progress_result['connected'],'flush':progress_result['flush']}))


if __name__=='__main__':main()

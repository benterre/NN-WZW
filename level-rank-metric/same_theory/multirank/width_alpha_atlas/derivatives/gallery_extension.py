"""Add independently evaluated current/stress derivative maps to the existing atlas.

The original gallery is retained byte for byte outside two marked additions.
Run after rendering and packaging. The output defaults to the same index.html.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ATLAS = HERE.parent
sys.path.insert(0, str(ATLAS.parents[3]))
from direct_wzw_progress import progress_run

START = '<!-- BEGIN WZW DERIVATIVE GALLERY -->'
END = '<!-- END WZW DERIVATIVE GALLERY -->'
NAV_START = '<!-- BEGIN WZW DERIVATIVE NAV -->'
NAV_END = '<!-- END WZW DERIVATIVE NAV -->'
LABELS = {
    'dJH_dJH': 'First derivatives of Cartan currents',
    'd2JH_d2JH': 'Second derivatives of Cartan currents',
    'dT_dT': 'First derivatives of the stress tensor',
    'd2T_d2T': 'Second derivatives of the stress tensor',
    'dJE_dJF': 'First derivatives of root currents',
    'd2JE_d2JF': 'Second derivatives of root currents',
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def remove_marked(text, start, end):
    if text.count(start) != text.count(end) or text.count(start) > 1:
        raise ValueError('Duplicate or incomplete derivative gallery markers')
    if start not in text:
        return text
    a, b = text.index(start), text.index(end) + len(end)
    return text[:a] + text[b:]


def base_gallery(text):
    return remove_marked(remove_marked(text, START, END), NAV_START, NAV_END)


def inject(text, block, count, pairs):
    text = base_gallery(text)
    anchor = '<h2>Complete gallery</h2>'
    if text.count(anchor) != 1:
        raise ValueError('Expected exactly one original complete-gallery heading')
    text = text.replace(anchor, START + block + END + anchor, 1)
    nav = (NAV_START + '<p class="notice"><strong>New derivative correlators:</strong> '
           f'{count} matched comparisons across {pairs} pairs, each evaluated on a 301 × 301 grid. '
           '<a href="#derivative-correlators">View derivatives of J and T</a>.</p>' + NAV_END)
    anchor = '<section id="non-cartan">'
    if text.count(anchor) != 1:
        raise ValueError('Expected the existing non-Cartan section')
    return text.replace(anchor, nav + anchor, 1)


def current_content(row):
    key = row['keys'][0]
    if key in ('dT_dT', 'd2T_d2T'):
        return 'stress'
    if key in ('dJE_dJF', 'd2JE_d2JF'):
        return 'noncartan'
    return 'cartan'


def pair_key(row):
    return f"N{row['N']}_k{row['k']}"


def derivative_key(row):
    key = row['keys'][0]
    if key not in LABELS:
        raise ValueError('Unrecognized derivative correlator: ' + key)
    return key


def archive_mapping(paths):
    result, archives = {}, []
    for path in paths:
        catalogue = json.loads(path.read_text(encoding='utf-8'))
        for row in catalogue['archives']:
            archives.append(row)
            for filename in row['contents']:
                normalized = filename.replace('\\', '/')
                # Catalogues may be relative to the atlas or derivative directory.
                if not normalized.startswith('derivatives/'):
                    normalized = 'derivatives/' + normalized
                result[normalized] = row['file']
    return result, archives


def file_links(entry, row, atlas, byfile, release_base, unbundled, derivative_prefix="derivatives"):
    links, outputs = [], {}
    for layout, label in [('comparison', 'A/B'), ('A', 'Direct square'),
                          ('B', 'Parent square'), ('dominance', 'Bias dominance')]:
        outputs[layout] = {}
        for ext in ('png', 'pdf'):
            name = derivative_prefix + '/rendered/figures/' + entry['files'][layout][ext]
            if not (atlas / name).is_file():
                raise FileNotFoundError(name)
            outputs[layout][ext] = name
            bundle = byfile.get(name)
            if bundle is None and not unbundled:
                raise ValueError('Figure is missing from the derivative archive catalogues: ' + name)
            fallback = '' if bundle is None else f' data-fallback="{html.escape(release_base + "/" + bundle, quote=True)}"'
            links.append(f'<a href="{name}"{fallback}>{label} {ext.upper()}</a>')
    data_file = derivative_prefix + '/data/' + row['data_file'].replace('\\', '/')
    data_bundle = byfile.get(data_file)
    data_fallback = '' if data_bundle is None else f' data-fallback="{html.escape(release_base + "/" + data_bundle, quote=True)}"'
    links.append(f'<a href="{data_file}"{data_fallback}>Evaluated numerical array</a>')
    if not (atlas / data_file).is_file():
        raise FileNotFoundError(data_file)
    for label, name in [('Figure ZIP', outputs['comparison']['png']), ('Numerical ZIP', data_file)]:
        bundle = byfile.get(name)
        if bundle is None and not unbundled:
            raise ValueError('File is missing from archive catalogues: ' + name)
        if bundle:
            links.append(f'<a href="{html.escape(release_base + "/" + bundle, quote=True)}">{label}</a>')
    return ' '.join(links), outputs, data_file


SCRIPT = r'''<script>(()=>{
const section=document.getElementById('derivative-correlators');
const pair=document.getElementById('derivative-pair'),family=document.getElementById('derivative-family'),content=document.getElementById('derivative-content');
function filter(){
section.querySelectorAll('.derivative-pair-group article').forEach(x=>x.hidden=Boolean((pair.value&&x.dataset.pair!==pair.value)||(family.value&&x.dataset.derivative!==family.value)||(content.value&&x.dataset.content!==content.value)));
section.querySelectorAll('.derivative-pair-group').forEach(g=>{g.hidden=![...g.querySelectorAll('article')].some(x=>!x.hidden);if(pair.value||family.value||content.value)g.open=!g.hidden;});
const visible=[...section.querySelectorAll('.derivative-pair-group article')].filter(x=>!x.hidden).length;
document.getElementById('derivative-count').textContent=visible+' matching derivative comparisons';
}
for(const x of[pair,family,content])x.addEventListener('change',filter);
document.getElementById('derivative-expand').onclick=()=>section.querySelectorAll('.derivative-pair-group:not([hidden])').forEach(g=>g.open=true);
document.getElementById('derivative-reset').onclick=()=>{pair.value='';family.value='';content.value='';filter();};
function reveal(){const target=document.getElementById(decodeURIComponent(location.hash.slice(1)));if(target&&target.matches('.derivative-pair-group article')){pair.value=target.dataset.pair;family.value='';content.value='';filter();target.closest('details').open=true;target.style.scrollMarginTop=(document.getElementById('derivative-controls').offsetHeight+24)+'px';target.scrollIntoView();}}
window.addEventListener('hashchange',reveal);filter();if(location.hash)reveal();
})();</script>'''


def build(args, run):
    atlas = args.atlas.resolve()
    derivative = (args.derivatives or atlas / 'derivatives').resolve()
    derivative_prefix = derivative.relative_to(atlas).as_posix()
    manifest_path = derivative / 'data/manifest.json'
    plots_path = derivative / 'rendered/plots.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    plots = json.loads(plots_path.read_text(encoding='utf-8'))
    rows = manifest['maps']
    if args.ids:
        selected = set(args.ids)
        rows = [row for row in rows if row['id'] in selected]
        if {row['id'] for row in rows} != selected:
            raise ValueError('Some selected derivative IDs are not in the manifest')
    if not args.allow_partial:
        assert not args.ids and not plots['running'] and len(rows) == 288
        assert len({pair_key(row) for row in rows}) == 29
    assert manifest['Q'] == plots['Q'] == 301
    assert plots['protocol']['manifest_sha256'] == sha256(manifest_path)
    render_by_id = {row['id']: row for row in plots['maps']}
    byfile, archives = archive_mapping(args.catalogue)
    pairs = {}
    for row in rows:
        pairs.setdefault(pair_key(row), []).append(row)
    cards, records = {}, []
    previews = derivative / 'gallery_previews'
    previews.mkdir(exist_ok=True)
    with run.task('Derivative gallery previews and links', total=len(rows) or None, unit='maps') as task:
        for row in rows:
            identifier = row['id']
            key = derivative_key(row)
            entry = render_by_id[identifier]
            assert entry['shape_A'] == entry['shape_B'] == [301, 301]
            with np.load(derivative / 'data' / row['data_file']) as data:
                widths, alphas = data['widths'], data['alphas']
                assert len(np.unique(widths)) == len(np.unique(alphas)) == 301
                assert len(widths) == len(alphas) == 301
                assert data['error_A'].shape == data['error_B'].shape == (301, 301)
                assert widths[0] == 1 and widths[-1] >= 2**18
                assert np.all(widths > 0) and np.all(widths == np.floor(widths))
                assert set(2**np.arange(19)).issubset(set(widths)) and 0 in alphas
            for dimensions in entry['square_axes_pixels'].values():
                assert all(abs(w-h) < 1e-5*max(w,h) for w,h in dimensions)
            preview = derivative / 'rendered/figures' / entry['preview_file']
            webp = previews / (identifier + '.webp')
            with Image.open(preview) as image:
                image.convert('RGB').save(webp, format='WEBP', quality=82, method=6)
            encoded = 'data:image/webp;base64,' + base64.b64encode(webp.read_bytes()).decode('ascii')
            links, outputs, data_file = file_links(entry, row, atlas, byfile, args.release_base, args.allow_unbundled, derivative_prefix)
            label = row['component_label']
            pair = pair_key(row)
            card = (f'<article id="{identifier}" data-pair="{pair}" data-derivative="{key}" data-content="{current_content(row)}">'
                    f'<h3><a href="#{identifier}">{html.escape(pair + " · " + label)}</a></h3>'
                    f'<p>{html.escape(row["config_label"])} · 301 × 301 evaluated cells per panel<br>'
                    f'{html.escape(row["scope"])}</p>'
                    f'<img loading="lazy" src="{encoded}" alt="{html.escape(label, quote=True)} — direct and parent derivative bias">'
                    f'<div class="links">{links}</div><p class="metric">{html.escape(row["metric_label"])}</p></article>')
            cards[identifier] = card
            records.append(dict(row, images=outputs, data=data_file, current_content=current_content(row),
                                grid={'Q':301, 'shape_A':[301,301], 'shape_B':[301,301],
                                      'unique_widths':301, 'unique_alphas':301},
                                preview_sha256=sha256(webp)))
            task.advance()
    requested_examples = [('N3_k4','dJH_dJH'), ('N2_k5','d2JH_d2JH'),
                          ('N4_k2','dJE_dJF'), ('N3_k4','d2JE_d2JF'),
                          ('N4_k3','dT_dT'), ('N3_k8','d2T_d2T')]
    examples = []
    for pair, key in requested_examples:
        candidate = next((row['id'] for row in rows if pair_key(row)==pair and derivative_key(row)==key and row.get('configs')==[0]), None)
        if candidate:
            examples.append(candidate)
    if not examples and rows:
        examples = [row['id'] for row in rows[:min(6,len(rows))]]
    showcase = ''.join(cards[identifier].replace('id="'+identifier+'"', 'id="derivative-featured-'+identifier+'"', 1) for identifier in examples)
    groups = []
    for pair, maps in pairs.items():
        groups.append(f'<details class="derivative-pair-group"><summary>{pair} — {len(maps)} derivative comparisons</summary><div class="grid">'
                      + ''.join(cards[row['id']] for row in maps) + '</div></details>')
    options = ''.join(f'<option value="{key}">{html.escape(LABELS[key])}</option>' for key in LABELS if any(derivative_key(row)==key for row in rows))
    coverage = Counter(current_content(row) for row in rows)
    smoke_notice = '<p class="notice">Software smoke only: this separate file contains a partial derivative selection. The production coverage description below refers to the intended complete bank.</p>' if args.allow_partial or args.allow_unbundled else ''
    block = f'''<section id="derivative-correlators"><h2>Derivatives of currents and stress tensors</h2>{smoke_notice}
<p><strong>{len(rows)} new matched comparisons across {len(pairs)} ordered pairs.</strong> First and second derivatives are applied to both insertions of two-point correlators. Cartan-current and stress-tensor derivatives are included for every pair. Root-current derivatives are included for the 14 pairs whose original bank contains the off-diagonal EF component.</p>
<p>Every panel contains 301 independently evaluated alpha values and 301 distinct integer widths from 1 to 262,144: <strong>90,601 evaluated combinations per panel</strong>. These maps use the complete differentiated finite-width polynomial, with the same finite-annulus law and each representation's own Gaussian-elementary reference. Differentiation, fixed normalization, numerical integration checks and limitations are specified in the <a href="derivatives/README.md">derivative report</a>. They do not estimate sampling cost or continuum error.</p>
<p><a href="derivatives/gallery_coverage.json">Derivative coverage and numerical files</a> · <a href="{html.escape(args.release_base + "/gallery_and_reproduction_derivatives.zip", quote=True)}">Combined gallery and reproduction ZIP</a> · <a href="#derivative-controls">Browse all derivative correlators</a></p>
<div class="grid derivative-showcase">{showcase}</div>
<nav id="derivative-controls"><label for="derivative-pair">Derivative pair</label><select id="derivative-pair"><option value="">All pairs</option>{''.join(f'<option>{pair}</option>' for pair in pairs)}</select>
<label for="derivative-family">Derivative correlator</label><select id="derivative-family"><option value="">All derivative correlators</option>{options}</select>
<label for="derivative-content">Insertions</label><select id="derivative-content"><option value="">All insertions</option><option value="cartan">Cartan currents</option><option value="noncartan">Root currents</option><option value="stress">Stress tensor</option></select>
<button id="derivative-expand">Expand matching pairs</button><button id="derivative-reset">Reset derivative filters</button><span id="derivative-count"></span></nav>
{''.join(groups)}</section>{SCRIPT}'''
    original = args.source.read_bytes().decode('utf-8')
    original_base = base_gallery(original)
    result = inject(original, block, len(rows), len(pairs))
    assert base_gallery(result) == original_base
    if result.count('class="pair-group"') != 29:
        raise ValueError('Original pair groups were not preserved')
    args.output.write_bytes(result.encode('utf-8'))
    record = {'Q':301, 'map_count':len(rows), 'pair_count':len(pairs), 'maps':records,
              'current_content_counts':dict(coverage), 'representatives':examples,
              'archives':archives, 'base_gallery_sha256':hashlib.sha256(original_base.encode('utf-8')).hexdigest(),
              'gallery_sha256':sha256(args.output), 'gallery_bytes':args.output.stat().st_size,
              'manifest_sha256':sha256(manifest_path), 'plots_sha256':sha256(plots_path),
              'partial_smoke':bool(args.allow_partial), 'unbundled_smoke':bool(args.allow_unbundled),
              'old_gallery_preserved_outside_markers':True,
              'combined_gallery_bundle':'gallery_and_reproduction_derivatives.zip',
              'gallery_extension_source_sha256':sha256(Path(__file__))}
    args.record.write_text(json.dumps(record, indent=2)+'\n', encoding='utf-8')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--atlas', type=Path, default=ATLAS)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--derivatives', type=Path, help='Alternative derivative directory for a labelled pilot smoke')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--record', type=Path)
    parser.add_argument('--release-base', default='https://github.com/benterre/NN-WZW/releases/download/width-alpha-atlas-301-2026-09-22')
    parser.add_argument('--catalogue', type=Path, action='append', default=[])
    parser.add_argument('--ids', nargs='+')
    parser.add_argument('--allow-partial', action='store_true', help='Explicitly labelled smoke gallery only')
    parser.add_argument('--allow-unbundled', action='store_true', help='Explicitly labelled smoke gallery only')
    args = parser.parse_args()
    args.source = args.source or args.atlas/'index.html'
    args.output = args.output or args.atlas/'index.html'
    args.record = args.record or args.atlas/'derivatives/gallery_coverage.json'
    if (args.allow_partial or args.allow_unbundled) and args.output.resolve() == (args.atlas/'index.html').resolve():
        raise ValueError('Partial or unbundled runs must use a separate --output smoke file')
    start = time.perf_counter()
    with progress_run('WZW derivative gallery', 'Add evaluated current and stress derivative landscapes while retaining the original atlas') as run:
        connected = run.wait_connected(timeout=10)
        result = build(args, run)
    result.update(relay_connected=connected, relay_flush_ok=run.flush_ok, elapsed_seconds=time.perf_counter()-start)
    args.record.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({key:result[key] for key in ['map_count','pair_count','gallery_bytes','old_gallery_preserved_outside_markers','relay_connected','relay_flush_ok','elapsed_seconds']}))


if __name__ == '__main__':
    main()

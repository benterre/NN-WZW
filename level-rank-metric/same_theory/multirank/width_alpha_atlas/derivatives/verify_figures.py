"""Independently check derivative figure files, square axes, arrays and gallery links."""
from __future__ import annotations
import argparse
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote,urlsplit
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
ATLAS=HERE.parent
sys.path.insert(0,str(ATLAS.parents[3]))
from direct_wzw_progress import progress_run


def sha256(path):return hashlib.sha256(path.read_bytes()).hexdigest()


class Gallery(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links=[]
        self.ids=[]
        self.derivative_ids=[]
    def handle_starttag(self,tag,attrs):
        data=dict(attrs)
        if 'id' in data:self.ids.append(data['id'])
        if tag=='article' and 'data-derivative' in data and not data.get('id','').startswith('derivative-featured-'):
            self.derivative_ids.append(data['id'])
        for key in ['href','src']:
            if key in data:self.links.append(data[key])


def verify(args,run):
    derivative=args.derivatives or args.atlas/'derivatives'
    plots_path=derivative/'rendered/plots.json'
    manifest_path=derivative/'data/manifest.json'
    plots=json.loads(plots_path.read_text(encoding='utf-8'))
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    assert plots['Q']==manifest['Q']==301
    assert plots['protocol']['manifest_sha256']==sha256(manifest_path)
    if not args.limit:
        assert not plots['running'] and len(plots['maps'])==len(manifest['maps'])==288
    specifications={row['id']:row for row in manifest['maps']}
    selected=plots['maps'][:args.limit] if args.limit else plots['maps']
    files=set()
    checked=[]
    with run.task('Derivative files and saved plot arrays',total=len(selected) or None,unit='maps') as task:
        for entry in selected:
            identifier=entry['id']
            spec=specifications[identifier]
            assert entry['limits']==plots['family_limits'][entry['scale_group']]
            assert entry['shape_A']==entry['shape_B']==[301,301]
            assert set(entry['files'])=={'comparison','A','B','dominance'}
            for layout,names in entry['files'].items():
                for ext,name in names.items():
                    assert ext in ['png','pdf'] and name==identifier+'_'+layout+'.'+ext and name not in files
                    files.add(name)
                    path=derivative/'rendered/figures'/name
                    assert path.stat().st_size==entry['files_bytes'][layout][ext]
                    if ext=='png':
                        with Image.open(path) as image:
                            assert min(image.size)>=1500
                            image.verify()
                    else:
                        raw=path.read_bytes()
                        assert raw.startswith(b'%PDF-') and b'%%EOF' in raw[-40:]
                        for match in re.finditer(rb'/Subtype\s*/Image',raw):
                            header=raw[match.start():raw.find(b'stream',match.start())]
                            width=int(re.search(rb'/Width\s+(\d+)',header).group(1))
                            height=int(re.search(rb'/Height\s+(\d+)',header).group(1))
                            assert min(width,height)<=64,(name,'unexpected heatmap-sized raster')
                assert all(abs(w-h)<1e-5*max(w,h) for w,h in entry['square_axes_pixels'][layout])
            with Image.open(derivative/'rendered/figures'/entry['preview_file']) as image:
                assert max(image.size)<=1100
                image.verify()
            with np.load(derivative/'data'/spec['data_file']) as raw,np.load(derivative/'rendered'/entry['analysis_file']) as drawn:
                widths,alphas=raw['widths'],raw['alphas']
                assert len(widths)==len(alphas)==len(np.unique(widths))==len(np.unique(alphas))==301
                assert widths[0]==1 and widths[-1]>=2**18 and np.all(widths==np.floor(widths))
                assert 0 in alphas and set(2**np.arange(19)).issubset(set(widths))
                for rep in 'AB':
                    assert raw['error_'+rep].shape==(301,301)
                    for key in ['near_optimal','cell_status','alpha_star']:
                        assert np.array_equal(drawn[key+'_'+rep],raw[key+'_'+rep],equal_nan=True)
                    labels=np.array(['resolved','boundary','flat','unresolved','failed','exact_zero'])
                    assert np.array_equal(labels[drawn['status_'+rep]],raw['minimum_status_'+rep])
                a,b=raw['cell_status_A'],raw['cell_status_B']
                resolved=(a==0)&(b==0)
                expected=np.log10(raw['error_B'][resolved])-np.log10(raw['error_A'][resolved])
                assert np.array_equal(drawn['dominance'][resolved],expected)
                assert np.isnan(drawn['dominance'][~resolved]).all()
                assert np.all(drawn['dominance_status'][(a==1)&(b==1)]==1)
                assert np.all(drawn['dominance_status'][(a==2)|(b==2)]==4)
            checked.append(identifier)
            task.advance()
    links_checked=0
    if args.gallery:
        parser=Gallery()
        parser.feed(args.gallery.read_text(encoding='utf-8'))
        assert len(parser.ids)==len(set(parser.ids))
        if not args.limit:assert set(parser.derivative_ids)==set(specifications)
        for link in parser.links:
            parsed=urlsplit(link)
            if parsed.scheme or parsed.netloc:continue
            if parsed.path:
                path=args.gallery.parent/unquote(parsed.path)
                assert path.is_file(),str(path)
                links_checked+=1
            elif parsed.fragment:
                assert unquote(parsed.fragment) in parser.ids,link
    return {'maps_checked':len(checked),'figure_files_checked':len(files),'map_ids':checked,
            'gallery_links_checked':links_checked,'gallery_sha256':sha256(args.gallery) if args.gallery else None,
            'plots_sha256':sha256(plots_path),'manifest_sha256':sha256(manifest_path),'complete':not bool(args.limit)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--atlas',type=Path,default=ATLAS)
    parser.add_argument('--gallery',type=Path)
    parser.add_argument('--derivatives',type=Path,help='Alternative derivative directory for a pilot smoke')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--limit',type=int,help='Partial smoke only; omit for full verification')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    with progress_run('Derivative figure verification','Check vector/raster exports, saved arrays, square axes and every gallery link') as run:
        connected=run.wait_connected(timeout=10)
        result=verify(args,run)
    result.update(relay_connected=connected,relay_flush_ok=run.flush_ok)
    (args.output/'checks.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({key:value for key,value in result.items() if key!='map_ids'}))


if __name__=='__main__':main()

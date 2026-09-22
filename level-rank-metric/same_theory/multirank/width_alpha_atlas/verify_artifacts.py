"""Check every rendered file, plot mask, dominance array, and gallery link."""
import argparse
from html.parser import HTMLParser
import json
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np
from PIL import Image

from verify_atlas import sha256
from direct_wzw_progress import progress_run


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name in ('href', 'src'):
                self.links.append(value)


def checks(rendered, data_folder, gallery, run, limit=None):
    plots = json.loads((rendered/'plots.json').read_text(encoding='utf-8'))
    data = json.loads((data_folder/'manifest.json').read_text(encoding='utf-8'))
    if limit is None:
        assert plots['running'] is False
    assert plots['Q'] == data['Q'] == 301
    assert plots['protocol']['manifest_sha256'] == sha256(data_folder/'manifest.json')
    specs = {row['id']: row for row in data['maps']}
    assert len(specs) == len(data['maps']) == 797
    if limit is None:
        assert len(plots['maps']) == len(specs)
        assert {row['id'] for row in plots['maps']} == set(specs)
    else:
        assert limit > 0 and len(plots['maps']) >= limit
    selected = plots['maps'] if limit is None else plots['maps'][:limit]
    filenames, rows = set(), []
    with run.task('Every figure, mask and dominance array', total=len(selected), unit='maps') as task:
        for entry in selected:
            spec = specs[entry['id']]
            assert entry['limits'] == plots['family_limits'][entry['scale_group']]
            assert entry['shape_A'] == entry['shape_B'] == [301, 301]
            assert set(entry['files']) == {'A', 'B', 'comparison', 'dominance'}
            for layout, formats in entry['files'].items():
                assert set(formats) == {'png', 'pdf'}
                for extension, filename in formats.items():
                    assert filename == entry['id']+'_'+layout+'.'+extension
                    assert filename not in filenames
                    filenames.add(filename)
                    path = rendered/'figures'/filename
                    assert path.stat().st_size == entry['files_bytes'][layout][extension]
                    if extension == 'png':
                        with Image.open(path) as image:
                            assert min(image.size) >= 1500
                            image.verify()
                    else:
                        with path.open('rb') as stream:
                            assert stream.read(5) == b'%PDF-'
                            stream.seek(-40, 2)
                            assert b'%%EOF' in stream.read()
                        pdf = path.read_bytes()
                        for match in re.finditer(rb'/Subtype\s*/Image', pdf):
                            header = pdf[match.start():pdf.find(b'stream', match.start())]
                            w = int(re.search(rb'/Width\s+(\d+)', header).group(1))
                            h = int(re.search(rb'/Height\s+(\d+)', header).group(1))
                            assert min(w, h) <= 64, (filename, 'unexpected large raster image', w, h)
                for w, h in entry['square_axes_pixels'][layout]:
                    assert abs(w-h) <= 1e-5*max(w, h)
            preview = rendered/'figures'/entry['preview_file']
            with Image.open(preview) as image:
                assert max(image.size) <= 1100
                image.verify()
            with np.load(rendered/entry['analysis_file']) as plot, np.load(data_folder/spec['data_file']) as raw:
                for rep in ('A', 'B'):
                    assert np.array_equal(plot['near_optimal_'+rep], raw['near_optimal_'+rep])
                    assert np.array_equal(plot['cell_status_'+rep], raw['cell_status_'+rep])
                    assert np.array_equal(plot['alpha_star_'+rep], raw['alpha_star_'+rep], equal_nan=True)
                    labels = np.array(['resolved', 'boundary', 'flat', 'unresolved', 'failed', 'exact_zero'])
                    assert np.array_equal(labels[plot['status_'+rep]], raw['minimum_status_'+rep])
                a, b = raw['cell_status_A'], raw['cell_status_B']
                resolved = (a == 0) & (b == 0)
                ratio = plot['dominance']
                expected = np.log10(raw['error_B'][resolved])-np.log10(raw['error_A'][resolved])
                assert np.array_equal(ratio[resolved], expected)
                assert np.isnan(ratio[~resolved]).all()
                status = plot['dominance_status']
                assert np.all(status[(a == 1) & (b == 1)] == 1)
                assert np.all(status[(a == 2) | (b == 2)] == 4)
            rows.append({'id': entry['id'], 'files_checked': 8, 'preview_checked': True})
            task.advance()
    link_results = []
    if gallery:
        parser = Links()
        parser.feed(gallery.read_text(encoding='utf-8'))
        for link in parser.links:
            parsed = urlsplit(link)
            if parsed.scheme or parsed.netloc or not parsed.path:
                continue
            path = gallery.parent/unquote(parsed.path)
            assert path.exists(), str(path)
            link_results.append(link)
    return {'maps': rows, 'full_catalogue_verified': limit is None, 'figure_files_checked': len(filenames),
            'gallery_local_links_checked': len(link_results),
            'gallery_sha256': sha256(gallery) if gallery else None,
            'plots_manifest_sha256': sha256(rendered/'plots.json')}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rendered', required=True, type=Path)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--gallery', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--limit', type=int, help='Small smoke only; omits full-catalogue completion assertion')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with progress_run('Independent atlas figure verification', 'Complete file integrity, plot masks, shared scales, and gallery links') as run:
        connected = run.wait_connected(timeout=10)
        result = checks(args.rendered, args.data, args.gallery, run, args.limit)
    result.update(relay_connected=connected, relay_flush_ok=run.flush_ok)
    (args.output/'checks.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in result.items() if key != 'maps'}))


if __name__ == '__main__':
    main()

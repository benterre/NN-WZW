"""Read-only lineage checks against original records; no fits or field replay.

Usage: python verify_recorded_values.py --release-parent <directory containing
the original crown and finite-neural directories> --arxiv-zip <Nov16 source.zip>
Writes only this recovery directory. Does not import any campaign generator.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile
import zlib

import numpy as np

HERE = Path(__file__).resolve().parent
NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
COL = r"(0\s+0\.4470588\s+0\.6980392|0\.8352941\s+0\.3686275\s+0)"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read_json(p):
    return json.loads(p.read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--release-parent', required=True, type=Path)
    ap.add_argument('--arxiv-zip', required=True, type=Path)
    args = ap.parse_args()
    root = args.release_parent.resolve()
    crown = root/'section5_crown_20261104'
    old = root/'section5_finite_neural_20261104'
    g4 = read_json(crown/'continuum/GRADE4_RESULTS.json')
    nofit = read_json(crown/'learning/NO_REFIT_RESULTS.json')
    nofit4 = read_json(crown/'learning/GRADE4_NO_REFIT_RESULTS.json')
    pure = read_json(crown/'learning/pure/RESULTS.json')
    with zipfile.ZipFile(args.arxiv_zip) as archive:
        main_bytes = archive.read('main.tex')
        tex = main_bytes.decode()
        plot_bytes = {Path(n).name: archive.read(n) for n in archive.namelist()
                      if n.startswith('figures/sec5/rrms_') and n.endswith('.pdf')}
    tables = {}
    for label in ['lr_physical_precision', 'lr_no_refit', 'lr_pure_learning']:
        at = tex.index('\\label{tab:'+label+'}')
        start = tex.rfind('\\begin{table}', 0, at)
        end = tex.index('\\end{table}', at) + len('\\end{table}')
        tables[label] = tex[start:end]
    checks = []

    def check_row(label, row_prefix, recorded, digits):
        line = next(s.strip() for s in tables[label].splitlines()
                    if s.strip().startswith(row_prefix))
        published = [float(n) for n in re.findall(r'\d+\.\d+', line)]
        expected = [float(f'{100*v:.{digits}f}') for v in recorded]
        assert published == expected, (label, line, expected)
        checks.append(dict(label='tab:'+label, row=row_prefix,
                           printed_percent=published,
                           original_percent=[100*v for v in recorded]))

    for depth, word in [(2, 'two '), (3, 'three '), (4, 'four ')]:
        rows = [next(r for r in g4['rows'] if r['side'] == s and r['depth'] == depth)
                for s in ['su2_3', 'su3_2']]
        values = [r['total_RRMS'] for r in rows] + [r['max_node_relative'] for r in rows]
        check_row('lr_physical_precision', word, values, 3)
    for prefix, source, metric in [
        ('grade-three neural response', nofit['primary_summaries'], 'native_RRMS'),
        ('grade-three KZ reference', nofit['primary_summaries'], 'prediction_KZ_RRMS'),
        ('grade-four KZ reference', nofit4['summaries'], 'prediction_KZ_RRMS')]:
        values = [next(r for r in source if r['direction'] == d)[metric]
                  for d in ['A_to_B', 'B_to_A']]
        check_row('lr_no_refit', prefix, values, 3)
    for noise, prefix in [(0., 'no added noise'), (.01, '$1\\%$ measurement noise')]:
        values = [next(r for r in pure['summaries']
                       if r['direction'] == d and r['noise'] == noise)['native_RRMS']
                  for d in ['A_to_B', 'B_to_A']]
        check_row('lr_pure_learning', prefix, values, 2)

    # The Nov16 PDF exports have changed page crops/fonts, hence new hashes.
    # Compare line vertices to the unchanged original SVG in its own units,
    # allowing translation and the PDF/SVG reversal of the vertical axis.
    svg = ET.parse(crown/'figures/original_law_precision_and_transfer.svg').getroot()
    source_lines = []
    for e in svg.iter():
        style, d = e.get('style', ''), e.get('d', '')
        if not e.tag.endswith('path') or not any(c in style for c in ['#0072b2', '#d55e00']):
            continue
        if re.fullmatch(r'[ML\d.e+\-\s]+', d):
            xy = np.array([float(v) for v in re.findall(NUM, d)]).reshape(-1, 2)
            if len(xy) > 1:
                source_lines.append((style, xy))
    vector_checks = []
    for name, length, required in [('rrms_max_grade.pdf', 3, 2),
                                   ('rrms_vs_epsilon.pdf', 5, 8)]:
        streams = []
        for m in re.finditer(rb'stream\r?\n(.*?)\r?\nendstream', plot_bytes[name], re.S):
            try:
                streams.append(zlib.decompress(m.group(1)).decode('latin1'))
            except zlib.error:
                pass
        content = '\n'.join(streams)
        pattern = (r'/Cs1\s+CS\s+'+COL+r'\s+SC\s+q\s+[\d.e+\-\s]+cm\s+'
                   r'([\d.e+\-\sml]+)\s+S\s+Q')
        selected = [(i, color, xy) for i, (color, xy) in enumerate(source_lines)
                    if len(xy) == length and np.ptp(xy[:, 0]) > 100]
        matched = set()
        residuals = []
        for m in re.finditer(pattern, content):
            xy = np.array([float(v) for v in re.findall(NUM, m.group(2))]).reshape(-1, 2)
            if len(xy) != length or np.ptp(xy[:, 0]) < 100:
                continue
            xy = xy*np.array([1, -1])
            candidates = []
            for index, style, original in selected:
                if ('0.4470588' in m.group(1)) == ('#0072b2' in style):
                    error = float(abs((xy-xy[0])-(original-original[0])).max())
                    candidates.append((error, index))
            error, index = min(candidates)
            assert error < .00012, (name, error)
            matched.add(index)
            residuals.append(error)
        assert len(matched) == required, (name, matched)
        vector_checks.append(dict(asset=name, unique_original_data_lines=required,
                                  vertices_per_line=length,
                                  max_translation_invariant_coordinate_error=max(residuals),
                                  tolerance_source_figure_units=.00012))

    # Validate saved primary predictions and the exact scope of retained states.
    primary = list((crown/'learning').glob('PRIMARY_*.npz'))
    assert len(primary) == 10
    prediction_shapes = {}
    for p in primary:
        z = np.load(p)
        assert z['prediction'].shape == z['native_target'].shape == (201, 29, 2)
        prediction_shapes[p.name] = list(z['prediction'].shape)
    pure_data = list((crown/'learning/pure').glob('*/*/family*/data.npz'))
    pure_models = list((crown/'learning/pure').glob('*/*/family*/selected_models.npz'))
    assert len(pure_data) == len(pure_models) == 20
    assert all(np.load(p)['native_target'].shape == (201, 32) for p in pure_data)
    assert all(len(np.load(p).files) == 12 for p in pure_models)
    source_models = list((old/'ensemble_learning').glob('*/family*/source_model.pt'))
    assert len(source_models) == 10
    manifest_records = []
    for folder in [crown, old]:
        lines = (folder/'SHA256SUMS').read_text().splitlines()
        for line in lines:
            expected, relative = line.split('  ', 1)
            assert sha((folder/relative).read_bytes()) == expected, relative
        manifest_records.append(dict(directory=folder.name, files=len(lines),
                                     manifest_sha256=sha((folder/'SHA256SUMS').read_bytes())))
    provenance = read_json(crown/'figures/PLOT_PROVENANCE.json')
    for original, digest in provenance['source_sha256'].items():
        suffix = original.split('/section5_crown_20261104/', 1)[1]
        assert sha((crown/suffix).read_bytes()) == digest
    assert sha((crown/'figures/make_crown_figure.py').read_bytes()) == provenance['script_sha256']
    result = dict(status='PASS', scope='Recorded-source/printed-value/lineage checks only; no fitting, CAR, KZ, or neural-field recomputation',
                  manuscript_source_archive_sha256=sha(args.arxiv_zip.read_bytes()),
                  manuscript_main_tex_sha256=sha(main_bytes),
                  tables=checks, printed_numeric_entries=sum(len(r['printed_percent']) for r in checks),
                  original_plot_input_hashes_verified=True,
                  arxiv_plot_sha256={n: sha(b) for n, b in plot_bytes.items()},
                  plot_line_vertex_comparisons=vector_checks,
                  family_plot='All ten points and means were visually compared to the original panel C; original data provenance is NO_REFIT_RESULTS.json. No claim of bitwise PDF identity.',
                  primary_prediction_shapes=prediction_shapes,
                  original_source_pt_states=10, pure_selected_npz_files=20,
                  pure_neural_states=40, pure_test_shape=[201, 32],
                  manifests=manifest_records, new_fits=0, original_files_written=0)
    (HERE/'RECORDED_VALUE_VERIFICATION.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: result[k] for k in ['status', 'printed_numeric_entries', 'manifests', 'new_fits', 'original_files_written']}, indent=2))


if __name__ == '__main__':
    main()

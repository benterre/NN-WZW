"""Portable vector export of the frozen crown figure and its three axes.

Original scientific plotting code and JSON inputs are unchanged copies.
Only PDF font embedding and export bounding boxes are added here.
"""
from pathlib import Path
import hashlib
import importlib.util
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.figure

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT/'assets/sourcefiles/crown'
SOURCE = ROOT/'source/figures/crown'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    original = FROZEN/'figures/make_crown_figure.py'
    provenance = json.loads((FROZEN/'figures/PLOT_PROVENANCE.json').read_text())
    assert sha(original) == provenance['script_sha256']
    for path, expected in provenance['source_sha256'].items():
        parts = Path(path).parts
        i = parts.index('section5_crown_20261104')
        assert sha(FROZEN/Path(*parts[i+1:])) == expected
    spec = importlib.util.spec_from_file_location('_unchanged_crown_plot', original)
    plot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plot)
    plot.ROOT = ROOT/'recovery/crown_panel_export'
    plot.ROOT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    matplotlib.rcParams['pdf.fonttype'] = 42
    save = matplotlib.figure.Figure.savefig
    outputs = []
    def export(figure, filename, *args, **kwargs):
        if Path(filename).suffix == '.png':
            master = SOURCE/'original_law_precision_and_transfer.pdf'
            save(figure, master, *args, **kwargs)
            # The full-strip footer crosses panel bounding boxes; suppress it
            # only during individual-axis exports to avoid clipped fragments.
            # LaTeX assigns the integrated manuscript's subfigure labels.
            # Hide the old strip's internal a/b/c in these panel exports.
            layout_visibility = [(t, t.get_visible()) for t in figure.texts]
            layout_visibility += [(t, t.get_visible()) for ax in figure.axes
                                  for t in ax.texts if t.get_text() in ('a', 'b', 'c')]
            for text, _ in layout_visibility:
                text.set_visible(False)
            figure.canvas.draw()
            renderer = figure.canvas.get_renderer()
            outputs.append(master)
            for letter, ax in zip('ABC', figure.axes):
                # Keep the horizontal family gate from running through the
                # transparent original legend in the integrated C panel.
                legend = ax.get_legend() if letter == 'C' else None
                if legend is not None:
                    legend_state = (legend.get_frame_on(), legend.get_frame().get_alpha(),
                                    legend.get_frame().get_facecolor(), legend.get_frame().get_edgecolor())
                    legend.set_frame_on(True)
                    legend.get_frame().set_alpha(1.)
                    legend.get_frame().set_facecolor('white')
                    legend.get_frame().set_edgecolor('none')
                bbox = ax.get_tightbbox(renderer).transformed(
                    figure.dpi_scale_trans.inverted()).expanded(1.025, 1.04)
                path = SOURCE/f'crown_panel_{letter}.pdf'
                options = dict(kwargs, bbox_inches=bbox, pad_inches=.03)
                save(figure, path, *args, **options)
                outputs.append(path)
                if legend is not None:
                    visible, alpha, face, edge = legend_state
                    legend.set_frame_on(visible)
                    legend.get_frame().set_alpha(alpha)
                    legend.get_frame().set_facecolor(face)
                    legend.get_frame().set_edgecolor(edge)
            for text, visible in layout_visibility:
                text.set_visible(visible)
        return save(figure, filename, *args, **kwargs)
    matplotlib.figure.Figure.savefig = export
    try:
        plot.main()
    finally:
        matplotlib.figure.Figure.savefig = save
    record = {
        'status': 'PASS native Matplotlib vector panels from unchanged frozen inputs',
        'original_script_sha256': sha(original),
        'export_script_sha256': sha(Path(__file__)),
        'changes': 'PDF TrueType embedding, axis bounding boxes, suppressed full-strip footer and legacy a/b/c strip tags, opaque white legend background in panel C; no changed data, statistics, axes or titles. LaTeX supplies integrated subfigure labels.',
        'panels': [{'name': p.name, 'path': str(p.relative_to(ROOT)),
                    'sha256': sha(p)} for p in outputs],
        'input_hashes_verified': True,
    }
    (ROOT/'recovery/CROWN_PANELS_PROVENANCE.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()

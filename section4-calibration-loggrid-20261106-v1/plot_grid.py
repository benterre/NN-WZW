"""Plot only the newly fitted 255-width set, with the established styles."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'section4-local-calibration-20261023-v1'),str(ROOT)]
from render_figures import STYLE,COLORS,panel
from direct_wzw_progress import progress_run
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    rows=json.loads((HERE/'RESULTS.json').read_text());p=json.loads((HERE/'PROTOCOL.json').read_text())
    assert len(rows)==510 and len(p['widths'])==255 and not p['old_results_imported'] and not p['old_anchors_appended']
    spectrum=ROOT/'section4-local-calibration-20261023-v1/figures/response_spectrum.pdf'
    assert sha(spectrum)==p['response_spectrum_sha256']
    plt.rcParams.update(STYLE);series=[]
    with progress_run('Log-grid calibration ratios','255 newly evaluated widths, no old anchors',close_timeout=5) as run:
        connected=run.wait_connected(timeout=10)
        with run.task('Export logarithmic ratio panel',total=1,unit='panels') as task:
            fig,ax=panel();values=[]
            for n in ('W','C'):
                selected=sorted([r for r in rows if r['name']==n],key=lambda r:r['L'])
                x=[r['L'] for r in selected];assert x==p['widths']
                for label,style in [('F','-'),('V','--')]:
                    y=[r['metrics'][label]['ratio'] for r in selected];values+=y
                    ax.plot(x,y,color=COLORS[n],lw=.85,ls=style)
                    series.append(dict(name=n,set=label,evaluated_points=len(x)))
            ax.axhline(1,color='.45',ls=':',lw=.8)
            ax.set(xscale='log',xlim=(.75,1.4e6),ylim=(0,max(1.05,max(values)*1.12)),xlabel=r'$L$',ylabel='RMS after / before')
            ax.set_xticks([1,10,100,1000,10000,100000,1000000]);ax.yaxis.set_major_locator(MaxNLocator(5))
            assert not ax.get_title() and ax.get_legend() is None and not fig.texts
            out=HERE/'figures';out.mkdir(exist_ok=True)
            fig.savefig(out/'calibration_ratios.pdf');fig.savefig(out/'calibration_ratios.png',dpi=350)
            plt.close(fig);task.advance()
    result=dict(unique_widths=255,grid_sha256=p['width_grid_sha256'],results_sha256=sha(HERE/'RESULTS.json'),
        series=series,old_values_imported=False,old_anchors_appended=False,markers=False,
        log_horizontal_axis=True,linear_vertical_axis=True,reference_line=1,colors=COLORS,
        line_styles=dict(F='solid',V='dashed'),embedded_titles_legends_panel_letters=False,
        response_spectrum_sha256=sha(spectrum),response_spectrum_unchanged=sha(spectrum)==p['response_spectrum_sha256'],
        relay_connected=connected,relay_flush_ok=run.flush_ok)
    (HERE/'PLOT_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()

"""Update only the calibration-ratio panel; the L=256 response panel is untouched."""
from pathlib import Path
import hashlib
import json
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'section4-local-calibration-20261023-v1'),str(ROOT)]
from render_figures import STYLE,COLORS,MARKERS,panel
from direct_wzw_progress import progress_run
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    rows=json.loads((HERE/'COMBINED_SUMMARY.json').read_text())
    protocol=json.loads((HERE/'PROTOCOL.json').read_text())
    plot_protocol=json.loads((HERE/'PLOT_PROTOCOL.json').read_text())
    old=ROOT/'section4-local-calibration-20261023-v1/figures/response_spectrum.pdf'
    assert sha(old)==protocol['response_spectrum_sha256']
    plt.rcParams.update(STYLE)
    with progress_run('Calibration width-ratio figure','Axes-only panel with original presentation styles',close_timeout=5) as run:
        connected=run.wait_connected(timeout=10)
        with run.task('Export extended ratio panel',total=1,unit='panels') as task:
            fig,ax=panel();all_ratios=[]
            for n in ('W','C'):
                selected=sorted([r for r in rows if r['name']==n],key=lambda r:r['L'])
                assert [r['L'] for r in selected]==plot_protocol['widths']
                x=[r['L'] for r in selected]
                for label,style,fill in [('F','-',COLORS[n]),('V','--','white')]:
                    y=[r['metrics'][label]['ratio'] for r in selected];all_ratios+=y
                    ax.plot(x,y,color=COLORS[n],marker=MARKERS[n],markersize=4,lw=.85,ls=style,markerfacecolor=fill)
            ax.axhline(1,color='.45',ls=':',lw=.8)
            ax.set(xscale='log',xlim=(.75,1.4e6),ylim=(0,max(1.05,max(all_ratios)*1.12)),
                xlabel=r'$L$',ylabel='RMS after / before')
            ax.set_xticks(protocol['widths']);ax.yaxis.set_major_locator(MaxNLocator(5))
            assert ax.get_legend() is None and not ax.get_title() and not fig.texts
            out=HERE/'figures';out.mkdir(exist_ok=True)
            fig.savefig(out/'calibration_ratios.pdf');fig.savefig(out/'calibration_ratios.png',dpi=350);plt.close(fig);task.advance()
    assert sha(old)==protocol['response_spectrum_sha256']
    (HERE/'plot_verification.json').write_text(json.dumps(dict(response_spectrum_unchanged=True,
        response_spectrum_sha256=sha(old),logarithmic_horizontal_axis=True,plotted=['F','V'],
        colors=COLORS,markers=MARKERS,line_styles=dict(F='solid filled',V='dashed hollow',reference='dotted at one'),
        embedded_titles_legends_panel_labels=False,relay_connected=connected,relay_flush_ok=run.flush_ok),indent=2)+'\n')

if __name__=='__main__':main()

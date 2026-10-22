"""Render the two Gaussian mechanism panels from the compact audit summary."""
from pathlib import Path
import json
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from direct_wzw_progress import progress_run

STYLE={'font.family':'serif','font.serif':['DejaVu Serif'],'mathtext.fontset':'cm',
       'font.size':8,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,
       'axes.linewidth':.55,'pdf.fonttype':42,'ps.fonttype':42}
COLORS={'W':'#0072b2','C':'#d55e00','P':'#555555'}
MARKERS={'W':'o','C':'D','P':'s'}

def main():
    data=json.loads((HERE/'gaussian_summary.json').read_text())
    assert not data['smoke']
    regs=('exponential','smooth-ir','symmetric')
    out=HERE/'figures';out.mkdir(exist_ok=True)
    plt.rcParams.update(STYLE)
    with progress_run('Section 4 stress mechanism figure','Two Gaussian RMS panels',close_timeout=5) as run:
        with run.task('Export mechanism panels',total=2,unit='panels') as task:
            for kind,names,metric,ylabel in (
                ('absolute',('P','C'),'absolute_RMS',r'$A_X$'),
                ('relative',('W','P','C'),'relative_RMS',r'$E_X$')):
                fig,ax=plt.subplots(figsize=(2.8,1.9))
                fig.subplots_adjust(left=.20,right=.96,bottom=.24,top=.95)
                for name in names:
                    y=[data['regulators'][r]['statistics'][name*2][metric] for r in regs]
                    ax.plot(range(3),y,color=COLORS[name],marker=MARKERS[name],
                            markersize=4,lw=1.,ls='--' if name=='P' else '-')
                ax.set_xticks(range(3),[r'$R^1$',r'$R^2$',r'$R^3$'])
                ax.set(xlim=(-.25,2.25),ylim=(0,.85),ylabel=ylabel,xlabel='')
                ax.set_yticks([0,.2,.4,.6,.8]);ax.tick_params(length=2.5,width=.55,pad=2)
                ax.yaxis.labelpad=3
                ax.spines[['top','right']].set_visible(False)
                assert ax.get_legend() is None and not ax.get_title() and len(fig.axes)==1
                fig.savefig(out/f'gaussian_{kind}.pdf')
                fig.savefig(out/f'gaussian_{kind}.png',dpi=300)
                plt.close(fig);task.advance()
    print(json.dumps(dict(figures=str(out),relay_flush_ok=run.flush_ok)))

if __name__=='__main__':main()

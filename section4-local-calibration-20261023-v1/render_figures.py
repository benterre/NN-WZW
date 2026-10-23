"""Four axes-only panels from regenerated summaries and attributed timing medians."""
from pathlib import Path
import json
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent))
from direct_wzw_progress import progress_run
STYLE={'font.family':'serif','font.serif':['DejaVu Serif'],'mathtext.fontset':'cm',
       'font.size':8,'axes.labelsize':9,'xtick.labelsize':7.5,'ytick.labelsize':7.5,
       'axes.linewidth':.55,'pdf.fonttype':42,'ps.fonttype':42}
COLORS={'W':'#0072b2','C':'#d55e00'};MARKERS={'W':'o','C':'D'}

def panel():
    fig,ax=plt.subplots(figsize=(2.8,2.05));fig.subplots_adjust(left=.22,right=.96,bottom=.27,top=.95)
    ax.tick_params(length=2.5,width=.55,pad=2);ax.spines[['right','top']].set_visible(False)
    return fig,ax

def save(fig,ax,name):
    assert not ax.get_title() and ax.get_legend() is None and len(fig.axes)==1
    out=HERE/'figures';out.mkdir(exist_ok=True)
    fig.savefig(out/(name+'.pdf'));fig.savefig(out/(name+'.png'),dpi=350);plt.close(fig)

def main():
    response=json.loads((HERE/'response_summary.json').read_text());fits=json.loads((HERE/'calibration_summary.json').read_text())
    sampling=json.loads((HERE/'sampling_summary.json').read_text());timing=json.loads((HERE/'timing_reuse.json').read_text())
    plt.rcParams.update(STYLE)
    with progress_run('Section 4 geometry and estimator figures','Four compact axes-only panels',close_timeout=5) as run:
        with run.task('Export final panels',total=4,unit='panels') as task:
            fig,ax=panel();finite=next(r for r in response if r['case']=='finite')
            for n in ('W','C'):
                row=finite['models'][n];s=np.array(row['singular_values'])
                ax.plot(np.arange(1,len(s)+1),s,color=COLORS[n],marker=MARKERS[n],markersize=3,lw=.85)
                ax.axhline(row['rank_threshold'],color=COLORS[n],ls=':',lw=.8)
            ax.set(xlabel=r'$j$',ylabel=r'$s_j(A_X)$',yscale='log',xlim=(.5,20.5),ylim=(1e-6,2e5));ax.set_xticks([1,5,10,15,20])
            ax.set_yticks([1e-6,1e-3,1,1e3,1e5]);save(fig,ax,'response_spectrum');task.advance()
            fig,ax=panel()
            for n in ('W','C'):
                offset=-.08 if n=='W' else .08;x=np.array([0,1])+offset
                selected=[next(r for r in fits if r['name']==n and r['L']==L) for L in (256,4096)]
                ax.plot(x,[r['fit_ratio'] for r in selected],color=COLORS[n],marker=MARKERS[n],markersize=4,lw=.85)
                ax.plot(x,[r['validation_ratio'] for r in selected],color=COLORS[n],marker=MARKERS[n],markerfacecolor='white',markersize=4,lw=.85,ls='--')
            ax.axhline(1,color='.45',ls=':',lw=.8);ax.set(xlabel=r'$L$',ylabel='RMS after / before',xlim=(-.3,1.3),ylim=(.2,1.7))
            ax.set_xticks([0,1],['256','4096']);ax.set_yticks([.25,.5,1,1.5]);save(fig,ax,'calibration_ratios');task.advance()
            fig,ax=panel()
            for n in ('W','C'):
                rows=[next(r for r in sampling['estimators'] if r['name']==n and r['estimator']==e) for e in ('amplitude conditional','radius conditional','residual radial')]
                ax.plot(range(3),[r['integrated_RMS_SE'] for r in rows],color=COLORS[n],marker=MARKERS[n],markersize=4,lw=.85)
            ax.axhline(.03,color='.45',ls=':',lw=.8);ax.set(xlim=(-.2,2.2),ylim=(.002,30),yscale='log',ylabel='RMS SE')
            ax.set_xticks(range(3),['amplitude','radius','residual']);ax.set_yticks([.01,.1,1,10]);save(fig,ax,'estimator_SE');task.advance()
            fig,ax=panel();ax.bar(range(3),[r['reported_C_over_W'] for r in timing['workloads']],color='.45',width=.52)
            ax.axhline(1,color='.25',ls=':',lw=.8);ax.set(ylim=(.7,120),yscale='log',ylabel=r'$t_{\mathrm{C}}/t_{\mathrm{W}}$')
            ax.set_xticks(range(3),['cold\ntask','gain\nbanks','fixed\ncanonical']);ax.set_yticks([1,10,100]);save(fig,ax,'workload_ratios');task.advance()
    print(json.dumps(dict(panels=4,relay_flush_ok=run.flush_ok)))

if __name__=='__main__':main()

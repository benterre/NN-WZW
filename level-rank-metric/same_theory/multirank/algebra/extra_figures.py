"""Resource comparisons for explicitly labelled exact selected-sector tasks."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from atlas import HERE,progress_run

def main():
    analysis=HERE/'analysis';summary=json.loads((analysis/'summary.json').read_text(encoding='utf-8'))['pairs'];allocation=json.loads((HERE/'allocation_results/results.json').read_text(encoding='utf-8'))
    with progress_run('Multirank resource figures','Fixed physical scales; conditional and deterministic costs kept distinct') as run:
        connected=run.wait_connected(timeout=10)
        with run.task('Figures',total=3,unit='figures') as task:
            fig,axes=plt.subplots(3,4,figsize=(13,9),constrained_layout=True)
            for ax,r in zip(axes.flat,summary[2:14]):
                for rep,marker in [('A','o'),('B','s')]:
                    q=r[rep]['equal_feature_budget'];ax.loglog([x['used_features'] for x in q],[x['intensive_bias'] for x in q],marker+'-',label=rep)
                ax.set_title(f"SU({r['N']}) level {r['k']}");ax.set_xlabel('total elementary features');ax.set_ylabel('selected-bank width bias');ax.grid(alpha=.2)
            axes.flat[0].legend(title='A direct / B parent');fig.suptitle('Equal feature budget; each side selects alpha on the same declared grid\nDeterministic finite-width bias, without sampling uncertainty or runtime');fig.savefig(analysis/'equal_feature_core.png',dpi=160);plt.close(fig);task.advance()
            rows=[r for r in allocation['rows'] if r['alpha']==.48];fig,axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True);x=np.arange(29)
            for rep,marker in [('A','o'),('B','s')]:
                q=[r for r in rows if r['representation']==rep];axes[0].semilogy(x,[r['integer_MSE'] for r in q],marker+'-',label=rep);axes[1].plot(x,[r['equal_width_MSE']/r['integer_MSE'] for r in q],marker+'-',label=rep)
            for ax in axes:ax.set(xticks=x,xticklabels=[f"{r['N']},{r['k']}" for r in summary],xlabel='ordered (N,k)');ax.tick_params(axis='x',rotation=70,labelsize=8);ax.legend();ax.grid(alpha=.2)
            axes[0].set_ylabel('exact conditional Cartan MSE');axes[1].set_ylabel('equal-width MSE / allocated MSE');fig.suptitle('8192 active ghost features, 2048 independent estimates, alpha=0.48\nScalar integration is analytic; this is not raw-network covariance');fig.savefig(analysis/'conditional_allocation.png',dpi=160);plt.close(fig);task.advance()
            d=np.load(HERE/'lift_results/coefficients.npz');a=d['alphas'];lam=d['lifts'];fig,axes=plt.subplots(1,4,figsize=(14,3.5),constrained_layout=True)
            for ax,label in zip(axes,['N2_k2','N2_k3','N3_k2','N3_k3']):
                c=d[label+'_family'];b=np.sqrt(np.mean(abs(sum(c[...,j]/8192**j for j in range(1,4)))**2,axis=0));im=ax.imshow(np.log10(np.maximum(b,1e-16)),aspect='auto',origin='lower',extent=[lam[0],lam[-1],a[0],a[-1]],cmap='viridis');ax.axvline(.5,color='white',ls='--');ax.set(title=label,xlabel='stress interpolation lambda',ylabel='spectral alpha');fig.colorbar(im,ax=ax,label='log10 unscaled TT width bias')
            fig.suptitle('Different finite stress lifts, each measured against its own regulated Gaussian mean');fig.savefig(analysis/'finite_lifts.png',dpi=160);plt.close(fig);task.advance()
    (analysis/'figure_progress.json').write_text(json.dumps({'connected':connected,'flush_ok':run.flush_ok},indent=2)+'\n',encoding='utf-8')

if __name__=='__main__':main()

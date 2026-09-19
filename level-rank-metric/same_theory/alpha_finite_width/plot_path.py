"""Plot the independently checked regulator-path reversal."""
import json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from direct_wzw_progress import progress_run


def main():
    here=Path(__file__).resolve().parent;out=here/'results/controlled_path'
    data=json.loads((out/'results.json').read_text(encoding='utf-8'))
    with progress_run('WZW regulator-path figure','Fixed-alpha transfer and its independently checked reversal') as run:
        connected=run.wait_connected(timeout=10)
        with run.task('Regulator-path comparison',total=1,unit='figure') as task:
            fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
            for ax,name in zip(axes,['A','B']):
                curves={}
                for alpha in [0.,1.04]:
                    rows=[r for r in data['runs'] if r['model']==name and r['alpha']==alpha]
                    t=np.array([r['t'] for r in rows]);v=np.array([r['RMS_width_bias'] for r in rows]);b=np.array([r['absolute_RMS_UV_bound'] for r in rows]);curves[alpha]=v
                    ax.plot(t,v,'-o',ms=4,label=f'alpha = {alpha:g}');ax.fill_between(t,np.maximum(v-b,1e-30),v+b,alpha=.2)
                ax.set(xscale='log',yscale='log',xlabel='regulator path parameter t',ylabel='finite-width RMS bias',title=name);ax.invert_xaxis();ax.legend()
                axes[2].plot(t,curves[0.]/curves[1.04],'-o',label=name,ms=4)
            axes[2].axhline(1,color='black',ls=':');axes[2].set(xscale='log',yscale='log',xlabel='regulator path parameter t',ylabel='alpha-zero error / alpha-1.04 error',title='Fixed-choice ordering reverses');axes[2].invert_xaxis();axes[2].legend()
            for ax in axes:
                ax.set_xticks(t);ax.set_xticklabels([f'{x:g}' for x in t],rotation=25,ha='right',fontsize=9)
            fig.suptitle(r'Endpoint-controlled path; $m=\lceil t^{-4.25}\rceil$; no alpha retuning',fontsize=12)
            for ext in ['png','pdf']:fig.savefig(out/('regulator_path.'+ext),dpi=190,bbox_inches='tight')
            plt.close(fig);task.advance()
    (out/'figure_status.json').write_text(json.dumps({'relay_connected':connected,'relay_flush_ok':run.flush_ok},indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()

"""Create reproducible scientific figures and tables from saved CPU evidence."""
from pathlib import Path
import argparse,hashlib,json,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from direct_wzw_progress import progress_run


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent);args=parser.parse_args();root=args.root
    read=lambda sub:json.loads((root/'results'/sub/'results.json').read_text())
    validation=read('validation_v2');production=read('production');manuscript=read('manuscript_confirmation');checks=read('independent_checks')
    figures=root/'figures';figures.mkdir(exist_ok=True)
    summaries={};plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    with progress_run('Finite annulus: report and figures','CPU scientific plots from preserved independent results') as run:
        connected=run.wait_connected(timeout=10)
        with run.task('Scientific figures and evidence tables',total=3,unit='figures') as task:
            fine=[r for r in validation['rows'] if r['setting']=='controlled_fine']
            arms=['canonical_untrained','perturbed_initial','raw_trained','untrained_extrapolated','trained_through_extrapolation']
            labels=['Canonical\nuntrained','Perturbed\ninitial','Raw\ntrained','Untrained\nextrapolated','Trained through\nextrapolation']
            fig,ax=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
            for n,color in [('A','#2369a4'),('B','#b54e2b')]:
                rows=[next(r for r in fine if r['model']==n and r['arm']==a) for a in arms]
                ax[0].semilogy(range(5),[r['fresh_relative_error'] for r in rows],'-o',color=color,label=n)
                ax[1].semilogy(range(5),[r['ward_max']['TJJ'] for r in rows],'-o',color=color,label=n)
            for a in ax:a.set_xticks(range(5),labels);a.grid(alpha=.2,axis='y');a.legend()
            ax[0].set_title('Fresh current/stress bank: relative error');ax[1].set_title('Largest fresh stress Ward residual')
            fig.suptitle('Finite endpoints controlled; identical physical metric; excluded component patterns')
            fig.savefig(figures/'five_arms.png',dpi=180);fig.savefig(figures/'five_arms.pdf');plt.close(fig);task.advance()
            fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
            rows=[r for r in manuscript['rows'] if r['readout']=='canonical']
            for pool,color,dx in [('shared','#2369a4',-.01),('independent','#b54e2b',.01)]:
                group=[r for r in rows if r['pools']==pool]
                ax.errorbar([2048/r['width']+dx for r in group],[r['mean'][1] for r in group],yerr=[1.96*r['standard_error'][1] for r in group],fmt='o',capsize=4,color=color,label=pool+' pools')
            group=[r for r in rows if r['pools']=='shared'];slope=group[0]['reference'][1]*group[0]['width']/2048
            x=np.linspace(0,1.08,100);ax.plot(x,slope*x,'k--',label='Exact finite-width mean');ax.axhline(0,color='gray',label='Gaussian mean')
            ax.set_xlabel('2048 / width');ax.set_ylabel('Imaginary part of scaled Cartan two-point mean')
            ax.set_title('Finite-network term survives at widths 2,048 and 8,192');ax.legend();ax.grid(alpha=.2)
            fig.savefig(figures/'finite_width_signal.png',dpi=180);fig.savefig(figures/'finite_width_signal.pdf');plt.close(fig);task.advance()
            matched=[]
            for r in production['rows']:
                if not r['checkpoints']:continue
                c=r['checkpoints'][0];mean=complex(*c['mean']);se=np.asarray(c['standard_error']);batch=np.asarray(c['batch_means']);batch_se=batch.std(0,ddof=1)/4
                upper=abs(mean-1.5)+1.96*np.linalg.norm(se)
                batch_upper=abs(mean-1.5)+t.ppf(.975,15)*np.linalg.norm(batch_se)
                matched.append({'model':r['model'],'draws':c['draws'],'width':r['width'],'seconds':c['seconds'],
                                'mean':c['mean'],'standard_error':c['standard_error'],'descriptive_error_upper':upper,
                                'batch_mean_standard_error':batch_se.tolist(),'batch_error_upper':batch_upper,
                                'passed':bool(se.max()<=.03 and max(upper,batch_upper)<=.1)})
            ratio=matched[1]['seconds']/matched[0]['seconds'];summaries['matched_cost']=matched;summaries['observed_cost_ratio']=ratio
            fig,ax=plt.subplots(1,2,figsize=(9,4),layout='constrained')
            ax[0].bar(['A','B'],[r['seconds'] for r in matched],color=['#2369a4','#b54e2b']);ax[0].set_yscale('log');ax[0].set_ylabel('Seconds, including both cutoffs')
            ax[1].errorbar(['A','B'],[r['mean'][0] for r in matched],yerr=[1.96*r['standard_error'][0] for r in matched],fmt='o',capsize=5,color='black');ax[1].axhline(1.5,color='gray');ax[1].set_ylabel('Scaled Cartan mean and 1.96 SE')
            fig.suptitle('Conditional finite-current estimator: same error and uncertainty thresholds')
            fig.savefig(figures/'matched_cost.png',dpi=180);fig.savefig(figures/'matched_cost.pdf');plt.close(fig);task.advance()
        wrong=checks['wrong_current']['rows'];z=lambda x:complex(*x)
        summaries['wrong_control']={f'{kind}_{regime}_max_difference':max(abs(z(r['correct'][regime])-z(r['wrong'][regime])) for r in wrong if len(r['pattern'])==order)
                                   for kind,order in [('two',2),('three',3)] for regime in ['continuum','finite_annulus']}
        summaries['tables']={
            'fine':table(['Model','Arm','Fresh relative error','Excluded component RMS','Maximum TJJ Ward residual'],[[r['model'],r['arm'],f"{r['fresh_relative_error']:.6g}",f"{r['fresh_withheld_component_rms']:.6g}",f"{r['ward_max']['TJJ']:.6g}"] for r in fine]),
            'endpoints':table(['Upper endpoint','Momentum damping','K1','K2','K4','A Gaussian Cartan','B Gaussian Cartan'],[[r['uv'],r['epsilon'],f"{r['orders'][0]['value']:.9g}",f"{r['orders'][1]['value']:.9g}",f"{r['orders'][3]['value']:.9g}",f"{r['cartan']['A']['gaussian'][0]:.9g}",f"{r['cartan']['B']['gaussian'][0]:.9g}"] for r in validation['kernels']]),
            'production':table(['Model','Width','Independent ensembles','Estimate, real','Real SE','Cutoff bias, real','Width bias, real','Seconds'],[[r['model'],r['width'],r['draws'],f"{r['mean'][0]:.9f}",f"{r['standard_error'][0]:.6f}",f"{r['reference']['gaussian'][0]-1.5:+.7f}",f"{r['reference']['width_bias'][0]:+.7f}",f"{r['seconds']:.3f}"] for r in production['rows']]),
            'manuscript':table(['Pools','Width','Readout','Mean, real','Real SE','Mean, imaginary','Imaginary SE'],[[r['pools'],r['width'],r['readout'],f"{r['mean'][0]:.8f}",f"{r['standard_error'][0]:.6g}",f"{r['mean'][1]:.8g}",f"{r['standard_error'][1]:.3g}"] for r in manuscript['rows']]),
            'matched':table(['Model','Width','Draws','Seconds','Real SE','Error plus margin','Pass'],[[r['model'],r['width'],r['draws'],f"{r['seconds']:.4f}",f"{r['standard_error'][0]:.6f}",f"{r['descriptive_error_upper']:.6f}",r['passed']] for r in matched]),
            'all_arms':table(['Setting','Model','Arm','Fresh relative error','Maximum TJJ Ward residual'],[[r['setting'],r['model'],r['arm'],f"{r['fresh_relative_error']:.6g}",f"{r['ward_max']['TJJ']:.6g}"] for r in validation['rows']])}
        (root/'NUMERICAL_TABLES.md').write_text('# Numerical evidence\n\n'+'\n\n'.join('## '+k+'\n\n'+v for k,v in summaries['tables'].items())+'\n')
    summaries['relay_connected']=connected;summaries['relay_flush_ok']=run.flush_ok
    (root/'results/summary.json').write_text(json.dumps(summaries,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summaries.items() if k!='tables'},indent=2))


if __name__=='__main__':main()

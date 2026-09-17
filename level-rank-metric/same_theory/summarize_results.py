"""Summarize preserved measurements and draw the final scientific figure."""
from pathlib import Path
import argparse,json,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from direct_wzw_progress import progress_run

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False);root=Path(__file__).resolve().parent/'results'
    read=lambda name:json.loads((root/name).read_text())
    costs=read('matched_refined_cost/results.json')['runs'];fits=read('refined_training/results.json')['rows'];bias=read('extrapolation/results.json')['rows'];components=read('untouched_components/results.json')['rows']
    summary={'cost':{},'final_fit':{},'metadata_corrections':[
        'matched_refined_cost protocol method label was generic. Actual --refined branch calls train_extrapolated.fit: bounded quadratic steps, penalty 1e-6, discovery plus calibration. Archived protocol is preserved.',
        'Historical PhysicalModel.test is a discovery holdout and includes three calibration complex entries. It is not independent after calibration is added to training. Final NEW positions, tighter Ward positions and untouched components exclude all training entries.',
        'Repeated seeds in final fits change matched initial scalar covariance error; they do not sample arbitrary parameter directions.'
    ]}
    with progress_run('Same theory: final figures','CPU summaries of saved independent validation and measured task costs') as run:
        summary['relay_connected']=run.wait_connected(timeout=10)
        with run.task('Summarize measured accuracy and cost',total=2,unit='models') as task:
            for name in ['A','B']:
                group=[r for r in costs if r['model']==name];summary['cost'][name]={}
                for field in ['total_in_process_seconds','including_interpreter_startup_seconds','peak_working_set_bytes']:
                    values=[r[field] for r in group];summary['cost'][name][field]={'mean':float(np.mean(values)),'min':min(values),'max':max(values)}
                summary['cost'][name]['phase_seconds']={key:float(np.mean([r['phase_seconds'][key] for r in group])) for key in group[0]['phase_seconds']}
                summary['final_fit'][name]={}
                for mode in ['raw','extrapolated']:
                    rows=[r for r in fits if r['model']==name and r['method']==mode]
                    values={k:max(r[k] for r in rows) for k in ['relative_fresh_error','three_max_relative_residual','four_max_relative_residual','TJJ_max_relative_residual']}
                    values['untouched_components_relative_error']=max(r['relative_error'] for r in components if r['model']==name and r['method']==mode)
                    summary['final_fit'][name][mode]=values
                task.advance()
        summary['parent_to_direct_total_cost_ratio']=summary['cost']['B']['total_in_process_seconds']['mean']/summary['cost']['A']['total_in_process_seconds']['mean']
        plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
        fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout='constrained');colors={'A':'#196caa','B':'#c05c1b'}
        for name in ['A','B']:
            for mode,style in [('raw','--'),('extrapolated','-')]:
                rows=sorted([r for r in bias if r['model']==name and r['mode']==mode],key=lambda r:r['epsilon'])
                axes[0].loglog([r['epsilon'] for r in rows],[r['TJJ_max_relative_residual'] for r in rows],style+'o',color=colors[name],label=name+' '+mode)
        axes[0].axhline(.01,color='gray',lw=1,ls=':');axes[0].set(xlabel='Cutoff length epsilon',ylabel='Maximum relative TJJ Ward residual',title='Cutoff repair before training');axes[0].legend(fontsize=8)
        labels=['New positions','New components','TJJ Ward'];keys=['relative_fresh_error','untouched_components_relative_error','TJJ_max_relative_residual'];x=np.arange(3)
        for j,name in enumerate(['A','B']):
            values=[summary['final_fit'][name]['extrapolated'][key] for key in keys]
            axes[1].bar(x+(j-.5)*.34,values,width=.34,color=colors[name],label=name)
        axes[1].set_yscale('log');axes[1].set_xticks(x,labels,rotation=15);axes[1].axhline(.01,color='gray',ls=':',lw=1);axes[1].set(ylabel='Worst relative error across four starts',title='Trained corrected estimator');axes[1].legend()
        groups=[('Construct and compile',['current_construction','denominator_normal_ordering_and_reduction','wick_compilation_and_fixed_metric']),('Match start and train',['regulator_setup_and_start_matching','all_training_work']),('1,000 banks',['1000_repeated_banks']),('Fresh bank',['fresh_test_bank'])]
        bottom=np.zeros(2)
        for label,fields in groups:
            vals=np.array([sum(summary['cost'][name]['phase_seconds'][f] for f in fields) for name in ['A','B']])
            axes[2].bar(['A: direct','B: parent'],vals,bottom=bottom,label=label);bottom+=vals
        axes[2].set(ylabel='Measured CPU wall time (seconds)',title='Complete selected current task');axes[2].legend(fontsize=8)
        fig.suptitle('Same SU(2)3 observables: approximation accuracy and implementation cost',fontsize=13)
        for ext in ['png','pdf']:fig.savefig(out/f'final_physical_comparison.{ext}',dpi=180)
        plt.close(fig)
    summary['relay_flush_ok']=run.flush_ok;(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))

if __name__=='__main__':main()

"""Reproduce population tables and figures; independently check quadrature."""
import json,time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from population_learning import Law,FRESH,exact_validation


def main():
    here=Path(__file__).resolve().parent;out=here/'results/population_learning_v2'
    r=json.loads((out/'results.json').read_text(encoding='utf-8'));rows=r['records']
    ref=json.loads((here/'results/population_reference_v1/results.json').read_text(encoding='utf-8'))
    cost=json.loads((out/'whole_process_CPU.json').read_text(encoding='utf-8'))
    groups=[];mean_errors=[];variance_errors=[];saved_errors=[]
    for idx,x in enumerate(rows):
        mu20,v20,_=exact_validation(Law(),x['model'],x['alpha'],128,np.array(x['theta']),FRESH,order=20)
        mu36,v36,_=exact_validation(Law(),x['model'],x['alpha'],128,np.array(x['theta']),FRESH,order=36)
        saved=np.load(out/f'fit_{idx:03}.npz')
        mean_errors.append(float(np.max(abs(mu20-mu36))))
        variance_errors.append(float(np.max(abs(v20-v36)/(1+abs(v36)))))
        saved_errors.append(float(np.max(abs(saved['exact_mean']-mu36))))
    for name in ['A','B']:
        for alpha in [0.,.48,1.04]:
            for start in ['canonical','perturbed']:
                cell=[x for x in rows if x['model']==name and x['alpha']==alpha and x['start']==start]
                oracle=next(x for x in ref['records'] if x['model']==name and x['alpha']==alpha and x['start']==start)
                row={'model':name,'alpha':alpha,'start':start,'repeats':len(cell),
                     'initial_train_MSE':float(np.mean([x['optimizer_info']['initial_sampled_loss'] for x in cell])),
                     'final_train_MSE':float(np.mean([x['train_loss'] for x in cell])),
                     'initial_exact_fresh_MSE':float(np.mean([x['exact_initial_fresh_loss'] for x in cell])),
                     'final_exact_fresh_MSE':float(np.mean([x['exact_fresh_loss'] for x in cell])),
                     'final_exact_fresh_MSE_standard_deviation':float(np.std([x['exact_fresh_loss'] for x in cell],ddof=1)),
                     'final_empirical_fresh_MSE':float(np.mean([x['empirical_fresh_loss'] for x in cell])),
                     'fresh_sampling_MSE':float(np.mean([x['exact_fresh_sampling_MSE'] for x in cell])),
                     'exact_fresh_improved':sum(x['exact_fresh_loss']<x['exact_initial_fresh_loss'] for x in cell),
                     'optimizer_converged':sum(x['optimizer_info']['converged'] for x in cell),
                     'parameter_boundary':sum(x['parameter_boundary'] for x in cell),
                     'deterministic_reference_train_MSE':oracle['final_train_loss'],
                     'deterministic_reference_fresh_MSE':oracle['final_fresh_loss']}
                groups.append(row)
    summary={'groups':groups,'fit_count':len(rows),'protocol_sha256':r['protocol_sha256'],
             'checks':{'mean_order20_vs36_absolute':max(mean_errors),
                       'variance_order20_vs36_relative_to_one_plus_magnitude':max(variance_errors),
                       'saved_mean_vs_order36_absolute':max(saved_errors),
                       'simultaneous_fresh_checks_passed':sum(x['fresh_simultaneous_bound_pass'] for x in rows)},
             'cost':{'whole_process_CPU_seconds':cost['TotalCPUSeconds'],'elapsed_seconds':r['elapsed_seconds'],
                     'unique_training_setup_wall_seconds':sum(x['training_setup_charged_seconds'] for x in rows),
                     'fit_and_fresh_validation_CPU_seconds':sum(x['fit_and_validation_CPU_seconds'] for x in rows),
                     'fresh_validation_setup_wall_seconds':sum(x['validation_setup_seconds'] for x in rows),
                     'deterministic_reference_CPU_seconds':ref['process_CPU_seconds_including_imports']},
             'interpretation':'Own finite-regulator targets; no common-CFT cross-model learning comparison. Quadrature reference is not neural training.'}
    table=['| Model | Alpha | Start | Sampled train, before | Sampled train, after | Exact fresh, before | Exact fresh, after | Sampled fresh, after | Exact fresh improved |',
           '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for x in groups:
        table.append(f"| {x['model']} | {x['alpha']:g} | {x['start']} | {x['initial_train_MSE']:.7g} | {x['final_train_MSE']:.7g} | {x['initial_exact_fresh_MSE']:.7g} | {x['final_exact_fresh_MSE']:.7g} | {x['final_empirical_fresh_MSE']:.7g} | {x['exact_fresh_improved']}/12 |")
    (out/'summary_table.md').write_text('\n'.join(table)+'\n',encoding='utf-8')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':170})
    fig,axes=plt.subplots(2,2,figsize=(10.8,7),layout='constrained')
    for i,name in enumerate(['A','B']):
        for j,start in enumerate(['canonical','perturbed']):
            ax=axes[i,j];xs=np.arange(3);cell=[x for x in groups if x['model']==name and x['start']==start]
            for shift,key,label,color in [(-.23,'initial_exact_fresh_MSE','Initial exact mean','#999999'),
                                         (0.,'final_exact_fresh_MSE','Trained exact mean','#2b7da7'),
                                         (.23,'final_empirical_fresh_MSE','Fresh sampled mean','#69ad9b')]:
                ax.bar(xs+shift,[x[key] for x in cell],.21,color=color,label=label)
            for ai,alpha in enumerate([0.,.48,1.04]):
                individual=[x['exact_fresh_loss'] for x in rows if x['model']==name and x['start']==start and x['alpha']==alpha]
                ax.scatter(ai+np.linspace(-.07,.07,len(individual)),individual,s=10,color='#143e52',zorder=4)
            ax.plot(xs,[x['deterministic_reference_fresh_MSE'] for x in cell],'kD',ms=4,label='Quadrature fit reference')
            ax.set(yscale='log',xticks=xs,xticklabels=['0','0.48','1.04'],xlabel='Architecture alpha',
                   ylabel='Fresh-position MSE, I8/8',title=f'{name}: {start} start')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=2,fontsize=9)
    figure_dir=here/'figures';figure_dir.mkdir(exist_ok=True)
    for ext in ['png','pdf']:fig.savefig(figure_dir/f'population_learning.{ext}')
    plt.close(fig)
    summary['postprocessing_CPU_seconds_including_imports_and_quadrature']=time.process_time()
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'checks':summary['checks'],'cost':summary['cost'],'postprocessing_CPU':summary['postprocessing_CPU_seconds_including_imports_and_quadrature']},indent=2))


if __name__=='__main__':main()

"""Cross-pair restricted-grid minima and separately labelled feature-budget curves."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'algebra'));sys.path.insert(0,str(HERE.parents[3]))
from atlas import POSITIONS
from analyze_atlas import normalized,descriptions
from grid import polynomial_delta
from direct_wzw_progress import progress_run


def save(fig,out,name):
    paths=[]
    for ext in ['png','pdf']:
        p=out/(name+'.'+ext);fig.savefig(p,dpi=230,bbox_inches='tight');paths.append(p.name)
    plt.close(fig);return paths


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--coefficients',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((a.data/'manifest.json').read_text(encoding='utf-8'));maps=manifest['maps'];groups={};results={'curves':[],'equal_features':[]}
    for row in maps:
        if row['kind'] in ['sector','aggregate']:
            key=(row['family'],'Cartan-only' if row['scope']=='Cartan-sector only' else 'core')
            groups.setdefault(key,[]).append(row)
    aggregates=[row for row in maps if row['kind']=='aggregate'];arrays={};start=time.perf_counter()
    with progress_run('WZW width-alpha supporting comparisons','Cross-pair minima and exact equal-total-feature bias curves') as run:
        results['connected']=run.wait_connected(timeout=10)
        with run.task('Comparison figures',total=len(groups)+len(aggregates),unit='figures') as task:
            for (family,scope),rows in groups.items():
                fig,axes=plt.subplots(1,2,figsize=(13,5.2),layout='constrained');colors=plt.get_cmap('tab20',max(20,len(rows)))
                for i,row in enumerate(rows):
                    with np.load(a.data/row['data_file']) as d:
                        highlight=(row['N'],row['k']) in [(2,6),(6,2),(3,4),(4,3)]
                        for ax,rep in zip(axes,['A','B']):
                            star=d['alpha_star_'+rep];ax.plot(d['widths'],star,color=colors(i),lw=2.5 if highlight else .9,alpha=1 if highlight else .7,label=f"({row['N']},{row['k']})"+(' SU(12) parent' if highlight else ''))
                for ax,rep in zip(axes,['A','B']):
                    ax.set(xscale='log',xlabel='Width per pool m',ylabel='Restricted-grid minimizing alpha',ylim=(-2.06,2.06),title=('Direct A' if rep=='A' else 'Parent/coset B'))
                    ax.axhline(0,color='gray',lw=.6,ls=':');ax.legend(fontsize=6.6,ncol=2)
                fig.suptitle(f'{family}: {scope}; 301 alpha nodes x 301 integer widths\nFlat/zero/unresolved minima are omitted; highlighted curves share SU(12) parent',fontsize=11)
                name='alpha_star_'+family+'_'+scope;files=save(fig,a.output,name);results['curves'].append({'family':family,'scope':scope,'files':files});task.advance()
            for row in aggregates:
                pair=f"N{row['N']}_k{row['k']}";source=np.load(a.coefficients/(pair+'.npz'));meta=json.loads((a.coefficients/(pair+'.json')).read_text(encoding='utf-8'));keys=meta['component_keys'];alpha=source['alpha'];desc=descriptions(row['N']);F=row['pool_counts'];budgets=np.unique(np.rint(np.geomspace(max(F.values()),max(F.values())*2**18,121)).astype(np.int64));fig,axes=plt.subplots(1,2,figsize=(11.5,4.7),layout='constrained');summary={'pair':pair,'scope':row['scope'],'pools':F,'budget_nodes':len(budgets),'alpha_nodes':len(alpha)}
                arrays[pair+'_budgets']=budgets
                for rep,color in [('A','#2166ac'),('B','#b2182b')]:
                    widths=budgets//F[rep];c=normalized(source['coeff_'+rep],row['N'],keys,POSITIONS);delta=polynomial_delta(c,widths)
                    sectors=[np.mean(abs(delta[:,[i for i,key in enumerate(keys) if desc[key]['sector']==sector]])**2,axis=(0,1))/2 for sector in row['sectors']]
                    error=np.sqrt(np.mean(sectors,axis=0));idx=np.argmin(error,axis=0);selected=error[idx,np.arange(len(budgets))];zero=error[int(np.flatnonzero(alpha==0)[0])]
                    arrays[pair+'_'+rep+'_widths']=widths;arrays[pair+'_'+rep+'_used_features']=widths*F[rep];arrays[pair+'_'+rep+'_minimum']=selected;arrays[pair+'_'+rep+'_alpha_star']=alpha[idx];arrays[pair+'_'+rep+'_alpha_zero']=zero
                    axes[0].plot(budgets,selected,color=color,label=rep+' grid optimized');axes[0].plot(budgets,zero,color=color,ls='--',label=rep+' alpha=0');axes[1].plot(budgets,alpha[idx],color=color,label=rep)
                    summary[rep]={'first_width':int(widths[0]),'last_width':int(widths[-1]),'last_minimum':float(selected[-1]),'last_alpha_star':float(alpha[idx[-1]])}
                axes[0].set(xscale='log',yscale='log',xlabel='Total available pool features',ylabel='Equal-sector selected-bank RMS bias');axes[1].set(xscale='log',xlabel='Total available pool features',ylabel='Restricted-grid minimizing alpha',ylim=(-2.06,2.06))
                for ax in axes:ax.legend()
                fig.suptitle(f"SU({row['N']}) level {row['k']}: equal TOTAL features, {row['scope']}\nWidths floor(budget / pool count); not equal CPU cost or sampling uncertainty",fontsize=11)
                summary['files']=save(fig,a.output,pair+'_equal_total_features');results['equal_features'].append(summary);task.advance()
    results['flush']=run.flush_ok;results['seconds']=time.perf_counter()-start
    np.savez_compressed(a.output/'equal_feature_data.npz',**arrays);(a.output/'results.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8');print(json.dumps({'figures':len(groups)+len(aggregates),'seconds':results['seconds'],'connected':results['connected'],'flush':results['flush']}))


if __name__=='__main__':main()

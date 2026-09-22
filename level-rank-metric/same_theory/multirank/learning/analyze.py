"""Prespecified success/sign tests and descriptive response-learning figures."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest,beta
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def holm(p):
    order=np.argsort(p);out=np.empty(len(p));current=0.
    for j,i in enumerate(order):
        current=max(current,min(1.,(len(p)-j)*p[i]));out[i]=current
    return out


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
    source=Path(a.input);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    data=json.loads((source/'results.json').read_text(encoding='utf-8'));runs=data['runs'];groups=[];comparisons=[];corrected=data.get('diagnostic_schema')=='v2_optimizer_gradient_and_output_kernel'
    arms=['zero','bank_bias','conditional_MSE','derivative_robust','species_positive']
    for model in ['A','B']:
        for alg in ['ordinary','preconditioned']:
            base=sorted([r for r in runs if (r['model'],r['algorithm'],r['arm'])==(model,alg,'zero')],key=lambda r:r['repetition'])
            for arm in arms:
                rows=sorted([r for r in runs if (r['model'],r['algorithm'],r['arm'])==(model,alg,arm)],key=lambda r:r['repetition'])
                n=len(rows);s=sum(r['improved'] for r in rows)
                row={'model':model,'algorithm':alg,'arm':arm,'runs':n,'successes':s,
                  'pointwise_success_probability_lower95':float(beta.ppf(.05,s,n-s+1)) if s else 0.,
                  'simultaneous_20group_success_probability_lower95':float(beta.ppf(.05/20,s,n-s+1)) if s else 0.}
                for key in ['loss_ratio','initial_fresh_loss','final_fresh_loss','response_condition','target_accessibility','response_kernel_relative_drift','CPU_generation','CPU_training','CPU_validation']:
                    vals=np.array([r[key] for r in rows]);outkey='parameter_Gram_relative_drift' if key=='response_kernel_relative_drift' and not corrected else key;row[outkey+'_median']=float(np.median(vals));row[outkey+'_range']=[float(vals.min()),float(vals.max())]
                row['gradient_covariance_trace_median']=float(np.median([np.trace(r['initial_gradient_covariance'])/(1 if corrected else 4) for r in rows]))
                row['parameter_error_max']=float(max(np.linalg.norm(np.array(r['parameters'])-np.array([.06,-.03,.05,.02])) for r in rows))
                row['sector_loss_medians']=np.median([r['fresh_sector_losses'] for r in rows],axis=0).tolist();groups.append(row)
                if arm!='zero':
                    differences=np.array([r['final_fresh_loss']-.8*b['final_fresh_loss'] for r,b in zip(rows,base)])
                    successes=int((differences<0).sum());failures=int((differences>0).sum())
                    # Exact sign test treats seed-indexed independently repeated pairs as sampling units.
                    p=float(binomtest(successes,successes+failures,.5,alternative='greater').pvalue) if successes+failures else 1.
                    comparisons.append({'model':model,'algorithm':alg,'arm':arm,'threshold':'final fresh squared loss <=0.8 zero-arm loss',
                      'successes':successes,'ties':n-successes-failures,'runs':n,'p_one_sided':p,
                      'median_ratio_to_zero':float(np.median([r['final_fresh_loss']/b['final_fresh_loss'] for r,b in zip(rows,base)])),
                      'machine_floor_comparison':alg=='preconditioned'})
    adjusted=holm([1. if c['machine_floor_comparison'] else c['p_one_sided'] for c in comparisons])
    for c,p in zip(comparisons,adjusted):c['p_Holm_16']=float(p);c['passes_Holm_05']=bool(p<.05 and not c['machine_floor_comparison'])
    result={'source':str(source),'protocol_sha256':data['protocol_sha256'],'groups':groups,'comparisons':comparisons,
      'qualification':'Targets vary with finite alpha law; these comparisons concern coupled response recovery, not a common quantum-mean task. Preconditioned residuals are at floating-point floor; significance is not interpreted there. No equivalence claim is made.',
      'resumption':'138 completed fits retained from production_v1; v2 clears a recursive temporary cache. Timings before/after repair and concurrent CPU load are not a controlled speed comparison; separate benchmark is supplied.'}
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    fig,axs=plt.subplots(1,2,figsize=(11,4.1),sharey=True)
    for ax,model in zip(axs,['A','B']):
        vals=[[max(r['loss_ratio'],1e-16) for r in runs if (r['model'],r['algorithm'],r['arm'])==(model,'ordinary',arm)] for arm in arms]
        ax.boxplot(vals,tick_labels=['zero','bank bias','cond. MSE','derivative\nrobust','species'],showfliers=True)
        ax.set_yscale('log');ax.set_title(model+': held-out response loss / initial loss');ax.axhline(.8,color='gray',ls='--',lw=1);ax.tick_params(axis='x',labelsize=8);ax.grid(axis='y',alpha=.2)
    axs[0].set_ylabel('Squared-loss ratio (12 independent fits)');fig.suptitle('Ordinary optimization: finite neural response task');fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(out/('response_learning.'+ext),dpi=180)
    plt.close(fig)
    print(json.dumps({'runs':len(runs),'groups':len(groups),'Holm_nonfloor_passes':[c for c in comparisons if c['passes_Holm_05']]},indent=2))


if __name__=='__main__':main()

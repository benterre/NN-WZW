"""Reproduce physical held-out, task-geometry and cost comparisons on CPU."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from train_o9 import HERE, ROOT, features, physical_metrics, progress_run, save


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    if args.output.exists():ap.error('Choose a new output directory')
    args.output.mkdir(parents=True)
    (args.output/'source_snapshot.py').write_bytes(Path(__file__).read_bytes())
    data=json.loads((args.input/'results.json').read_text());rows=data['rows']
    arrays=np.load(args.input/'arrays.npz')
    oldpath=HERE.parents[1]/'phase2b/results/main_v2/arrays.npz'
    old=np.load(oldpath);x=old['x'];L=24;m=4
    comparisons=[];geometry=[]
    with progress_run('Phase 2c physical comparison','Held-out readouts, task subspaces and explicit contraction counts') as run:
        with run.task('Held-out intervals',total=5,unit='intervals') as task:
            for fold in range(5):
                w=x[old[f'fold{fold}_test']]
                rr=[r for r in rows if r['task']=='real_axis' and r['fold']==fold]
                fitted=[r for r in rr if r['model']=='O9_MLP']
                target=float(np.mean([r['heldout']['missing_norm_mean'] for r in fitted]))
                q=features(w,L)
                hardy_losses=[float(np.mean(1-np.sum(np.abs(q[:,:rank])**2,axis=1))) for rank in range(1,L+1)]
                matching=next(rank for rank,loss in enumerate(hardy_losses,1) if loss<=target+1e-14)
                # Counts are complex dot-product terms, not measured runtime.
                amortization=None if matching<=m else (L*m-matching)/(matching-m)
                comparisons.append({'fold':fold,'adapted_rank':m,'heldout_loss':target,
                    'Hardy_min_rank_at_no_greater_heldout_loss':matching,'Hardy_losses':hardy_losses,
                    'dense_compiled_feature_terms':L*m,'Hardy_feature_recurrence_terms':matching,
                    'pairwise_contraction_terms_adapted':m,'pairwise_contraction_terms_Hardy':matching,
                    'all_pairs_point_count_crossover':amortization,
                    'note':'Descriptive held-out comparison; not a rank-selection validation or wall-time benchmark.'})
                p=arrays[f'real_axis_{fold}_oracle']
                for sector in ['A','B']:
                    u=old[f'{sector}_oracle_monomial_basis'];pk=u@u.conj().T
                    geometry.append({'fold':fold,'sector':sector,
                        'normalized_projector_distance':float(np.linalg.norm(p-pk)/np.sqrt(2*m)),
                        'mean_squared_subspace_overlap':float(np.trace(p@pk).real/m),
                        'old_coefficient_projector_on_new_physical_task':physical_metrics(pk,w)})
                task.advance()
        connected=run.connected
    fitted=[r for r in rows if 'seed' in r]
    stages={}
    for model in ['O9_MLP','direct_B']:
        selected=[r for r in fitted if r['model']==model]
        stages[model]={'models':len(selected),'final_passes':sum(r['success'] for r in selected),
            'parameter_only_passes':sum(r['parameter_only']['normalized_projector_error']<=.01 and r['parameter_only']['relative_excess']<=.05 for r in selected),
            'max_final_projector_error':max(r['train']['normalized_projector_error'] for r in selected),
            'max_parameter_only_projector_error':max(r['parameter_only']['normalized_projector_error'] for r in selected),
            'parameter_count':selected[0]['parameter_count'],
            'median_seconds':float(np.median([r['seconds'] for r in selected]))}
    fig,ax=plt.subplots(1,3,figsize=(14,4.2))
    for model,color in [('O9_MLP','tab:blue'),('direct_B','tab:orange')]:
        rr=[r for r in fitted if r['model']==model and r['task']=='real_axis']
        for r in rr:
            ax[0].plot([0,1],[max(r['parameter_only']['normalized_projector_error'],1e-16),max(r['train']['normalized_projector_error'],1e-16)],color=color,alpha=.35)
        ax[0].plot([],[],color=color,label=model)
    ax[0].axhline(.01,color='black',ls=':',label='Fixed recovery threshold')
    ax[0].set(xticks=[0,1],xticklabels=['Parameter training','Geometry + bias lift'],yscale='log',ylabel='Distance to training optimum')
    for model in ['Hardy','oracle','O9_MLP']:
        rr=[r for r in rows if r['model']==model and r['task']=='real_axis']
        ax[1].scatter([r['fold']+1 for r in rr],[r['heldout']['missing_norm_mean'] for r in rr],label=model,alpha=.65)
    ax[1].set(xlabel='Held-out interval',ylabel='Missing physical norm',yscale='log')
    angles=np.linspace(0,2*np.pi,129)
    p=arrays['real_axis_0_oracle'];hardy=np.diag([1.]*m+[0.]*(L-m))
    for label,proj in [('Real-axis adapted',p),('Hardy',hardy)]:
        q=features(.7*np.exp(1j*angles),L)
        loss=1-np.einsum('ij,jk,ik->i',q.conj(),proj,q).real
        ax[2].plot(angles,loss,label=label)
    ax[2].set(xlabel='Angle at radius 0.7',ylabel='Missing physical norm')
    for a in ax:a.legend(fontsize=8);a.grid(alpha=.2)
    fig.tight_layout();fig.savefig(args.output/'training_generalization.png',dpi=170);plt.close(fig)
    result={'stages':stages,'heldout_cost_comparisons':comparisons,'old_vs_new_task_geometry':geometry,
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'input_sha256':hashlib.sha256((args.input/'results.json').read_bytes()).hexdigest(),
        'old_input_sha256':hashlib.sha256(oldpath.read_bytes()).hexdigest(),
        'relay':{'connected_during_run':connected,'flush_confirmed':run.flush_ok,'viewer_display_confirmed':False}}
    save(args.output/'summary.json',result)
    print(json.dumps({'stages':stages,'matching_Hardy_ranks':[v['Hardy_min_rank_at_no_greater_heldout_loss'] for v in comparisons],
        'task_projector_distance_range':[min(v['normalized_projector_distance'] for v in geometry),max(v['normalized_projector_distance'] for v in geometry)]},indent=2))


if __name__=='__main__':main()

"""Physical quotient-first sewing probe; no fitting or changes to prior evidence.

This compresses affine descendant quotient states, NOT CAR one-particle modes.
It intentionally exposes the exact Ward-support baseline before a new learning
task is proposed. Run with BLAS/OMP=1 and PYTHONDONTWRITEBYTECODE=1.
"""
from pathlib import Path
import json, sys, time
import numpy as np

ROOT = Path(__file__).resolve().parent
EVIDENCE = (Path(__file__).resolve().parent / '../../../section5_compression_and_fusion/NNWZW_Section5_Upgrade_20261104')
sys.path.insert(0, str(EVIDENCE / 'src'))
from compression_v2 import ReducedTask

def rrms(pred, target):
    return float(np.sqrt(sum(np.vdot(pred[k]-target[k], pred[k]-target[k]).real for k in target)
                         / sum(np.vdot(target[k], target[k]).real for k in target)))

def max_relative_node(pred, target):
    return max(float(np.max(np.linalg.norm(pred[k]-target[k], axis=1)
                            / np.maximum(np.linalg.norm(target[k], axis=1), 1e-14))) for k in target)

def qspan(x):
    u,s,_ = np.linalg.svd(x, full_matrices=False)
    keep = s > 1e-11 * max(1., float(s.max(initial=0)))
    return u[:,keep]

def run():
    begin = time.perf_counter()
    allrows = []
    references = []
    rng = np.random.default_rng(777101)
    for name,mm,mp in [('su2_3',8,6), ('su3_2',6,6)]:
        r = ReducedTask(name, mm, mp)
        exact = {}; compressed = {}; random = {}
        for label,_ in r.task.channels:
            ecs=[]; pcs=[]; rcs=[]
            for n,L in enumerate(r.lifts[label]):
                C=r.c[label][n]; D=r.d[label][n]; N=r.nulls[label][n]; G=r.reference_grams[label][n]
                c=L.T@C; d=L.T@D
                V=qspan(c)
                P=V@V.T
                coeff = r.task.phi[label].numpy()@(d.T@c).reshape(-1)
                projected = r.task.phi[label].numpy()@(d.T@P@c).reshape(-1)
                w,_ = np.linalg.qr(rng.normal(size=(len(c),V.shape[1])))
                random_coeff = r.task.phi[label].numpy()@(d.T@w@w.T@c).reshape(-1)
                # A different PBW lift of the same physical quotient states.
                Ln = L + N@rng.normal(size=(N.shape[1],L.shape[1])) if N.size else L.copy()
                cn=Ln.T@C; dn=Ln.T@D
                lift_coeff = r.task.phi[label].numpy()@(dn.T@P@cn).reshape(-1)
                # Rotate the physical quotient basis and transport the projector.
                O,_=np.linalg.qr(rng.normal(size=(len(c),len(c))))
                covariant = r.task.phi[label].numpy()@((O.T@d).T@(O.T@P@O)@(O.T@c)).reshape(-1)
                direct = r.task.phi[label].numpy()@r.blocks[label].tensors[n].reshape(-1).real
                row = dict(side=name,channel=label,grade=n,pbw_dimension=len(G),
                           physical_quotient_dimension=L.shape[1],
                           ward_ket_support_rank=V.shape[1],
                           max_tensor_support_error=float(np.max(abs(d.T@P@c-d.T@c))),
                           max_coefficient_support_error=float(np.max(abs(projected-coeff))),
                           max_lift_change=float(np.max(abs(lift_coeff-projected))),
                           max_basis_change=float(np.max(abs(covariant-projected))),
                           max_vs_independent_affine_sewing=float(np.max(abs(coeff-direct))),
                           max_null_C=float(np.max(abs(N.T@C))) if N.size else 0.,
                           max_null_D=float(np.max(abs(N.T@D))) if N.size else 0.,
                           max_reference_metric_change=float(np.max(abs(Ln.T@G@Ln-np.eye(len(c))))))
                allrows.append(row)
                for field in ['max_tensor_support_error','max_coefficient_support_error','max_lift_change','max_basis_change','max_vs_independent_affine_sewing']:
                    assert row[field] < 1e-9, (field,row)
                ecs.append(coeff); pcs.append(projected); rcs.append(random_coeff)
            exact[label]=np.asarray(ecs);compressed[label]=np.asarray(pcs);random[label]=np.asarray(rcs)
        for hi in [.4,.6,.9]:
            xs=np.linspace(.1,hi,161)
            cfull=r.curves({k:__import__('torch').tensor(v) for k,v in exact.items()},xs)
            cp=r.curves({k:__import__('torch').tensor(v) for k,v in compressed.items()},xs)
            cfull={k:v.numpy() for k,v in cfull.items()};cp={k:v.numpy() for k,v in cp.items()}
            truth=r.certified_curves(xs,220)
            truth2=r.certified_curves(xs,260)
            cr=r.curves({k:__import__('torch').tensor(v) for k,v in random.items()},xs)
            cr={k:v.numpy() for k,v in cr.items()}
            references.append(dict(side=name,domain=[.1,hi],descendant_cutoff=r.task.n_max,
                                   exact_quotient_truncation_rrms=rrms(cfull,truth),
                                   exact_quotient_max_node_relative=max_relative_node(cfull,truth),
                                   Ward_support_vs_full_RRMS=rrms(cp,cfull),
                                   random_same_state_rank_vs_full_RRMS=rrms(cr,cfull),
                                   KZ220_vs260_rrms=rrms(truth,truth2),
                                   passes_5pct_max_node=max_relative_node(cfull,truth)<.05))
    output=dict(scope='exploratory correctness probe, no neural training; descendant quotient rank is not CAR one-particle rank',
                exact_reference_not_soft_regularized=True,grades=allrows,reference_quality=references,
                elapsed_seconds=time.perf_counter()-begin,
                interpretation='Ward-support projection is an exact analytic baseline for fixed external couplings; it makes cross-ratio-only compression learning trivial at this resource definition.')
    (ROOT/'QUOTIENT_FIRST_RESULTS.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))

if __name__=='__main__':run()

"""Quotient-first polarized excitation-Fock compression correctness prototype.

Reference charged states are built BEFORE compression in a complete energy
window. Hole/particle quasiparticle exterior powers then compress physical state
vectors linearly. This preserves genuine zero/null states. No optimizer.
"""
from pathlib import Path
import itertools,sys,json,time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parent / '../../../section5_compression_and_fusion/NNWZW_Section5_Upgrade_20261104/src'))
from compression_v2 import ReducedTask,CP

def energy_states(D):
    W=D+1;mm=6*W;m=2*mm;vac=set(range(mm))
    weights=np.array([2*(W-i//6)-1 for i in range(mm)])
    positive=np.array([2*(i//6)+1 for i in range(mm)])
    states=[];sectors=[]
    for h in range(D+1):
        Hs=[(a,int(weights[list(a)].sum())) for a in itertools.combinations(range(mm),h)]
        Ps=[(a,int(positive[list(a)].sum())) for a in itertools.combinations(range(mm),h+2)]
        for H,eH in Hs:
            if eH+h+2>2*(D+1):continue
            for P,eP in Ps:
                if eH+eP>2*(D+1):continue
                s=frozenset((vac-set(H))|{mm+p for p in P})
                state=set(vac);sign=1
                for typ,i in reversed([('h',i) for i in H]+[('p',mm+i) for i in P]):
                    sign*=(-1)**sum(j<i for j in state)
                    if typ=='h':state.remove(i)
                    else:state.add(i)
                assert state==set(s)
                states.append(s);sectors.append((H,P,sign,(eH+eP)//2-1))
    return states,sectors,W,mm,m

def compress_matrix(Uh,Up,sectors,D):
    blocks=[];input_dim=len(sectors)
    for h in range(D+1):
        hs=list(itertools.combinations(range(Uh.shape[1]),h))
        ps=list(itertools.combinations(range(Up.shape[1]),h+2))
        block=np.zeros((len(hs)*len(ps),input_dim));cacheh={};cachep={}
        for col,(H,P,sign,grade) in enumerate(sectors):
            if len(H)!=h:continue
            if H not in cacheh:cacheh[H]=np.array([np.linalg.det(Uh[np.ix_(H,hout)]) if h else 1. for hout in hs])
            if P not in cachep:cachep[P]=np.array([np.linalg.det(Up[np.ix_(P,pout)]) for pout in ps])
            block[:,col]=(sign*np.outer(cacheh[H],cachep[P])).ravel()
        blocks.append(block)
    return np.vstack(blocks)

def run():
    D=2;t0=time.perf_counter();states,sectors,W,mm,m=energy_states(D)
    ref=CP.Reference(W,2)
    pattern=CP.FockPattern(m,mm,D,charge=2,states=states)
    q=torch.eye(m,dtype=torch.float64)
    Uh=np.eye(mm)[:,mm-6:];Up=np.eye(mm)[:,:6]
    T=compress_matrix(Uh,Up,sectors,D)
    rng=np.random.default_rng(8801);Urh=np.linalg.qr(rng.normal(size=(mm,6)))[0];Urp=np.linalg.qr(rng.normal(size=(mm,6)))[0]
    Tr=compress_matrix(Urh,Urp,sectors,D)
    rows=[]
    for name in ['su2_3','su3_2']:
        r=ReducedTask(name,8 if name=='su2_3' else 6,6,depth=D)
        ref=CP.Reference(W,r.task.alg.n)
        syms=CP.compressed_symbols(ref,q,r.task.gmats,[-p for p in range(1,D+1)])
        operators={key:pattern.batch_values(a) for key,a in syms.items()}
        for label,_ in r.task.channels:
            prim=CP.primary_states(pattern,q,ref,r.task.primary_pairs[label]);G0=torch.stack(prim)@torch.stack(prim).T
            target=np.asarray(r.blocks[label].module.gram(0))
            scale=np.sqrt(target[0,0]/float(G0[0,0]));prim=[v*scale for v in prim]
            cache={}
            for n in range(D+1):
                mod=r.blocks[label].module
                S=CP.module_states(pattern,operators,mod.basis[n],prim,cache).numpy()
                G=mod.gram(n);gerr=float(np.max(abs(S@S.T-G)))
                N=r.nulls[label][n];L=r.lifts[label][n];C=r.c[label][n];Dc=r.d[label][n]
                Gplus=L@L.T
                ket=S.T@Gplus@C;bra=S.T@Gplus@Dc
                exact=Dc.T@Gplus@C
                fock_exact=bra.T@ket
                nullnorm=float(np.linalg.norm(S.T@N)) if N.size else 0.
                null_after=float(np.linalg.norm(T@S.T@N)) if N.size else 0.
                null_random=float(np.linalg.norm(Tr@S.T@N)) if N.size else 0.
                cT=(T@bra).T@(T@ket);cR=(Tr@bra).T@(Tr@ket)
                row=dict(side=name,channel=label,grade=n,PBW_dimension=len(G),
                         exact_reference_Fock_Gram_max_error=gerr,
                         exact_reference_sewing_max_error=float(np.max(abs(fock_exact-exact))),
                         null_before_norm=nullnorm,null_after_Hardy_projection_norm=null_after,
                         null_after_random_projection_norm=null_random,
                         Hardy_projected_sewing_tensor_norm=float(np.linalg.norm(cT)),
                         random_projected_sewing_tensor_norm=float(np.linalg.norm(cR)),
                         uncompressed_sewing_tensor_norm=float(np.linalg.norm(exact)))
                rows.append(row)
                assert gerr<1e-8,(name,label,n,gerr)
                assert row['exact_reference_sewing_max_error']<1e-9,row
                assert null_before_max_ok(nullnorm,null_after,null_random)
    out=dict(scope='exploratory exact-state construction and linear polarized quasiparticle compression; no fitting',
             reference_window_per_sign=W,ambient_one_particle_modes=m,reference_sea_occupation=mm,
             charge=2,descendant_cutoff=D,reference_energy_window_Fock_states=len(states),
             compressed_hole_modes=6,compressed_particle_modes=6,compressed_excitation_Fock_states=T.shape[0],
             reference_grade_counts={str(n):sum(s[-1]==n for s in sectors) for n in range(D+1)},
             naive_ordinary_exterior_projection='Gamma(Qdagger) on occupied reference particle Fock vanishes: 18+2>12; excitation-Fock holes/particles avoids this',
             readout_scope='grade-diagonal contraction of compressed reference Riesz states; not reconstruction with compressed affine currents and not full affine closure',
             compression_max_singular_value=float(np.linalg.norm(T,2)),
             random_compression_max_singular_value=float(np.linalg.norm(Tr,2)),
             rows=rows,elapsed_seconds=time.perf_counter()-t0)
    (ROOT/'POLARIZED_FOCK_RESULTS.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))

def null_before_max_ok(*values):return max(values)<1e-8
if __name__=='__main__':run()

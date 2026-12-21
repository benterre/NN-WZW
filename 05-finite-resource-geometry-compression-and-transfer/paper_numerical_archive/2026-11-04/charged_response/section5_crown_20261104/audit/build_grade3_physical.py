"""Actual complete excitation-Fock realization, not KZ-imputed coefficients.

The affine currents act as the original one-body Fourier symbols on an energy
complete charged Fock window. Riesz vectors are obtained only after verifying
the physical Fock Gram and null states against the original affine module.
"""
from pathlib import Path
import sys,json,time,itertools,hashlib,os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
import numpy as np
import torch
from scipy.sparse import coo_matrix
torch.set_num_threads(2)
ROOT=Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parent / '../../../section5_compression_and_fusion/NNWZW_Section5_Upgrade_20261104/src'))
from compression_v2 import ReducedTask,CP

def bounded_combinations(weights,count,budget,start=0,prefix=()):
    if count==0:
        yield prefix
        return
    if start+count>len(weights):return
    for i in range(start,len(weights)-count+1):
        w=weights[i]
        if w+sum(sorted(weights[i+1:])[:count-1])>budget:continue
        yield from bounded_combinations(weights,count-1,budget-w,i+1,prefix+(i,))

def energy_states(D):
    W=D+1;mm=6*W;m=2*mm;vac=set(range(mm));budget=2*(D+1)
    wh=[2*(W-i//6)-1 for i in range(mm)]
    wp=[2*(i//6)+1 for i in range(mm)]
    states=[];sectors=[]
    for h in range(D+1):
        Hs=list(bounded_combinations(wh,h,budget-h-2))
        Ps=list(bounded_combinations(wp,h+2,budget-h))
        for H in Hs:
            eh=sum(wh[a] for a in H)
            for P in Ps:
                e=eh+sum(wp[a] for a in P)
                if e>budget:continue
                state=set(vac);sign=1
                for typ,i in reversed([('h',i) for i in H]+[('p',mm+i) for i in P]):
                    sign*=(-1)**sum(j<i for j in state)
                    if typ=='h':state.remove(i)
                    else:state.add(i)
                states.append(frozenset(state));sectors.append((H,P,sign,e//2-1))
    return states,sectors,W,mm,m

class SparseEnergyPattern:
    """Same CAR one-body action as CP.FockPattern, with sparse-symbol assembly.

    Only valid transitions retained by the complete energy window enter. This
    is an implementation speedup; there is no current or Gram compression.
    """
    def __init__(self,states,m,mm):
        self.states=states;self.index={s:i for i,s in enumerate(states)}
        self.bits=[sum(1<<a for a in s) for s in states]
        self.bitindex={b:i for i,b in enumerate(self.bits)}
        self.m=m;self.m_minus=mm;self.n_states=len(states)
    def batch_values(self,amat):
        a=amat.numpy();rows=[];cols=[];values=[]
        nz={b:np.flatnonzero(a[:,b]) for b in range(self.m)}
        for j,bits in enumerate(self.bits):
            for b in self.states[j]:
                rest=bits^(1<<b);s1=(bits&((1<<b)-1)).bit_count()
                for p in nz[b]:
                    p=int(p)
                    if rest&(1<<p):continue
                    i=self.bitindex.get(rest|(1<<p))
                    if i is None:continue
                    s2=(rest&((1<<p)-1)).bit_count()
                    rows.append(i);cols.append(j);values.append((-1)**(s1+s2)*a[p,b])
        shift=-np.trace(a[:self.m_minus,:self.m_minus])
        if shift:
            rows.extend(range(self.n_states));cols.extend(range(self.n_states));values.extend([shift]*self.n_states)
        return coo_matrix((values,(rows,cols)),shape=(self.n_states,self.n_states)).tocsr()
    def apply_batch(self,op,src):
        return torch.from_numpy(op@src.numpy())

def main():
    D=int(sys.argv[1]) if len(sys.argv)>1 else 3
    names=sys.argv[2:] or ['su2_3','su3_2']
    start=time.perf_counter();states,sectors,W,mm,m=energy_states(D)
    pattern=SparseEnergyPattern(states,m,mm);q=torch.eye(m,dtype=torch.float64)
    report={'depth':D,'width':W,'Fock_dimension':len(states),'grade_counts':{str(n):sum(s[-1]==n for s in sectors) for n in range(D+1)},'sides':{},'scope':'complete original CAR excitation-Fock realization; actual Riesz polynomials; no KZ imputation'}
    print(json.dumps({k:v for k,v in report.items() if k!='sides'}),flush=True)
    for name in names:
        t0=time.perf_counter();print('BUILD_TASK '+name,flush=True)
        r=ReducedTask(name,8 if name=='su2_3' else 6,6,depth=D)
        ref=CP.Reference(W,r.task.alg.n)
        syms=CP.compressed_symbols(ref,q,r.task.gmats,[-p for p in range(1,D+1)])
        operators={key:pattern.batch_values(a) for key,a in syms.items()}
        arrays={'depth':D,'width':W,'sectors_json':json.dumps(sectors),'labels_json':json.dumps([x[0] for x in r.task.channels])}
        records=[]
        for ci,(label,_) in enumerate(r.task.channels):
            prim=CP.primary_states(pattern,q,ref,r.task.primary_pairs[label])
            G0=torch.stack(prim)@torch.stack(prim).T;target=r.blocks[label].module.gram(0)
            prim=[v*np.sqrt(target[0,0]/float(G0[0,0])) for v in prim];cache={}
            arrays[f'c{ci}_alpha']=float(r.task.alphas[label]);phi=r.task.phi[label].numpy();arrays[f'c{ci}_phi']=phi
            alpha=float(r.task.alphas[label]);r0=r.kz['residue_0'];r1=r.kz['residue_1']
            v0=phi@r.blocks[label].tensors[0].reshape(-1).real
            coefficients=[v0];run=v0.astype(complex).copy()
            for n in range(1,D+1):
                v=np.linalg.solve(r0-(alpha+n)*np.eye(2),r1@run)
                coefficients.append(v);run+=v
            for n in range(D+1):
                mod=r.blocks[label].module;S=CP.module_states(pattern,operators,mod.basis[n],prim,cache).numpy()
                G=mod.gram(n);L=r.lifts[label][n];N=r.nulls[label][n];gp=L@L.T
                ket=S.T@gp@r.c[label][n];bra=S.T@gp@r.d[label][n]
                arrays[f'c{ci}_n{n}_ket']=ket;arrays[f'c{ci}_n{n}_bra']=bra
                coeff=phi@(bra.T@ket).ravel();arrays[f'c{ci}_n{n}_CAR_coefficient']=coeff
                gerr=float(np.max(abs(S@S.T-G)))
                null=float(np.linalg.norm(S.T@N)) if N.size else 0.
                serr=float(np.max(abs(bra.T@ket-r.d[label][n].T@gp@r.c[label][n])))
                cerr=float(np.max(abs(coeff-coefficients[n])))
                row={'channel':label,'grade':n,'PBW_dimension':len(G),'physical_rank':L.shape[1],
                     'Fock_Gram_max_error':gerr,'physical_null_norm':null,'Riesz_sewing_max_error':serr,
                     'independent_KZ_Frobenius_coefficient_max_error':cerr,
                     'active_ket_states':int((np.max(abs(ket),axis=1)>1e-12).sum()),
                     'active_bra_states':int((np.max(abs(bra),axis=1)>1e-12).sum()),
                     'max_total_charged_polynomial_degree':max((len(h)+len(p) for h,p,s,g in sectors if g==n),default=0)}
                records.append(row);print(name+' '+json.dumps(row),flush=True)
                assert gerr<1e-7 and null<1e-7 and serr<1e-8 and cerr<1e-8,row
        p=ROOT/(name+f'_grade{D}_physical_capability.npz');np.savez_compressed(p,**arrays)
        report['sides'][name]={'records':records,'seconds':time.perf_counter()-t0,'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
        (ROOT/f'GRADE{D}_PHYSICAL_RESULTS.json').write_text(json.dumps(report,indent=2)+'\n')
        print('SAVED '+str(p),flush=True)
    report['elapsed_seconds']=time.perf_counter()-start
    (ROOT/f'GRADE{D}_PHYSICAL_RESULTS.json').write_text(json.dumps(report,indent=2)+'\n')
    print('COMPLETE '+json.dumps({'seconds':report['elapsed_seconds']}),flush=True)

if __name__=='__main__':main()

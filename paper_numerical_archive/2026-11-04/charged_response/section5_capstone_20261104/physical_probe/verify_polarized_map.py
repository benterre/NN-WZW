"""Independent small exact-Fock CAR/phase certificate and block-gauge fixture."""
from pathlib import Path
import itertools,json
import numpy as np
from polarized_fock_probe import energy_states,compress_matrix
ROOT=Path(__file__).resolve().parent

def creators(m):
    arrays=[]
    for j in range(m):
        a=np.zeros((2**m,2**m))
        for b in range(2**m):
            if not (b>>j)&1:
                sign=(-1)**sum((b>>k)&1 for k in range(j));a[b|(1<<j),b]=sign
        arrays.append(a)
    return arrays

def main():
    a=creators(4);rng=np.random.default_rng(552291);h=rng.normal(size=2);h/=np.linalg.norm(h);p=rng.normal(size=2);p/=np.linalg.norm(p)
    # Quasiparticle hole creation is physical electron annihilation.
    bs=[sum(h[j]*a[j].T for j in range(2)),sum(p[j]*a[j+2] for j in range(2))]
    eye=np.eye(16);car=max(float(np.max(abs(bs[i].T@bs[j]+bs[j]@bs[i].T-(eye if i==j else 0)))) for i in range(2) for j in range(2))
    vacuum=np.zeros(16);vacuum[3]=1.;V=np.zeros((16,4))
    for b in range(4):
        v=vacuum.copy()
        for j in reversed([j for j in range(2) if (b>>j)&1]):v=bs[j]@v
        V[:,b]=v
    T=np.zeros((4,16))
    for b in range(16):
        occ={j for j in range(4) if (b>>j)&1};H=tuple(j for j in range(2) if j not in occ);P=tuple(j-2 for j in range(2,4) if j in occ)
        state={0,1};sign=1
        for typ,j in reversed([('h',j) for j in H]+[('p',2+j) for j in P]):
            sign*=(-1)**sum(k<j for k in state)
            state.remove(j) if typ=='h' else state.add(j)
        for out in range(4):
            ho=tuple([0] if out&1 else []);po=tuple([0] if out&2 else [])
            if len(H)!=len(ho) or len(P)!=len(po):continue
            dh=np.linalg.det(h[:,None][np.ix_(H,ho)]) if H else 1.;dp=np.linalg.det(p[:,None][np.ix_(P,po)]) if P else 1.
            T[out,b]=sign*dh*dp
    phase=float(np.max(abs(T-V.T)))
    states,sectors,W,mm,m=energy_states(2);Uh=np.linalg.qr(rng.normal(size=(mm,6)))[0];Up=np.linalg.qr(rng.normal(size=(mm,6)))[0];Oh=np.linalg.qr(rng.normal(size=(6,6)))[0];Op=np.linalg.qr(rng.normal(size=(6,6)))[0]
    t=compress_matrix(Uh,Up,sectors,2);rot=compress_matrix(Uh@Oh,Up@Op,sectors,2)
    probes=rng.normal(size=(len(states),3));gauge=float(np.max(abs((t@probes).T@(t@probes)-(rot@probes).T@(rot@probes))))
    result={'supplementary_post_pilot_verification':True,'retained_full_quasiparticle_CAR_max':car,'Fock_isometry_max':float(np.max(abs(V.T@V-np.eye(4)))),'exterior_phase_vs_explicit_electron_Fock_map_max':phase,'hole_particle_block_gauge_inner_product_max':gauge}
    assert car<1e-12 and phase<1e-12 and gauge<1e-10
    (ROOT/'POLARIZED_MAP_CERTIFICATE.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()

"""Independent finite-neural parent row/column transposition check.

This is an identity of actual charge-balanced Fourier--Berezin polynomials.
It does not identify either projected amplitude with an individual KZ block.
"""
from pathlib import Path
import sys,itertools,json
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'construction'))
import finite_probe as F

PAIRS=list(itertools.combinations(range(6),2)); INDEX={p:i for i,p in enumerate(PAIRS)}
SOURCE_INDICES=[(0,3,14,5),(0,4,5,13)]

def sign(seq):
    return (-1)**sum(seq[i]>seq[j] for i in range(len(seq)) for j in range(i+1,len(seq)))

def channel_projectors(N,K):
    embedding=np.zeros((36,15))
    for c,(a,b) in enumerate(PAIRS):
        embedding[6*a+b,c]=1/np.sqrt(2);embedding[6*b+a,c]=-1/np.sqrt(2)
    row_swap=np.zeros((36,36))
    for a,b in itertools.product(range(6),repeat=2):
        ia,ca=divmod(a,K);ib,cb=divmod(b,K)
        row_swap[6*(ib*K+ca)+(ia*K+cb),6*a+b]=1
    sr=embedding.T@row_swap@embedding
    plus=(np.eye(15)+sr)/2;minus=(np.eye(15)-sr)/2
    for p in [plus,minus]:p[abs(p)<1e-12]=0
    return plus,minus

def probe_terms(projector):
    terms=[]
    for a,c in zip(*np.where(abs(projector)>1e-12)):
        ac,cc=PAIRS[a],PAIRS[c];comp=tuple(i for i in range(6) if i not in cc)
        terms.append((projector[a,c]*sign(cc+comp),ac+comp))
    return terms

def raw_response(kernel,indices,N,K,external_sym):
    """Rows=two raw external readouts; columns=canonical +/- background probes."""
    projectors=channel_projectors(N,K);external=projectors[external_sym]
    spatial=np.asarray(kernel)[[0,0,1,1,1,1]][:,[0,1,2,2,3,3]]
    result=np.zeros((len(indices),2),complex)
    for j,(u,v,c,d) in enumerate(indices):
        for raw_c in np.flatnonzero(external[:,c]):
            for raw_d in np.flatnonzero(external[:,d]):
                channels=np.array((u,v)+PAIRS[raw_c]+PAIRS[raw_d])
                weight=external[raw_c,c]*external[raw_d,d]
                for mu,projector in enumerate(projectors):
                    for coefficient,negative in probe_terms(projector):
                        matrix=(np.asarray(negative)[:,None]==channels[None,:])*spatial
                        # Six negative fields followed by six positive fields.
                        result[j,mu]-=weight*coefficient*np.linalg.det(matrix)
    return result

PERM=tuple(2*(i%3)+i//3 for i in range(6))
DET_PERM=sign(PERM)
TARGET_INDICES=[];EXTERNAL_SIGNS=[]
for u,v,c,d in SOURCE_INDICES:
    pc=tuple(PERM[i] for i in PAIRS[c]);pd=tuple(PERM[i] for i in PAIRS[d])
    TARGET_INDICES.append((PERM[u],PERM[v],INDEX[tuple(sorted(pc))],INDEX[tuple(sorted(pd))]))
    EXTERNAL_SIGNS.append(sign(pc)*sign(pd))
EXTERNAL_SIGNS=np.asarray(EXTERNAL_SIGNS)
SWAP=np.array([[0.,1.],[1.,0.]])

def source_response(pool,zs,y0=-.43+.27j,y1=.31+.46j):
    k=F.conditional_kernel(np.array([y0,y1])[:,None],np.asarray(zs)[None,:],pool)
    return raw_response(k,SOURCE_INDICES,2,3,0)

def target_response(pool,zs,y0=-.43+.27j,y1=.31+.46j):
    k=F.conditional_kernel(np.array([y0,y1])[:,None],np.asarray(zs)[None,:],pool)
    # Physical q2 legs are row-antisymmetric in the transposed 3x2 array.
    return raw_response(k,TARGET_INDICES,3,2,1)

def fixture():
    rows=[]
    pp,pm=channel_projectors(2,3);qp,qm=channel_projectors(3,2)
    wedge=np.zeros((15,15))
    for j,p in enumerate(PAIRS):
        transformed=tuple(PERM[i] for i in p)
        wedge[INDEX[tuple(sorted(transformed))],j]=sign(transformed)
    project_error=max(float(abs(wedge@pp@wedge.T-qm).max()),float(abs(wedge@pm@wedge.T-qp).max()))
    for L in [4,16,64]:
        pool=F.sample_frequencies(L,704100+L)
        for x in [.17,.37,.63,.83]:
            zs=[0.,x,1.,1.6+.2j]
            s=source_response(pool,zs);t=target_response(pool,zs)
            expected=DET_PERM*np.diag(EXTERNAL_SIGNS)@s@SWAP
            discrepancy=float(abs(t-expected).max());scale=max(float(abs(s).max()),1e-30)
            assert discrepancy<1e-10*max(1.,scale)
            beta=np.array([.37,-.81]);target_beta=DET_PERM*SWAP@beta
            # Covariant target readout phases are included explicitly.
            scalar_error=float(abs(np.diag(EXTERNAL_SIGNS)@t@target_beta-s@beta).max())
            assert scalar_error<1e-10*max(1.,scale)
            rows.append(dict(L=L,x=x,source_singular_values=np.linalg.svd(s,compute_uv=False).tolist(),
                             direct_target_minus_transformed_source_max=discrepancy,
                             relative_discrepancy=discrepancy/scale,prepared_readout_error=scalar_error))
    # Independent implementation agrees with construction API at one fixture.
    pool=F.sample_frequencies(16,704116);zs=[0.,.37,1.,1.6+.2j]
    api=F.selected_response(pool,zs,SOURCE_INDICES).T
    direct=source_response(pool,zs)
    api_error=float(abs(api-direct).max());assert api_error<1e-10
    result=dict(status='PASS',scope='actual finite-neural charge-balanced parent amplitudes; NOT individual KZ blocks',
                source_shape=[2,3],target_shape=[3,2],channel_permutation=PERM,orientation_sign=DET_PERM,
                source_external_indices=SOURCE_INDICES,target_external_indices=TARGET_INDICES,
                external_wedge_signs=EXTERNAL_SIGNS.tolist(),probe_coefficient_map='beta_target=det(channel_permutation)*swap(beta_source)',
                projector_duality_max_error=project_error,independent_contraction_vs_construction_API_max=api_error,rows=rows)
    (ROOT/'NATIVE_CHANNEL_DUALITY.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':
    result=fixture();print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))

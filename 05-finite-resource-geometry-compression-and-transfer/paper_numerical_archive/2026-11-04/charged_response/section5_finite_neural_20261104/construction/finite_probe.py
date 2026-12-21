"""Unwhitened actual Fourier--Berezin six-charge probes, N=2,K=3.

B_mu(h,g)=sum_{A,C in wedge^2 E}P_mu[A,C] eps(C,C^c)
             psi_A(h) psi_{C^c}(g), h=f(y0),g=f(y1).
Every coefficient is a fixed channel tensor. No frequency inverse or KZ value
enters this probe. Negative fields are ordered first, positive fields second.
"""
from pathlib import Path
import itertools
import numpy as np

PAIRS=list(itertools.combinations(range(6),2))
PAIR_INDEX={v:i for i,v in enumerate(PAIRS)}

def permutation_sign(seq):
    return (-1)**sum(seq[i]>seq[j] for i in range(len(seq)) for j in range(i+1,len(seq)))

def projectors():
    wedge=np.zeros((36,15))
    for k,(i,j) in enumerate(PAIRS):
        wedge[6*i+j,k]=1/np.sqrt(2);wedge[6*j+i,k]=-1/np.sqrt(2)
    row_swap=np.zeros((36,36))
    for a,b in itertools.product(range(6),repeat=2):
        ia,ca=divmod(a,3);ib,cb=divmod(b,3)
        row_swap[6*(3*ib+ca)+(3*ia+cb),6*a+b]=1
    sr=wedge.T@row_swap@wedge
    plus=(np.eye(15)+sr)/2;minus=(np.eye(15)-sr)/2
    plus[np.abs(plus)<1e-14]=0;minus[np.abs(minus)<1e-14]=0
    assert np.linalg.norm(plus@plus-plus)<1e-12
    assert np.linalg.matrix_rank(plus)==9 and np.linalg.matrix_rank(minus)==6
    return plus,minus

PPLUS,PMINUS=projectors()

def probe_terms(projector):
    terms=[]
    for ai,ci in zip(*np.where(np.abs(projector)>1e-14)):
        A,C=PAIRS[ai],PAIRS[ci]
        comp=tuple(i for i in range(6) if i not in C)
        coefficient=float(projector[ai,ci])*permutation_sign(C+comp)
        terms.append((coefficient,A+comp))
    return terms

TERMS=[probe_terms(PPLUS),probe_terms(PMINUS)]

def sample_frequencies(L,seed,lo=.2,hi=3.,eps=.3):
    """alpha=1/2: radial probability proportional exp(-eps p)."""
    rng=np.random.default_rng(seed)
    p=-np.log(np.exp(-eps*lo)-rng.random(L)*(np.exp(-eps*lo)-np.exp(-eps*hi)))/eps
    phi=rng.uniform(0,2*np.pi,L)
    return {'p':p,'phi':phi,'Z':(np.exp(-eps*lo)-np.exp(-eps*hi))/eps,
            'alpha':.5,'epsilon':eps,'lo':lo,'hi':hi,'L':L,'seed':seed}

def feature_vector(z,pool):
    p,phi=np.asarray(pool['p']),np.asarray(pool['phi']);W=p*np.exp(1j*phi)
    theta=2*np.real(W*z)
    pref=np.exp(1j*np.pi/4)*np.sqrt(pool['Z']/len(p))*p**(-pool['alpha'])*np.sqrt(2*W)
    return np.column_stack([pref*np.cos(theta),pref*1j*np.sin(theta)]).ravel()

def conditional_kernel(z,w,pool):
    """Exactly f(z)^T J f(w), not an ensemble-mean Wick replacement."""
    z,w=np.asarray(z),np.asarray(w);p,phi=np.asarray(pool['p']),np.asarray(pool['phi'])
    W=p*np.exp(1j*phi)
    phase=2*np.real(W*(z[...,None]-w[...,None]))
    return 2*pool['Z']/len(p)*np.sum(p**(-2*pool['alpha'])*W*np.sin(phase),axis=-1)

# All fixed raw external basis readouts in E x E x wedge²E x wedge²E.
_choices=np.array(list(itertools.product(range(6),range(6),range(15),range(15))))
EXTERNAL_CHANNELS=np.column_stack([_choices[:,:2],
    np.array(PAIRS)[_choices[:,2]],np.array(PAIRS)[_choices[:,3]]])

def response_tensor_from_kernel(kernel2x4,project_external=True):
    """Returns [2,6,6,15,15], B+ and B- amplitudes at externalcharges1,1,2,2.

    Two negative fields at h, four at g. Positive positions z1,z2,z3,z3,z4,z4.
    The factor (-1)^15=-1 converts det of mixed contractions to orderedPfaffian.
    External q2 channel tensors are projected to (3,bar3) if requested.
    """
    k=np.asarray(kernel2x4)[:,[0,1,2,2,3,3]]
    spatial=k[[0,0,1,1,1,1],:]
    result=[]
    for terms in TERMS:
        total=np.zeros(len(EXTERNAL_CHANNELS),complex)
        for coefficient,negative in terms:
            matching=np.array(negative)[None,:,None]==EXTERNAL_CHANNELS[:,None,:]
            matrices=matching*spatial[None,:,:]
            total-=coefficient*np.linalg.det(matrices)
        total=total.reshape(6,6,15,15)
        if project_external:
            total=np.einsum('uvab,ac,bd->uvcd',total,PPLUS,PPLUS,optimize=True)
        result.append(total)
    return np.array(result)

def response_tensor(pool,zs,y0=-.43+.27j,y1=.31+.46j,project_external=True):
    ys=np.array([y0,y1])
    kernel=conditional_kernel(ys[:,None],np.asarray(zs)[None,:],pool)
    return response_tensor_from_kernel(kernel,project_external)

def selected_response(pool,zs,indices,y0=-.43+.27j,y1=.31+.46j):
    """Two-column response matrix using fixed raw basis indices (u,v,p3,p4)."""
    full=response_tensor(pool,zs,y0,y1)
    return np.array([[full[(mu,)+tuple(index)] for index in indices] for mu in range(2)])

FROZEN_EXTERNAL_INDICES=((0,3,14,5),(0,4,5,13))
FROZEN_Y0=-.43+.27j
FROZEN_Y1=.31+.46j

def response_matrix_from_kernel(kernel2x4,indices=FROZEN_EXTERNAL_INDICES):
    """Fast exact two-readout map, supports arbitrary leading batch dimensions.

    Frozen external q2 readouts lie wholly within PPLUS, and each column uses
    all six distinct channels. Thus only diagonal A=C probe terms survive.
    This is algebraic sparsity, not a fitted normalization or kernel inverse.
    """
    k=np.asarray(kernel2x4);outputs=[]
    for u,v,p3,p4 in indices:
        channels=(u,v)+PAIRS[p3]+PAIRS[p4]
        assert len(set(channels))==6
        assert abs(PPLUS[p3,p3]-1)<1e-12 and abs(PPLUS[p4,p4]-1)<1e-12
        positions={c:i for i,c in enumerate(channels)}
        insertion=[0,1,2,2,3,3]
        amplitude=[]
        for projector in [PPLUS,PMINUS]:
            total=np.zeros(k.shape[:-2],complex)
            for ai,A in enumerate(PAIRS):
                if abs(projector[ai,ai])<1e-14:continue
                term=np.ones(k.shape[:-2],complex)
                for channel in range(6):
                    term*=k[...,0 if channel in A else 1,insertion[positions[channel]]]
                total-=permutation_sign(channels)*projector[ai,ai]*term
            amplitude.append(total)
        outputs.append(np.stack(amplitude,axis=-1))
    return np.swapaxes(np.stack(outputs,axis=-2),-1,-2)

def response_matrix(pool,zs,y0=FROZEN_Y0,y1=FROZEN_Y1):
    """Rows = actual B+/B- coefficients; columns = frozen finite-neural readouts."""
    k=conditional_kernel(np.array([y0,y1])[:,None],np.asarray(zs)[None,:],pool)
    return response_matrix_from_kernel(k)

def polynomial_coefficients():
    """Actual degree6polynomials in two evaluation-mode banks, no W dependence."""
    output=[]
    for terms in TERMS:
        coefficients={}
        for c,channels in terms:
            generators=tuple([channels[0],channels[1]]+[6+x for x in channels[2:]])
            key=tuple(sorted(generators));sign=permutation_sign(generators)
            coefficients[key]=coefficients.get(key,0.)+c*sign
        output.append(coefficients)
    keys=sorted(set(output[0])|set(output[1]))
    return keys,np.array([[d.get(k,0.) for k in keys] for d in output])

def pfaffian(a):
    """Recursive reference fixture (12x12 at most), independent of determinant."""
    a=np.asarray(a)
    if len(a)==0:return 1.
    return sum((-1)**(j+1)*a[0,j]*pfaffian(np.delete(np.delete(a,[0,j],axis=0),[0,j],axis=1)) for j in range(1,len(a)))

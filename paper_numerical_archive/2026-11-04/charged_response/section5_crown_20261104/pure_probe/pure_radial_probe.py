"""Pure charged probes with one fixed ket/bra, actual neural radial evaluation.

The seven-rotation estimator equals the original isotropic frequency ensemble
expectation; at a fixed bank it removes cross-grade fluctuations. It is not
called a bare pointwise four-point function or exact finite-L KZ solution.
"""
from pathlib import Path
import sys,json,itertools,hashlib,datetime,time
import numpy as np
from scipy.special import jv

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]
FINITE=PROJECT/'section5_finite_neural_20261104'
sys.path.insert(0,str(FINITE/'construction'))
from finite_probe import sample_frequencies
sys.path.insert(0,str(FINITE/'inputs/vendor'))
from nnwzw.blocks import kz,transport

def sign(values):return (-1)**sum(values[i]>values[j] for i in range(len(values)) for j in range(i+1,len(values)))

def systems():
    a=kz.kz_system([kz.su2_generators(1)]*2+[kz.su2_generators(2)]*2,[2,2,3,3],5.)
    b=kz.kz_system([kz.su3_generators(False)]*2+[kz.su3_generators(True)]*2,[3,3,3,3],5.)
    return a,b,np.asarray(transport.solve_pairing(a,b)['P']).real

def compounds(gamma):
    W=len(gamma);result=[np.ones((1,1),complex)]
    for q in range(1,W+1):
        choices=np.array(list(itertools.combinations(range(W),q)),int)
        blocks=gamma[choices[:,None,:,None],choices[None,:,None,:]]
        result.append(np.linalg.det(blocks))
    return result

class FockPairing:
    def __init__(self,sectors,vectors,W,tol=1e-12):
        self.W=W;self.sectors=sectors;self.vectors=vectors
        self.active=np.where(np.max(abs(vectors),axis=1)>tol)[0]
        self.groups=[];grouped={}
        choices={q:{t:i for i,t in enumerate(itertools.combinations(range(W),q))} for q in range(W+1)}
        for i in self.active:
            h,p,s,g=sectors[i]
            hkeys=[(v%6,W-1-v//6) for v in h];pkeys=[(v%6,v//6) for v in p]
            phase=s*sign(hkeys)*sign(pkeys)
            hc=tuple(sum(v[0]==f for v in hkeys) for f in range(6));pc=tuple(sum(v[0]==f for v in pkeys) for f in range(6))
            codes=[choices[q][tuple(sorted(k for f,k in keys if f==flavour))] for keys,counts in [(hkeys,hc),(pkeys,pc)] for flavour,q in enumerate(counts)]
            grouped.setdefault((hc,pc),[]).append((i,phase,codes,g))
        for counts,values in grouped.items():
            ids=np.array([v[0] for v in values]);phase=np.array([v[1] for v in values]);codes=np.array([v[2] for v in values]);grade=np.array([v[3] for v in values])
            self.groups.append((ids,phase,codes,grade,counts[0]+counts[1]))

    def basis_gram(self,gamma,grade_project=False):
        comp=compounds(gamma);out=np.zeros((self.vectors.shape[1],self.vectors.shape[1]),complex)
        for ids,phase,codes,grade,counts in self.groups:
            gram=phase[:,None]*phase[None,:]
            gram=gram.astype(complex)
            for f,q in enumerate(counts):
                if q:gram*=comp[q][codes[:,f,None],codes[None,:,f]]
            if grade_project:gram*=grade[:,None]==grade[None,:]
            v=self.vectors[ids]
            out+=v.T@gram@v
        return out

class PureProbe:
    def __init__(self,side,D=3,x0=.2):
        self.side=side
        cap=np.load(ROOT.parent/'audit'/f'{side}_grade3_physical_capability.npz',allow_pickle=False)
        self.sectors=json.loads(str(cap['sectors_json']));self.W=int(cap['width']);self.D=int(cap['depth']);self.labels=json.loads(str(cap['labels_json']))
        assert self.D==D
        self.cf=[];self.alphas=[];ketbasis=[];brabasis=[];self.support_info=[]
        for ci,label in enumerate(self.labels):
            self.alphas.append(float(cap[f'c{ci}_alpha']));phi=cap[f'c{ci}_phi'];coeff=[]
            a=np.random.default_rng(720010+ci).normal(size=cap[f'c{ci}_n0_ket'].shape[1])
            b=np.random.default_rng(720020+ci).normal(size=cap[f'c{ci}_n0_bra'].shape[1])
            for n in range(D+1):
                U=cap[f'c{ci}_n{n}_ket'];V=cap[f'c{ci}_n{n}_bra']
                coeff.append(phi@(V.T@U).reshape(-1))
                u=U@a;v=V@b;un=np.linalg.norm(u);vn=np.linalg.norm(v)
                if min(un,vn)<1e-12:raise ValueError('Fixed public polarization gives zero state; do not resample silently.')
                ketbasis.append(u/un);brabasis.append(v/vn)
                self.support_info.append(dict(channel=label,grade=n,ket_norm=un,bra_norm=vn))
            self.cf.append(coeff)
        self.cf=np.array(self.cf);self.alphas=np.array(self.alphas)
        self.kets=np.stack(ketbasis,axis=1);self.bras=np.stack(brabasis,axis=1)
        assert abs(self.kets.T@self.kets-np.eye(len(ketbasis))).max()<1e-10
        assert abs(self.bras.T@self.bras-np.eye(len(brabasis))).max()<1e-10
        self.normalizer=np.linalg.inv(self.reference_matrix([x0])[0]);self.N=2*(D+1)
        self.ketpair=FockPairing(self.sectors,self.kets,self.W)
        self.brapair=FockPairing(self.sectors,self.bras,self.W)
        self.x0=x0

    def reference_matrix(self,xs):
        raw=np.stack([np.array([[x**(alpha+n) for n in range(self.D+1)] for x in xs])@cf for alpha,cf in zip(self.alphas,self.cf)])
        return raw.transpose(1,2,0)

    def Uref(self,xs):return self.reference_matrix(xs)@self.normalizer

    def public_sensor(self,role,pairing=None):
        matrices=self.Uref([.1,.4]);options=[]
        for angle in np.arange(128)*np.pi/128:
            v=np.array([np.cos(angle),np.sin(angle)])
            H=np.einsum('nij,j->ni',matrices,v) if role=='source' else np.einsum('i,nij,jk->nk',v,matrices,np.linalg.inv(pairing))
            s=np.linalg.svd(H,compute_uv=False);options.append((float(s[-1]/s[0]),angle,v,s))
        score,angle,v,s=max(options,key=lambda t:t[0])
        return v,dict(role=role,angle=float(angle),condition=float(s[0]/s[-1]),sensor_nodes=[.1,.4],selection='maximize publicCARreference observability min/max singular value on128unitangles; no preparation or native outcomes used')

    def source_basis(self,v):
        r=self.normalizer@v
        # Unknown coherent bra coefficients on unit fixed-ket block states.
        B=np.array([self.cf[ci,n]*r[ci] for ci in range(2) for n in range(self.D+1)])*np.sqrt(self.N)
        K=np.ones(self.N)/np.sqrt(self.N)
        return B,K

    def target_basis(self,w,pairing):
        r=self.normalizer@np.linalg.inv(pairing)
        T=np.array([(w@self.cf[ci,n])*r[ci] for ci in range(2) for n in range(self.D+1)])*np.sqrt(self.N)
        Q=np.ones(self.N)/np.sqrt(self.N)
        return Q,T

    def powers(self,x):return np.array([x**(self.alphas[ci]+n) for ci in range(2) for n in range(self.D+1)])

    def source(self,gamma,x,v,project=False):
        B,K=self.source_basis(v);G=self.ketpair.basis_gram(gamma,project)
        return B.T@G@(self.powers(x)*K)

    def target(self,gamma,x,w,pairing,project=False):
        Q,T=self.target_basis(w,pairing);G=self.brapair.basis_gram(gamma,project)
        return Q@G@(self.powers(x)[:,None]*T)

class RadialBank:
    def __init__(self,L,seed,W=4,R=1.,slope=2.,epsilon=.02,upper=400.):
        self.pool=sample_frequencies(L,seed,lo=.001,hi=upper,eps=epsilon)
        self.W=W;self.R=R;self.slope=slope
        p=self.pool['p'];phi=self.pool['phi']
        self.outer={n:jv(n,2*p*R) for n in range(1,W+1)}
        self.phase={d:np.exp(1j*d*phi) for d in range(-W,W+1,2)}

    def gamma(self,x):
        p=self.pool['p'];Z=self.pool['Z'];S=self.slope*x;R=self.R
        if not S<R:raise ValueError('Radial ordering requires slope*x<R')
        inner={k:jv(1-k,2*p*S) for k in range(1,self.W+1)}
        g=np.zeros((self.W,self.W),complex)
        for n in range(1,self.W+1):
            for k in range(1,self.W+1):
                if (n-k)%2:continue
                g[n-1,k-1]=-2*((-1)**n)*Z*(1j**(n-k))*R**n*S**(1-k)*np.mean(self.outer[n]*inner[k]*self.phase[k-n])
        return g

def fixture():
    start=time.perf_counter();a,b,p=systems();x0=.2;f0=x0**(1/6)*(1-x0)**(1/3);P0=f0*p
    probes={side:PureProbe(side) for side in ['su2_3','su3_2']};rows=[];metadata=[]
    for label,s,t,pair in [('A_to_B',probes['su2_3'],probes['su3_2'],P0),('B_to_A',probes['su3_2'],probes['su2_3'],P0.T)]:
        v,sv=s.public_sensor('source');w,sw=t.public_sensor('target',pair)
        metadata.append(dict(direction=label,source_sensor=sv,target_sensor=sw,source_v=v.tolist(),target_w=w.tolist()))
        for x in [.1,.2,.3,.4]:
            src=s.source(np.eye(4),x,v);tgt=t.target(np.eye(4),x,w,pair)
            expected_s=s.Uref([x])[0]@v;expected_t=w@t.Uref([x])[0]@np.linalg.inv(pair)
            rows.append(dict(direction=label,x=x,source_pure_reference_error=float(abs(src-expected_s).max()),target_pure_reference_error=float(abs(tgt-expected_t).max())))
            assert max(rows[-1]['source_pure_reference_error'],rows[-1]['target_pure_reference_error'])<1e-10
    # Raw finite conditional cross-grade coherence is compared with explicit
    # seven-frequency rotations, then with the fast grade projector.
    bank=RadialBank(4096,720101);g=bank.gamma(.25);q=probes['su2_3'];v,_=q.public_sensor('source')
    raw=q.source(g,.25,v);projected=q.source(g,.25,v,True);rotated=[]
    for theta in np.arange(7)*2*np.pi/7:
        phases=np.exp(1j*theta*(np.arange(4)[None,:]-np.arange(4)[:,None]))
        rotated.append(q.source(g*phases,.25,v))
    rotation_error=float(abs(np.mean(rotated,axis=0)-projected).max());assert rotation_error<1e-10
    report=dict(status='PURE_CHARGED_FIXED_KET_REFERENCE_REALIZATION_VERIFIED',grade=3,
                one_fixed_source_ket=True,one_fixed_target_bra=True,source_unknown='coherent linear combination of two actual charged bra polynomials',
                target_unknown='coherent linear combination of two actual charged ket polynomials',
                reference_matching='fixedphysicalWard/Rieszcoefficients only, not KZvaluefit',
                radial_rule='each elementary ket field evaluated atS=2x and multiplied by its weight1/2 dilationJacobian; totalfreegrade n+1; knownchannel spectator/external factor x^(alphaλ-1)',
                no_exact_conformal_covariance_claim='finite Fourierfeatures are not exactlyprimary; radial evaluation produces actual x-dependentGamma, not fixedcoefficientsreweighted',
                rotation_estimator='7-point globalfrequency-angle RaoBlackwell average; unbiased for original isotropic frequencylaw and eliminates crossgrades<=3 perbank. Each summand uses pure charged bra/ket.',
                conditional_raw_response=[raw.real.tolist(),raw.imag.tolist()],rotation_projected_response=[projected.real.tolist(),projected.imag.tolist()],rotation_average_max_error=rotation_error,
                metadata=metadata,rows=rows,elapsed_seconds=time.perf_counter()-start)
    (ROOT/'PURE_PROBE_FIXTURE.json').write_text(json.dumps(report,indent=2)+'\n')
    # Source and target polynomial block coefficients are compact. Their actual
    # physical Fock states are exported for independent reconstruction.
    export={}
    for side,q in probes.items():
        export[side+'_ket_unit_blocks']=q.kets;export[side+'_bra_unit_blocks']=q.bras
        export[side+'_CAR_coefficients']=q.cf;export[side+'_normalizer']=q.normalizer;export[side+'_alphas']=q.alphas
    export.update(P=p,P0=P0)
    np.savez(ROOT/'PURE_PHYSICAL_STATES.npz',**export)
    print(json.dumps(report,indent=2))
    return probes,metadata

if __name__=='__main__':fixture()

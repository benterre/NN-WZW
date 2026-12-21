"""Actual angular Fourier--Berezin substitution into finite-grade Fock probes.

No whitening and no positive Gram is imposed. The empirical cross-radius pairing
is computed from the stated Bessel neural features and can be complex/nonpositive.
Physical Riesz states define conditional-Wick-ordered charged polynomials.
"""
from pathlib import Path
import sys,json,itertools,time
import numpy as np
from scipy.special import jv
from scipy.integrate import quad

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'construction'))
from finite_probe import sample_frequencies
REFERENCE=ROOT.parents[1]/'section5_capstone_20261104/physical_probe'

def empirical_modes(pool,mode_count=3,R=1.,S=.5):
    """bra n>=1 outer R; ket m=1-k<=0 inner S, including radial rescalings."""
    p=np.asarray(pool['p']);phi=np.asarray(pool['phi']);Z=pool['Z'];L=len(p)
    result=np.zeros((mode_count,mode_count),complex)
    for ni in range(mode_count):
        n=ni+1
        for ki in range(mode_count):
            k=ki+1;m=1-k
            if (n-k)%2:continue
            product=jv(n,2*p*R)*jv(m,2*p*S)
            phase=np.exp(1j*(k-n)*phi)
            result[ni,ki]=-2*((-1)**n)*Z*(1j**(n-k))*R**n*S**(1-k)*np.mean(p**(1-2*pool['alpha'])*product*phase)
    return result

def mean_modes(epsilon,upper,mode_count=3,R=1.,S=.5,lower=.001):
    """Exact angle average and numerical radial integration of same feature law."""
    values=[]
    for n in range(1,mode_count+1):
        integral=quad(lambda p:np.exp(-epsilon*p)*jv(n,2*p*R)*jv(1-n,2*p*S),lower,upper,epsabs=1e-10,epsrel=1e-9,limit=2000)[0]
        values.append(-2*((-1)**n)*R**n*S**(1-n)*integral)
    return np.diag(values).astype(complex)

def sector_groups(sectors):
    groups={}
    for i,(h,p,phase,grade) in enumerate(sectors):
        hc=tuple(sum(a%6==f for a in h) for f in range(6))
        pc=tuple(sum(a%6==f for a in p) for f in range(6))
        groups.setdefault((len(h),hc,pc),[]).append(i)
    return list(groups.values())

def scalar_minor(gamma,a,b,kind,W):
    if not a:return 1.+0j
    n=np.array([W-i//6-1 if kind=='hole' else i//6 for i in a])
    k=np.array([W-i//6-1 if kind=='hole' else i//6 for i in b])
    flav=(np.array(a)%6)[:,None]==(np.array(b)%6)[None,:]
    return np.linalg.det(gamma[n[:,None],k[None,:]]*flav)

class SubstitutedPhysicalProbe:
    def __init__(self,name):
        cap=np.load(REFERENCE/(name+'_physical_capability.npz'))
        self.name=name;self.W=int(cap['width']);self.D=int(cap['depth'])
        self.sectors=json.loads(str(cap['sectors_json']));self.groups=sector_groups(self.sectors)
        self.channels=[]
        for ci,label in enumerate(json.loads(str(cap['labels_json']))):
            entries=[]
            for n in range(self.D+1):
                ket=cap[f'c{ci}_n{n}_ket'];bra=cap[f'c{ci}_n{n}_bra']
                active=np.where(np.maximum(np.max(abs(ket),axis=1),np.max(abs(bra),axis=1))>1e-12)[0]
                entries.append((active,ket[active],bra[active]))
            self.channels.append((label,float(cap[f'c{ci}_alpha']),cap[f'c{ci}_phi'],entries))
        self.reference=self.coefficients(np.eye(self.W))

    def coefficients(self,gamma):
        output={}
        cache={}
        for label,alpha,phi,entries in self.channels:
            coeff=[]
            for active,ket,bra in entries:
                value=np.zeros((bra.shape[1],ket.shape[1]),complex)
                active_set=set(active.tolist());local={v:i for i,v in enumerate(active)}
                for group in self.groups:
                    ids=[v for v in group if v in active_set]
                    if not ids:continue
                    key=tuple(ids)
                    if key not in cache:
                        gram=np.zeros((len(ids),len(ids)),complex)
                        for i,a in enumerate(ids):
                            ha,pa,sa,_=self.sectors[a]
                            for j,b in enumerate(ids):
                                hb,pb,sb,_=self.sectors[b]
                                gram[i,j]=sa*sb*scalar_minor(gamma,ha,hb,'hole',self.W)*scalar_minor(gamma,pa,pb,'particle',self.W)
                        cache[key]=gram
                    select=[local[v] for v in ids]
                    value+=bra[select].T@cache[key]@ket[select]
                coeff.append(phi@value.reshape(-1))
            output[label]=np.stack(coeff)
        return output

    def curve(self,coefficients,xs):
        result=[]
        for label,alpha,phi,entries in self.channels:
            powers=np.array([[x**(alpha+n) for n in range(self.D+1)] for x in xs])
            result.append(powers@coefficients[label])
        return np.stack(result)

def relative(a,b):return float(np.linalg.norm(a-b)/np.linalg.norm(b))

def run():
    start=time.perf_counter();probes=[SubstitutedPhysicalProbe(n) for n in ['su2_3','su3_2']]
    xs=np.linspace(.105,.395,30);rows=[]
    # Fixed regulator/window: width convergence is measured against the regulated
    # Gaussian-mode expectation, not incorrectly against the CAR limit.
    eps=.05;upper=160.;lower=.001;mean=mean_modes(eps,upper)
    baseline={p.name:p.curve(p.coefficients(mean),xs) for p in probes}
    for L in [128,512,2048,8192]:
        for seed in range(4):
            pool=sample_frequencies(L,810300+L+seed,lo=lower,hi=upper,eps=eps)
            gamma=empirical_modes(pool)
            record=dict(L=L,seed=seed,empirical_mode_max_error_to_regulated_mean=float(abs(gamma-mean).max()),seed_channel_pairing_factor=[float((gamma[0,0]**2).real),float((gamma[0,0]**2).imag)],physical=[])
            for probe in probes:
                values=probe.curve(probe.coefficients(gamma),xs)
                record['physical'].append(dict(side=probe.name,relative_to_regulated_Gaussian_reference=relative(values,baseline[probe.name]),relative_to_exact_CAR_finitegrade=relative(values,probe.curve(probe.reference,xs))))
            rows.append(record)
    regulators=[]
    for eps in [.2,.1,.05,.02]:
        gamma=mean_modes(eps,8/eps)
        regulators.append(dict(epsilon=eps,upper=8/eps,mode_diagonal=gamma.diagonal().real.tolist(),physical=[dict(side=p.name,relative_regulated_Gaussian_to_CAR_finitegrade=relative(p.curve(p.coefficients(gamma),xs),p.curve(p.reference,xs))) for p in probes]))
    # Richness is seed-level physical channel orthogonality: two projected
    # charge-two polynomials, each factor Gamma_11^2, without inverse scaling.
    result=dict(status='EXECUTED_ACTUAL_ANGULAR_NEURAL_MODE_SUBSTITUTION',
                scope='conditionally Wickordered finitegrade charged Riesz polynomials built from actual Bessel neural angular modes; no positiveGram or whitening imposed',
                reference='previous exact physical Fock/Riesz vectors at grade<=2, used as fixed polynomial coefficients',
                source_covector_warning='This constructs finitegrade physical matrixelements. It does not prove the old allgrade charge-6 pointfunctional equals an individual KZblock.',
                mode_ordering='bra n>=1 atR1, ket1-k<=0 atS.5, actualradialmodefactors R^n S^(1-k)',
                inner_normal_order='conditionalBerezin Wickordering in each charged polynomial removes all contractions within bra or ket; onlycrossdeterminantsremain',
                charge='particle creation tilde andhole creation psi; netcharge+2 forket, -2 forbra',
                coefficient_support_tolerance=1e-12,
                fixed_regulator=dict(epsilon=.05,lower=lower,upper=160.),regulated_mode_mean_diagonal=mean.diagonal().real.tolist(),
                rows=rows,regulator_sequence=regulators,elapsed_seconds=time.perf_counter()-start)
    (ROOT/'NEURAL_MODE_SUBSTITUTION_RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['rows']},indent=2))

if __name__=='__main__':run()

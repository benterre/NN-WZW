"""Exact combinatorial polynomial extraction from fixed physical Riesz arrays.
No interpolation in Gamma, fit, KZ data, or change to the neural readout.
"""
from pathlib import Path
import sys,json,itertools,time,hashlib
import numpy as np

ROOT=Path(__file__).resolve().parent
IDENT=ROOT.parent/'identification'
sys.path.insert(0,str(IDENT))
from neural_mode_substitution import SubstitutedPhysicalProbe

VARIABLES=((0,0),(0,2),(1,1),(2,0),(2,2))
VAR_INDEX={p:i for i,p in enumerate(VARIABLES)}
ZERO=(0,0,0,0,0)

def sign(perm):return (-1)**sum(perm[i]>perm[j] for i in range(len(perm)) for j in range(i+1,len(perm)))

def minor_polynomial(a,b,kind,W):
    if not a:return {ZERO:1}
    n=[W-i//6-1 if kind=='hole' else i//6 for i in a]
    k=[W-i//6-1 if kind=='hole' else i//6 for i in b]
    result={}
    for perm in itertools.permutations(range(len(a))):
        exponent=[0]*5;valid=True
        for i,j in enumerate(perm):
            if a[i]%6!=b[j]%6 or (n[i],k[j]) not in VAR_INDEX:
                valid=False;break
            exponent[VAR_INDEX[n[i],k[j]]]+=1
        if valid:
            e=tuple(exponent);result[e]=result.get(e,0)+sign(perm)
    return {k:v for k,v in result.items() if v}

def multiply(a,b):
    result={}
    for x,c in a.items():
        for y,d in b.items():
            key=tuple(i+j for i,j in zip(x,y));result[key]=result.get(key,0)+c*d
    return {k:v for k,v in result.items() if v}

def evaluate(polynomial,gamma):
    v=np.array([gamma[n,k] for n,k in VARIABLES])
    return sum((c*np.prod(v**np.array(e)) for e,c in polynomial.items()),np.zeros(2,complex))

def extract(probe):
    data={};cache={}
    for label,alpha,phi,entries in probe.channels:
        grades=[]
        for grade,(active,ket,bra) in enumerate(entries):
            p={};active_set=set(active.tolist());local={v:i for i,v in enumerate(active)}
            for group in probe.groups:
                ids=[v for v in group if v in active_set]
                for ia in ids:
                    ha,pa,sa,_=probe.sectors[ia];a=local[ia]
                    for ib in ids:
                        hb,pb,sb,_=probe.sectors[ib];b=local[ib]
                        key=(ia,ib)
                        if key not in cache:
                            cache[key]=multiply(minor_polynomial(ha,hb,'hole',probe.W),
                                                minor_polynomial(pa,pb,'particle',probe.W))
                        weight=sa*sb*(phi@np.outer(bra[a],ket[b]).ravel())
                        if np.linalg.norm(weight)<1e-18:continue
                        for exponent,coefficient in cache[key].items():
                            if exponent not in p:p[exponent]=np.zeros(2,complex)
                            p[exponent]+=coefficient*weight
            p={e:c for e,c in p.items() if np.max(abs(c))>1e-14}
            grades.append(p)
        data[label]={'alpha':alpha,'grades':grades}
    return data

def main():
    start=time.perf_counter();result={};records=[];arrays={}
    rng=np.random.default_rng(924021)
    for name in ['su2_3','su3_2']:
        probe=SubstitutedPhysicalProbe(name);polys=extract(probe);checks=[]
        for trial in range(5):
            gamma=np.zeros((3,3),complex)
            for n,k in VARIABLES:gamma[n,k]=rng.normal()+1j*rng.normal()
            reference=probe.coefficients(gamma)
            error=max(float(abs(evaluate(p,gamma)-reference[label][grade]).max())
                      for label,dat in polys.items() for grade,p in enumerate(dat['grades']))
            scale=max(1.,max(float(abs(v).max()) for v in reference.values()))
            assert error<1e-10*scale,(name,error,scale)
            checks.append({'trial':trial,'max_absolute':error,'scale':scale})
        for channel,(label,dat) in enumerate(polys.items()):
            arrays[f'{name}_c{channel}_alpha']=np.array(dat['alpha'])
            for grade,p in enumerate(dat['grades']):
                exponents=sorted(p)
                arrays[f'{name}_c{channel}_n{grade}_exponents']=np.array(exponents,int)
                arrays[f'{name}_c{channel}_n{grade}_coefficients']=np.array([p[e] for e in exponents])
                records.append({'side':name,'channel':label,'grade':grade,'monomials':len(p),
                                'total_degrees':sorted(set(sum(e) for e in p)),
                                'angular_balanced_monomials':sum(e[1]==e[3] for e in p)})
        result[name]={'channel_order':list(polys),'checks':checks}
    np.savez(ROOT/'MODE_POLYNOMIALS.npz',**arrays)
    report={'status':'PASS exactcombinatorial extraction, notpolynomialfit','variables':VARIABLES,
            'records':records,'verification':result,'elapsed_seconds':time.perf_counter()-start,
            'readout_source_sha256':hashlib.sha256((IDENT/'neural_mode_substitution.py').read_bytes()).hexdigest()}
    (ROOT/'POLYNOMIAL_EXTRACTION.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()

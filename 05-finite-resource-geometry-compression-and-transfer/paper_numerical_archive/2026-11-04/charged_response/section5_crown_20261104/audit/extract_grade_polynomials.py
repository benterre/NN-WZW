"""Combinatorial determinants of actual charged Riesz arrays, no polynomial fit."""
from pathlib import Path
import sys,json,time,itertools,functools
import numpy as np
ROOT=Path(__file__).resolve().parent

def multiply(a,b):
    out={}
    for e,c in a.items():
        for f,d in b.items():
            z=tuple(x+y for x,y in zip(e,f));out[z]=out.get(z,0)+c*d
    return {e:c for e,c in out.items() if c}

def signperm(p):return (-1)**sum(p[i]>p[j] for i in range(len(p)) for j in range(i+1,len(p)))

def groups_of(sectors):
    groups={}
    for i,(h,p,s,g) in enumerate(sectors):
        hc=tuple(sum(a%6==f for a in h) for f in range(6));pc=tuple(sum(a%6==f for a in p) for f in range(6))
        groups.setdefault((len(h),hc,pc),[]).append(i)
    return list(groups.values())

def minor_engine(W,variables):
    index={p:i for i,p in enumerate(variables)};zero=(0,)*len(variables)
    @functools.lru_cache(None)
    def det(rows,cols):
        if not rows:return {zero:1}
        out={}
        for j,c in enumerate(cols):
            if (rows[0],c) not in index:continue
            unit=[0]*len(variables);unit[index[(rows[0],c)]]=1;unit=tuple(unit)
            for e,a in det(rows[1:],cols[:j]+cols[j+1:]).items():
                z=tuple(x+y for x,y in zip(unit,e));out[z]=out.get(z,0)+(-1)**j*a
        return {e:c for e,c in out.items() if c}
    @functools.lru_cache(None)
    def minor(a,b,kind):
        if not a:return {zero:1}
        pa=tuple(sorted(range(len(a)),key=lambda i:a[i]%6));pb=tuple(sorted(range(len(b)),key=lambda i:b[i]%6))
        out={zero:signperm(pa)*signperm(pb)}
        for f in range(6):
            aa=[a[i] for i in pa if a[i]%6==f];bb=[b[i] for i in pb if b[i]%6==f]
            if len(aa)!=len(bb):return {}
            rows=tuple(W-i//6-1 if kind=='h' else i//6 for i in aa)
            cols=tuple(W-i//6-1 if kind=='h' else i//6 for i in bb)
            out=multiply(out,det(rows,cols))
        return out
    return minor

def direct_coeff(cap,sectors,groups,gamma,ci,n):
    ket=cap[f'c{ci}_n{n}_ket'];bra=cap[f'c{ci}_n{n}_bra'];phi=cap[f'c{ci}_phi'];W=int(cap['width'])
    active=set(np.flatnonzero(np.maximum(abs(ket).max(1),abs(bra).max(1))>1e-12).tolist())
    out=np.zeros(2,complex)
    def minor(a,b,hole):
        if not a:return 1.
        rows=np.array([W-i//6-1 if hole else i//6 for i in a]);cols=np.array([W-i//6-1 if hole else i//6 for i in b])
        fl=(np.array(a)%6)[:,None]==(np.array(b)%6)[None,:]
        return np.linalg.det(gamma[rows[:,None],cols[None,:]]*fl)
    for group in groups:
        ids=[i for i in group if i in active]
        if not ids:continue
        g=np.array([[sectors[a][2]*sectors[b][2]*minor(sectors[a][0],sectors[b][0],True)*minor(sectors[a][1],sectors[b][1],False) for b in ids] for a in ids])
        out+=phi@(bra[ids].T@g@ket[ids]).ravel()
    return out

def main():
    start=time.perf_counter();D=int(sys.argv[1]) if len(sys.argv)>1 else 3;W=D+1
    variables=tuple((i,j) for i in range(W) for j in range(W) if (i-j)%2==0)
    minor=minor_engine(W,variables);arrays={};records=[];checks=[]
    for name in ['su2_3','su3_2']:
        cap=np.load(ROOT/(name+f'_grade{D}_physical_capability.npz'));sectors=json.loads(str(cap['sectors_json']));groups=groups_of(sectors)
        for ci,label in enumerate(json.loads(str(cap['labels_json']))):
            arrays[f'{name}_c{ci}_alpha']=cap[f'c{ci}_alpha']
            for n in range(D+1):
                ket=cap[f'c{ci}_n{n}_ket'];bra=cap[f'c{ci}_n{n}_bra'];phi=cap[f'c{ci}_phi']
                active=set(np.flatnonzero(np.maximum(abs(ket).max(1),abs(bra).max(1))>1e-12).tolist());out={};pairs=0
                for group in groups:
                    ids=[i for i in group if i in active]
                    for a in ids:
                        h,p,s,g=sectors[a]
                        for b in ids:
                            hh,pp,t,gg=sectors[b];weight=s*t*(phi@np.outer(bra[a],ket[b]).ravel())
                            if abs(weight).max()<1e-18:continue
                            pol=multiply(minor(tuple(h),tuple(hh),'h'),minor(tuple(p),tuple(pp),'p'))
                            for e,c in pol.items():
                                if e not in out:out[e]=np.zeros(2,complex)
                                out[e]+=weight*c
                            pairs+=1
                removed=max((float(abs(c).max()) for c in out.values() if abs(c).max()<=1e-13),default=0.)
                out={e:c for e,c in out.items() if abs(c).max()>1e-13};exponents=sorted(out)
                arrays[f'{name}_c{ci}_n{n}_exponents']=np.array(exponents,int)
                arrays[f'{name}_c{ci}_n{n}_coefficients']=np.array([out[e] for e in exponents])
                row={'side':name,'channel':label,'grade':n,'monomials':len(out),'degrees':sorted(set(sum(e) for e in out)),
                     'angular_balanced_monomials':sum(sum(ei*(k-i) for ei,(i,k) in zip(e,variables))==0 for e in out),
                     'max_numerical_cleanup':removed,'evaluated_pairs':pairs}
                records.append(row);print(json.dumps(row),flush=True)
                if n==D:
                    rng=np.random.default_rng(910700+ci)
                    for trial in range(2):
                        gamma=np.zeros((W,W),complex)
                        for i,k in variables:gamma[i,k]=rng.normal()+1j*rng.normal()
                        v=np.array([gamma[i,k] for i,k in variables])
                        val=sum((c*np.prod(v**np.array(e)) for e,c in out.items()),np.zeros(2,complex))
                        direct=direct_coeff(cap,sectors,groups,gamma,ci,n)
                        err=float(abs(val-direct).max());scale=max(1.,float(abs(direct).max()))
                        checks.append({'side':name,'channel':label,'grade':n,'trial':trial,'max_error':err,'scale':scale})
                        assert err<1e-10*scale,checks[-1]
    path=ROOT/f'GRADE{D}_MODE_POLYNOMIALS.npz';np.savez_compressed(path,**arrays)
    report={'depth':D,'variables':variables,'status':'PASS actual determinant combinatorial extraction, no interpolation','records':records,'checks':checks,'cleanup_threshold':1e-13,'elapsed_seconds':time.perf_counter()-start}
    (ROOT/f'GRADE{D}_POLYNOMIAL_EXTRACTION.json').write_text(json.dumps(report,indent=2)+'\n')
    print('COMPLETE '+json.dumps({'path':str(path),'seconds':report['elapsed_seconds']}),flush=True)
if __name__=='__main__':main()

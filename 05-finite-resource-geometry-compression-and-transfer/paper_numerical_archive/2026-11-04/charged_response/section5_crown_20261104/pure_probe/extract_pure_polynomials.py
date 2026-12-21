"""Exact determinant expansion of fixed-pure-state neural overlap polynomials."""
from pathlib import Path
import sys,json,time,numpy as np
from pure_radial_probe import PureProbe,ROOT
sys.path.insert(0,str(ROOT.parent/'audit'))
from extract_grade_polynomials import minor_engine,multiply,groups_of

def run():
    start=time.perf_counter();W=4
    variables=tuple((i,j) for i in range(W) for j in range(W) if (i-j)%2==0)
    minor=minor_engine(W,variables);arrays={'variables':np.array(variables,int)};rows=[]
    for side in ['su2_3','su3_2']:
        q=PureProbe(side);groups=groups_of(q.sectors)
        for kind,vectors in [('ket',q.kets),('bra',q.bras)]:
            for k in range(q.N):
                vec=vectors[:,k];active=set(np.where(abs(vec)>1e-12)[0].tolist());out={};pairs=0
                for group in groups:
                    ids=[i for i in group if i in active]
                    for i in ids:
                        h,p,s,g=q.sectors[i]
                        for j in ids:
                            hh,pp,t,gg=q.sectors[j];weight=s*t*vec[i]*vec[j]
                            if abs(weight)<1e-18:continue
                            poly=multiply(minor(tuple(h),tuple(hh),'h'),minor(tuple(p),tuple(pp),'p'))
                            for e,c in poly.items():out[e]=out.get(e,0.)+weight*c
                            pairs+=1
                cleanup=max((abs(v) for v in out.values() if abs(v)<=1e-12),default=0.)
                out={e:c for e,c in out.items() if abs(c)>1e-12};exponents=sorted(out)
                identity=sum(c for e,c in out.items() if all(not a or i==j for a,(i,j) in zip(e,variables)))
                assert abs(identity-1)<1e-10
                for e in out:assert sum(a*(j-i) for a,(i,j) in zip(e,variables))==0
                prefix=f'{side}_{kind}_b{k}'
                arrays[prefix+'_exponents']=np.array(exponents,int);arrays[prefix+'_coefficients']=np.array([out[e] for e in exponents])
                rows.append(dict(side=side,kind=kind,block=k,monomials=len(out),degrees=sorted(set(map(sum,out))),pairs=pairs,cleanup_max=cleanup,identity_norm=identity))
        arrays[side+'_CAR_coefficients']=q.cf;arrays[side+'_alphas']=q.alphas;arrays[side+'_normalizer']=q.normalizer
    np.savez(ROOT/'PURE_MODE_POLYNOMIALS.npz',**arrays)
    result=dict(status='PASS exact symbolic determinant extraction',variables=variables,rows=rows,
                no_polynomial_fit=True,coefficient_cleanup_tolerance=1e-12,elapsed_seconds=time.perf_counter()-start)
    (ROOT/'PURE_POLYNOMIAL_EXTRACTION.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':run()

"""Supplemental pure-state physical grade/regulator/width completion checks.

Separate from the frozen D3 learning means. All predeclared cells are retained.
"""
from pathlib import Path
import sys,json,math,itertools,time,hashlib,datetime
import numpy as np
from pure_radial_probe import ROOT,systems
from export_pure_radial import full_transport,relative
sys.path.insert(0,str(ROOT.parent/'audit'))
from extract_grade_polynomials import groups_of,minor_engine,multiply
sys.path.insert(0,str(ROOT.parent/'continuum'))
from angular_moment_provider import AngularMomentProvider,AngularModeMoments

class Multiset(AngularMomentProvider):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw);self.ecache={};self.powers={}
    def expected(self,counts,L):
        counts=tuple(map(int,counts));key=(counts,int(L))
        if key in self.ecache:return self.ecache[key]
        degree=sum(counts)
        if not degree:return 1.
        if not L:return 0.
        first=next(i for i,n in enumerate(counts) if n);result=0.
        for block in itertools.product(*(range(1 if i==first else 0,n+1) for i,n in enumerate(counts))):
            moment=self.moment_counts(block)
            if not moment:continue
            ways=math.prod(math.comb(n-(i==first),b-(i==first)) for i,(n,b) in enumerate(zip(counts,block)))
            rest=tuple(n-b for n,b in zip(counts,block));size=sum(block)
            result+=ways*L**(1-size)*((L-1)/L)**(degree-size)*moment*self.expected(rest,L-1)
        self.ecache[key]=float(result);return float(result)

def build_polynomials():
    W=5;variables=tuple((i,j) for i in range(W) for j in range(W) if (i-j)%2==0)
    minor=minor_engine(W,variables);arrays={'variables':np.array(variables)};meta=[]
    for side in ['su2_3','su3_2']:
        cap=np.load(ROOT.parent/'audit'/f'{side}_grade4_physical_capability.npz')
        sectors=json.loads(str(cap['sectors_json']));groups=groups_of(sectors);cf=[]
        for ci in range(2):
            a=np.random.default_rng(720010+ci).normal(size=cap[f'c{ci}_n0_ket'].shape[1])
            b=np.random.default_rng(720020+ci).normal(size=cap[f'c{ci}_n0_bra'].shape[1]);co=[]
            for n in range(5):
                U=cap[f'c{ci}_n{n}_ket'];V=cap[f'c{ci}_n{n}_bra'];phi=cap[f'c{ci}_phi'];co.append(phi@(V.T@U).ravel())
                for kind,vec in [('ket',U@a),('bra',V@b)]:
                    vec=vec/np.linalg.norm(vec);active=set(np.where(abs(vec)>1e-12)[0].tolist());poly={}
                    for group in groups:
                        ids=[i for i in group if i in active]
                        for i in ids:
                            h,p,s,_=sectors[i]
                            for j in ids:
                                hh,pp,t,_=sectors[j];weight=s*t*vec[i]*vec[j]
                                if abs(weight)<1e-18:continue
                                for e,c in multiply(minor(tuple(h),tuple(hh),'h'),minor(tuple(p),tuple(pp),'p')).items():poly[e]=poly.get(e,0.)+weight*c
                    removed=max((abs(v) for v in poly.values() if abs(v)<=1e-12),default=0.)
                    poly={e:c for e,c in poly.items() if abs(c)>1e-12};ex=sorted(poly)
                    identity=sum(c for e,c in poly.items() if all(not a or i==j for a,(i,j) in zip(e,variables)))
                    assert abs(identity-1)<1e-10
                    assert all(sum(a*(j-i) for a,(i,j) in zip(e,variables))==0 for e in poly)
                    key=f'{side}_{kind}_c{ci}_n{n}';arrays[key+'_exponents']=np.array(ex);arrays[key+'_coefficients']=np.array([poly[e] for e in ex])
                    meta.append(dict(side=side,kind=kind,channel=ci,grade=n,monomials=len(poly),degree=max(map(sum,poly)),cleanup_max=removed))
            cf.append(co)
        arrays[side+'_CAR_coefficients']=np.array(cf)
        arrays[side+'_alphas']=np.array([float(cap[f'c{ci}_alpha']) for ci in range(2)])
    return arrays,meta

def F(poly,side,D,x):
    cf=poly[side+'_CAR_coefficients'];alphas=poly[side+'_alphas']
    return np.stack([sum(cf[c,n]*x**(alphas[c]+n) for n in range(D+1)) for c in range(2)],axis=1)

def normmeans(poly,provider,L,side,kind):
    return np.array([[sum(c*provider.expected(e,L) for e,c in zip(poly[f'{side}_{kind}_c{ci}_n{n}_exponents'],poly[f'{side}_{kind}_c{ci}_n{n}_coefficients'])) for n in range(5)] for ci in range(2)])

def run():
    dest=ROOT/'completion_ladder';dest.mkdir(exist_ok=True)
    if (dest/'PROTOCOL.json').exists():raise RuntimeError('Keep frozen completion ladder.')
    xs=np.array([.1,.2,.4]);spec=dict(status='FROZEN supplemental physics checks; not used to select the primary D3 learning outcome',
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),grades=[2,3,4],widths=[524288,2097152],epsilon=[.04,.02,.01],lower=.001,upper='8/epsilon',
        x=xs.tolist(),R=1.,S='x',public_sensors='unchanged from frozen D3 means',quadrature_orders=[20,28],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (dest/'PROTOCOL.json').write_text(json.dumps(spec,indent=2)+'\n');start=time.perf_counter()
    poly,meta=build_polynomials();np.savez(dest/'PURE_GRADE4_POLYNOMIALS.npz',**poly)
    variables=tuple(map(tuple,poly['variables'].tolist()));a,b,p=systems();P0=.2**(1/6)*.8**(1/3)*p
    base=json.loads((ROOT/'mean_frozen/RESULTS.json').read_text());roles=[];full={};ref={};carrows=[]
    for tag,side,target,sys_s,sys_t,pair,m in [('A_to_B','su2_3','su3_2',a,b,P0,base['metadata'][0]),('B_to_A','su3_2','su2_3',b,a,P0.T,base['metadata'][1])]:
        v=np.array(m['source_v']);w=np.array(m['target_w']);roles.append((tag,side,target,v,w,pair))
        full[tag,'source']=np.einsum('nij,j->ni',full_transport(sys_s,xs),v).real
        full[tag,'target']=np.einsum('i,nij,jk->nk',w,full_transport(sys_t,xs),np.linalg.inv(pair)).real
        for D in [2,3,4]:
            cs=np.linalg.inv(F(poly,side,D,.2));ct=np.linalg.inv(F(poly,target,D,.2))
            ref[tag,'source',D]=np.stack([F(poly,side,D,x)@cs@v for x in xs])
            ref[tag,'target',D]=np.stack([w@F(poly,target,D,x)@ct@np.linalg.inv(pair) for x in xs])
            for role in ['source','target']:carrows.append(dict(direction=tag,role=role,grade=D,CAR_to_fullKZ_RRMS=relative(ref[tag,role,D],full[tag,role])))
    means={};refinement=0.;recurrence_checks=[]
    for eps in spec['epsilon']:
        for x in xs:
            low=Multiset(variables,epsilon=eps,lower=.001,upper=8/eps,order=20,R=1,S=float(x))
            high=Multiset(variables,epsilon=eps,lower=.001,upper=8/eps,order=28,R=1,S=float(x))
            for L in spec['widths']:
                for side in ['su2_3','su3_2']:
                    for kind in ['ket','bra']:
                        lo=normmeans(poly,low,L,side,kind);hi=normmeans(poly,high,L,side,kind)
                        refinement=max(refinement,float(abs(lo-hi).max()));means[eps,float(x),L,side,kind]=hi
            print(f'eps{x:.3f} x{eps:.3f} complete',flush=True)
    # Distinct multiset recursion versus independent set-partition enumeration.
    small=Multiset(variables,epsilon=.02,lower=.001,upper=400,order=20,R=1,S=.2)
    partition=AngularModeMoments(eps=.02,lower=.001,upper=400,order=20,R=1,S=.2,variables=variables)
    for degree in [2,4,6,8]:
        e=np.zeros(len(variables),int);e[0]=degree
        for L in [3,17,524288]:
            aa=small.expected(e,L);bb=partition.empirical_product(e,L);err=abs(aa-bb)/max(1.,abs(bb));assert err<1e-11
            recurrence_checks.append(dict(degree=degree,L=L,relative_to_partition=err))
    rows=[];export={'x':xs};assert refinement<1e-8
    for eps in spec['epsilon']:
        for L in spec['widths']:
            for D in spec['grades']:
                for tag,side,target,v,w,pair in roles:
                    for role,s,kind,sensor in [('source',side,'ket',v),('target',target,'bra',w)]:
                        cf=poly[s+'_CAR_coefficients'];alphas=poly[s+'_alphas'];C=np.linalg.inv(F(poly,s,D,.2));curves=[]
                        for x in xs:
                            M=np.stack([sum(cf[c,n]*x**(alphas[c]+n)*means[eps,float(x),L,s,kind][c,n] for n in range(D+1)) for c in range(2)],axis=1)
                            curves.append(M@C@sensor if role=='source' else sensor@M@C@np.linalg.inv(pair))
                        curves=np.stack(curves);export[f'{tag}_{role}_D{D}_eps{eps}_L{L}']=curves
                        rows.append(dict(direction=tag,role=role,grade=D,epsilon=eps,L=L,native_to_CAR_RRMS=relative(curves,ref[tag,role,D]),native_to_fullKZ_RRMS=relative(curves,full[tag,role]),maximum_node_relative_KZ=float(max(np.linalg.norm(u-v)/np.linalg.norm(v) for u,v in zip(curves,full[tag,role])))))
    np.savez(dest/'RESPONSES.npz',**export)
    report=dict(status='PASS all predeclared pure physical completion cells retained',protocol=spec,polynomial_extraction=meta,
                CAR_completion=carrows,rows=rows,quadrature_refinement_max=refinement,independent_multiset_vs_partition=recurrence_checks,
                scope='public three-node supplement, not uniform-domain claim; primary fresh learning remains frozen at D3,L524288,eps.02',elapsed_seconds=time.perf_counter()-start)
    (dest/'RESULTS.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'status':report['status'],'seconds':report['elapsed_seconds'],'refinement':refinement}),flush=True)

if __name__=='__main__':run()

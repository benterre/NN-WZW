"""Original-law finite-L ensemble means of actual pure charged radial probes.

Determinant polynomials are expanded combinatorially.  Products of empirical
Fourier mode pairings retain every shared-frequency set partition.  Only the
one-dimensional finite-window radial integrals are evaluated by quadrature.
"""
from pathlib import Path
import sys,json,hashlib,datetime,time
import numpy as np
from pure_radial_probe import PureProbe,systems,ROOT
from export_pure_radial import full_transport,relative
sys.path.insert(0,str(ROOT.parent/'continuum'))
from angular_moment_provider import AngularModeMoments

def polynomial_expectations(poly,provider,L,side,kind):
    return np.array([sum(float(c)*provider.empirical_product(e,L)
                         for e,c in zip(poly[f'{side}_{kind}_b{k}_exponents'],
                                        poly[f'{side}_{kind}_b{k}_coefficients']))
                     for k in range(8)])

def design(q,expectation,x,role,sensor,pairing=None):
    if role=='source':
        bra,ket=q.source_basis(sensor)
        return bra.T@(expectation*q.powers(x)*ket)
    bra,ket=q.target_basis(sensor,pairing)
    return bra@(expectation[:,None]*q.powers(x)[:,None]*ket)

def run():
    dest=ROOT/'mean_frozen';dest.mkdir(exist_ok=True)
    if (dest/'PROTOCOL.json').exists():raise RuntimeError('Preserve already frozen ensemble mean export.')
    xs=np.unique(np.r_[np.linspace(.105,.395,30),.1,.2,.25,.4])
    dependencies=[Path(__file__),ROOT/'pure_radial_probe.py',ROOT/'PURE_MODE_POLYNOMIALS.npz',ROOT.parent/'continuum/angular_moment_provider.py']
    spec=dict(status='FROZEN before exact ensemble outcomes and fresh learning families',
              utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),grade=3,width=524288,
              regulator=dict(epsilon=.02,lower=.001,upper=400.),outer_radius=1.,inner_radius='S(x)=x',basepoint=.2,
              xgrid=xs.tolist(),source_geometry=[.1,.4],quadrature_orders=[20,28],
              exact_scope='Exact frequency-angle integration and finite-L shared-frequency set partitions; finite-window radial quadrature is numerical.',
              observable='Full original isotropic frequency-ensemble mean of ONE coherent charged bra with ONE fixed charged ket, or ONE fixed bra with coherent charged ket.',
              no_empirical_fit='All charged polynomial coefficients come from physical affine Ward/Riesz arrays and fixed public polarizations; no neural response, KZ value, preparation family, or target label is fitted.',
              source_hashes={str(p.relative_to(ROOT.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in dependencies})
    (dest/'PROTOCOL.json').write_text(json.dumps(spec,indent=2)+'\n')
    started=time.perf_counter();poly=np.load(ROOT/'PURE_MODE_POLYNOMIALS.npz');a,b,p=systems()
    P0=.2**(1/6)*.8**(1/3)*p;probes={side:PureProbe(side) for side in ['su2_3','su3_2']}
    transports={'su2_3':full_transport(a,xs),'su3_2':full_transport(b,xs)}
    roles=[];meta=[];out={'x':xs,'P0':P0};results=[]
    for tag,sname,tname,pair in [('A_to_B','su2_3','su3_2',P0),('B_to_A','su3_2','su2_3',P0.T)]:
        s,t=probes[sname],probes[tname];v,vs=s.public_sensor('source');w,ws=t.public_sensor('target',pair)
        roles.append((tag,s,t,v,w,pair));meta.append(dict(direction=tag,source_v=v.tolist(),target_w=w.tolist(),source_sensor=vs,target_sensor=ws))
        out[tag+'_source_KZ_design']=np.einsum('nij,j->ni',transports[sname],v).real
        out[tag+'_target_KZ_design']=np.einsum('i,nij,jk->nk',w,transports[tname],np.linalg.inv(pair)).real
        out[tag+'_source_CAR_design']=np.stack([s.source(np.eye(4),x,v,True) for x in xs]).real
        out[tag+'_target_CAR_design']=np.stack([t.target(np.eye(4),x,w,pair,True) for x in xs]).real
        out[tag+'_P0']=pair
    expectations={};refinement=0.
    for x in xs:
        low=AngularModeMoments(eps=.02,lower=.001,upper=400.,order=20,R=1,S=float(x))
        high=AngularModeMoments(eps=.02,lower=.001,upper=400.,order=28,R=1,S=float(x))
        assert np.array_equal(np.array(high.variables),poly['variables'])
        for side in probes:
            for kind in ['ket','bra']:
                lo=polynomial_expectations(poly,low,spec['width'],side,kind)
                hi=polynomial_expectations(poly,high,spec['width'],side,kind)
                refinement=max(refinement,float(np.max(abs(lo-hi))))
                expectations[float(x),side,kind]=hi
        print(f'node {x:.8f} complete',flush=True)
    for side in probes:
        for kind in ['ket','bra']:
            out[f'{side}_{kind}_mean_norm_polynomials']=np.stack([expectations[float(x),side,kind] for x in xs])
    for tag,s,t,v,w,pair in roles:
        for role,q,kind,sensor,pairing in [('source',s,'ket',v,None),('target',t,'bra',w,pair)]:
            native=np.stack([design(q,expectations[float(x),q.side,kind],x,role,sensor,pairing) for x in xs])
            out[tag+'_'+role+'_design']=native
            car=out[tag+'_'+role+'_CAR_design'];full=out[tag+'_'+role+'_KZ_design']
            rows=[int(np.where(xs==z)[0][0]) for z in [.1,.4]]
            singular=np.linalg.svd(native[rows],compute_uv=False)
            results.append(dict(direction=tag,role=role,native_to_CAR_RRMS=relative(native,car),native_to_fullKZ_RRMS=relative(native,full),
                                maximum_node_relative_KZ=float(max(np.linalg.norm(v-w)/np.linalg.norm(w) for v,w in zip(native,full))),
                                public_two_geometry_singular_values=singular.tolist(),public_two_geometry_condition=float(singular[0]/singular[-1])))
    # Simple parent-facing aliases; paired target maps ALREADY include P0^-1.
    for suffix in ['design','KZ_design','CAR_design']:
        out['source_'+suffix]=out['A_to_B_source_'+suffix]
        out['target_'+suffix]=out['A_to_B_target_'+suffix]
        out['reverse_source_'+suffix]=out['B_to_A_source_'+suffix]
        out['reverse_target_'+suffix]=out['B_to_A_target_'+suffix]
    assert refinement<1e-9
    np.savez(dest/'PURE_ENSEMBLE_DESIGNS.npz',**out)
    report=dict(status='PASS ORIGINAL_FINITE_L_ENSEMBLE_PURE_CHARGED_RADIAL_MEANS',protocol=spec,metadata=meta,rows=results,
                maximum_scalar_norm_polynomial_quadrature_refinement=refinement,
                interface='x[34]; source_design,target_design,reverse_source_design,reverse_target_design each[x,2] REAL. target maps already include reference pairing inverse. Corresponding *_KZ_design and *_CAR_design. Direction-prefixed duplicates retained.',
                finiteL_mean_not_mean_covariance=True,not_a_few_bank_average=True,all_crossgrade_coherence_integrates_to_zero='exact global angular selection; same-grade distinct affine channels are orthogonal by flavor-group invariance',
                elapsed_seconds=time.perf_counter()-started)
    (dest/'RESULTS.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':run()

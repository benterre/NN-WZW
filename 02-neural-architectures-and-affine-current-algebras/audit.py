"""Run the isolated SU(2) audit on CPU; progress is mirrored by Rich."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import os
import numpy as np
import sympy as s
from wzw_progress import ProgressRun
from . import exact as E
from . import features as F

ROOT = Path(__file__).resolve().parents[1]
NOTES = ROOT.parent/'WZW-project-notes'
CONFIGURATIONS = (
    np.array([.8+.35j,-.25+.1j,.12-.4j,-.6-.25j]),
    np.array([1.15-.2j,.15+.55j,-.7+.12j,-.2-.65j]),
    np.array([.35+1.1j,-.45+.15j,.55-.6j,-.9-.4j]),
)


def dump(path, value):
    path.write_text(json.dumps(value,indent=2,default=lambda x: str(x))+'\n',encoding='utf-8')


def complex_json(value):
    return {'real':float(np.real(value)), 'imag':float(np.imag(value))}


def assert_zero(value):
    assert E.reduce(s.factor(value)) == 0, str(value)


def source_manifest():
    methods = next(ROOT.glob("04-*/methods"))
    legacy = ROOT / "Misc/legacy-wakimoto-and-duality"
    sources = [
        NOTES / "WZW.tex", NOTES / "draft.tex",
        legacy / "Wakimoto.py", legacy / "Wakimoto_claude.py",
        methods / "wakimoto/freefields.py",
        *Path(__file__).resolve().parent.glob("*.py"),
    ]
    return {
        str(path): {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}
        for path in sources if path.is_file()
    }


def symbolic():
    result = {}
    for sigma in (-1,1):
        model = E.currents(sigma)
        wick = E.ExactWick(sigma)
        ordered = {}
        for x in ('e','h','f'):
            for y in ('e','h','f'):
                value = wick.ope(model[x],model[y])
                assert E.same_ope(value,E.affine_expected(x,y,model)), (sigma,x,y,value)
                ordered[x+y] = E.serialize_ope(value)
        numerator = E.add(E.scale(wick.normal(model['h'],model['h']),s.Rational(1,2)),
                          wick.normal(model['e'],model['f']),wick.normal(model['f'],model['e']))
        stress = E.scale(numerator,1/(2*(E.k+2)))
        assert E.same(stress,model['T'])
        TT = wick.ope(stress,stress)
        c = E.reduce(2*TT[4][()])
        assert E.same_ope(TT,{4:{():c/2},2:E.scale(stress,2),1:E.derivative(stress)})
        for x in ('e','h','f'):
            assert E.same_ope(wick.ope(stress,model[x]),{2:model[x],1:E.derivative(model[x])})
        cartesian = {}
        for i in range(3):
            for j in range(3):
                target = {}
                if i == j:
                    target[2] = {():E.k/2}
                for l in range(3):
                    sign = s.LeviCivita(i,j,l)
                    if sign:
                        target[1] = E.scale(model['J'][l],s.I*sign)
                val = wick.ope(model['J'][i],model['J'][j])
                assert E.same_ope(val,target)
                cartesian[str((i+1,j+1))] = E.serialize_ope(val)
        z = s.symbols('z1:5')
        ehf = wick.moment([model[x] for x in ('e','h','f')],z[:3])
        signed_three = 2*E.k/((z[0]-z[1])*(z[1]-z[2])*(z[2]-z[0]))
        assert_zero(ehf-signed_three)
        two = {}
        three = {}
        zz = (s.Rational(3),s.Rational(3,2),s.Rational(1,4),s.Rational(-2,3))
        for i,j in __import__('itertools').product(range(3),repeat=2):
            val = wick.moment((model['J'][i],model['J'][j]),zz[:2])
            assert_zero(val-(E.k/2/(zz[0]-zz[1])**2 if i==j else 0))
            two[str((i+1,j+1))] = str(val)
            for l in range(3):
                val3 = wick.moment((model['J'][i],model['J'][j],model['J'][l]),zz[:3])
                target = -s.I*E.k*s.LeviCivita(i,j,l)/(2*(zz[0]-zz[1])*(zz[1]-zz[2])*(zz[2]-zz[0]))
                assert_zero(val3-target)
                three[str((i+1,j+1,l+1))] = str(val3)
        four = {}
        for word in ('efef','hhef','ehfh','ffee','hhhf'):
            val = wick.moment([model[x] for x in word],z)
            ward = E.chevallley_ward(tuple(word),z)
            assert_zero(val-ward)
            four[word] = {'wick':str(s.factor(val)),'ward':str(s.factor(ward))}
        d12,d13,d14,d23,d24,d34=(z[i]-z[j] for i,j in ((0,1),(0,2),(0,3),(1,2),(1,3),(2,3)))
        compact_four={
            'efef':E.k**2*(1/(d12**2*d34**2)+1/(d14**2*d23**2))+2*E.k/(d12*d14*d23*d34),
            'hhef':2*E.k**2/(d12**2*d34**2)+4*E.k/(d13*d14*d23*d24),
            'ffee':E.k**2*(1/(d13**2*d24**2)+1/(d14**2*d23**2))-2*E.k/(d13*d14*d23*d24),
        }
        for word,value in compact_four.items():
            assert_zero(s.sympify(four[word]['wick'],locals={'k':E.k,**dict(zip(map(str,z),z))})-value)
            four[word]['compact']=str(value)
        TTT = wick.moment((stress,)*3,z[:3])
        assert_zero(TTT-c/((z[0]-z[1])**2*(z[1]-z[2])**2*(z[2]-z[0])**2))
        TJJ = {}
        for i,j in __import__('itertools').product(range(3),repeat=2):
            value = wick.moment((stress,model['J'][i],model['J'][j]),z[:3])
            target = E.k/(2*(z[0]-z[1])**2*(z[0]-z[2])**2) if i==j else 0
            assert_zero(value-target)
            TJJ[str((i+1,j+1))] = str(s.factor(value))
        result[str(sigma)] = dict(ordered_current_opes=ordered,cartesian_opes=cartesian,
                                affine_regular_products={xy:E.serialize(wick.normal(model[xy[0]],model[xy[1]]))
                                                         for xy in ('hh','ef','fe')},
                                sugawara_numerator=E.serialize(numerator),stress=E.serialize(stress),
                                TT=E.serialize_ope(TT),c_from_TT=str(c),TTT=str(s.factor(TTT)),
                                current_one_points={x:str(wick.moment((model[x],),(0,))) for x in ('e','h','f')},
                                current_two_tensor=two,current_three_tensor=three,
                                signed_ehf=str(s.factor(ehf)),four_currents=four,TJJ=TJJ)
    # Literal negative-sign readouts tested with a flipped elementary sign.
    old = E.currents(-1)
    flipped = E.ExactWick(1)
    assert not E.same_ope(flipped.ope(old['e'],old['f']),E.affine_expected('e','f',old))
    result['untransported_sign_flip'] = {xy:E.serialize_ope(flipped.ope(old[xy[0]],old[xy[1]]))
                                        for xy in ('he','ef','ff')}
    # gamma+ = -gamma-: every odd gamma/derivative factor changes sign.
    def transport(p):
        return E.clean({mon:c*(-1)**sum(kind=='g' for kind,d in mon) for mon,c in p.items()})
    plus = E.currents(1)
    for name in ('e','h','f','T'):
        assert E.same(transport(plus[name]),old[name])
    # Negative stress controls: calculated coefficients are NOT central-charge claims.
    wick = E.ExactWick(-1)
    bare = E.add(E.scale(E.mul(E.a,E.a),-s.Rational(1,2)),
                 E.scale(E.mul(E.b,E.derivative(E.g)),-E.k/(E.k+2)))
    legacy = E.scale(bare,(E.k+2)/(E.k+1))
    nobg = E.add(old['T'],E.scale(E.derivative(E.a),s.I/E.Q))
    negative = {}
    for name,T in [('literal_normalized_kplus2',bare),('legacy_normalized_kplus1',legacy),('no_background_charge',nobg)]:
        tt = wick.ope(T,T)
        c4 = E.reduce(2*tt.get(4,{}).get((),0))
        negative[name] = dict(twice_fourth_pole=str(c4),TT=E.serialize_ope(tt),
            TT_is_virasoro=E.same_ope(tt,{4:{():c4/2},2:E.scale(T,2),1:E.derivative(T)}),
            T_current={x:E.serialize_ope(wick.ope(T,old[x])) for x in ('e','h','f')},
            all_currents_weight_one=all(E.same_ope(wick.ope(T,old[x]),{2:old[x],1:E.derivative(old[x])}) for x in ('e','h','f')))
        assert not negative[name]['all_currents_weight_one']
    result['negative_stresses'] = negative
    L,vb,vg = s.symbols('L v_b v_g',positive=True)
    raw_wick = E.ExactWick(-1,boson_scale=vb/(4*L),ghost_scale=s.I*vg/L)
    result['literal_raw'] = dict(scalar_scale=str(vb/(4*L)),ghost_scale=str(s.I*vg/L),
        current_opes={x+y:E.serialize_ope(raw_wick.ope(old[x],old[y])) for x in ('e','h','f') for y in ('e','h','f')},
        stress_TT=E.serialize_ope(raw_wick.ope(bare,bare)),
        twice_fourth_pole=str(E.reduce(2*raw_wick.ope(bare,bare).get(4,{}).get((),0))))
    result['level_table'] = []
    c_computed = E.reduce(2*wick.ope(old['T'],old['T'])[4][()])
    for level in (1,2,3,4,5,10):
        result['level_table'].append(dict(k=level,affine_level=str(E.k.subs(E.k,level)),
            c_computed=str(c_computed.subs(E.k,level)),c_target=str(s.Rational(3*level,level+2)),
            controls={name:str(s.sympify(v['twice_fourth_pole'],locals={'k':E.k,'Q':E.Q}).subs(E.k,level)) for name,v in negative.items()}))
    result['coefficient_solution'] = {'h_A':'i Q','h_bg':'-2 sigma','f_Ag':'i sigma Q',
                                    'f_dg':'sigma k','f_bgg':'-1','equation':'Q^2 - 4 = 2 k'}
    return result


def bilinear():
    m = s.Matrix(2,2,s.symbols('m0:4'))
    p = s.Matrix(2,2,s.symbols('p0:4'))
    central = sum(-m[i,j]*p[j,i] for i in range(2) for j in range(2))
    simple = s.zeros(2)
    for i,j,l,n in __import__('itertools').product(range(2),repeat=4):
        if i == n:
            simple[l,j] += m[i,j]*p[l,n]
        if j == l:
            simple[i,n] -= m[i,j]*p[l,n]
    assert s.simplify(central+s.trace(m*p)) == 0
    assert s.simplify(simple+(m*p-p*m)) == s.zeros(2)
    # Spectator three point: the two oriented length-three Wick cycles.
    z = s.symbols('z1:4')
    r = s.Matrix(2,2,s.symbols('r0:4'))
    den = (z[0]-z[1])*(z[1]-z[2])*(z[2]-z[0])
    triple = (-s.trace(m*p*r)+s.trace(m*r*p))/den
    ward = -s.trace((m*p-p*m)*r)/den
    assert s.simplify(triple-ward) == 0
    return dict(central_per_copy=str(central),simple_matrix=str(simple),
                spectator_triple_per_copy=str(triple),Xi_bilinear=-1,Xi_full_wakimoto=1,
                assumptions='joint Gaussian/Wick factorization; K independent copies; tr normalization fixed')


def spectral():
    from scipy.integrate import quad
    result = {'finite_direct_feature_checks':[], 'derivative_checks':[], 'abel_convergence':[]}
    z = np.array([.8+.35j,-.25+.1j,.12-.4j, -.6-.25j])
    setting = dict(ir=.08,uv=3.,eps=.7)
    fi = F.FeatureIntegral(z,**setting,radial=96,angular=96)
    fine = F.FeatureIntegral(z,**setting,radial=192,angular=192)
    max_quad_change = 0
    for x,y in [(('a',0),('a',0)),(('a',1),('a',1)),(('b',0),('g',0)),
                (('g',0),('b',0)),(('b',0),('g',1)),(('b',0),('b',0)),(('g',0),('g',0))]:
        actual = fi.one(((x,0),(y,1)))
        refined = fine.one(((x,0),(y,1)))
        def fk(n,r): return F.kernel(n,r,**setting)[0]
        expected = F.pole_pair(x,y,z[0],z[1],finite=fk)
        assert abs(actual-expected)<2e-9
        max_quad_change = max(max_quad_change,abs(actual-refined))
        result['finite_direct_feature_checks'].append(dict(fields=str((x,y)),
            actual=complex_json(actual),spectral_reduction=complex_json(expected),refinement_error=abs(actual-refined)))
    # The undifferentiated scalar and derivative-scalar kernels follow the same phase law.
    d = z[0]-z[1]
    L = F.normalizer(**setting)
    pp = 2*quad(lambda p:np.exp(-setting['eps']*p)*__import__('scipy').special.jv(0,2*abs(d)*p)/p,
                setting['ir'],setting['uv'],epsabs=1e-11)[0]
    result['scalar_phi_phi'] = pp
    result['scalar_dphi_phi'] = complex_json(-F.kernel(1,abs(d),**setting)[0]/d)
    for x,y,expected in [(('v',0),('v',0),pp),
                         (('a',0),('v',0),-F.kernel(1,abs(d),**setting)[0]/d),
                         (('v',0),('a',0),F.kernel(1,abs(d),**setting)[0]/d)]:
        actual=fi.one(((x,0),(y,1)))
        assert abs(actual-expected)<1e-9
        result['finite_direct_feature_checks'].append(dict(fields=str((x,y)),actual=complex_json(actual),
            spectral_reduction=complex_json(expected),refinement_error=abs(actual-fine.one(((x,0),(y,1))))))
    model=E.currents(-1)
    polys={x:F.numeric_polynomial(model[x],3) for x in ('e','h','f','T')}
    result['finite_fourth_refinement']={}
    for word in ('hh','ef','TT'):
        coarse=fi.polynomial([polys[x] for x in word],8,True)
        refined=fine.polynomial([polys[x] for x in word],8,True)
        assert abs(coarse-refined)<1e-8
        result['finite_fourth_refinement'][word]=abs(coarse-refined)
    for n in (1,2,3):
        def func(v): return F.kernel(n,abs(v),**setting)[0]/v**n
        h = 1e-5
        wirtinger = ((func(d+h)-func(d-h))/(2*h)-1j*(func(d+1j*h)-func(d-1j*h))/(2*h))/2
        wanted = -n*F.kernel(n+1,abs(d),**setting)[0]/d**(n+1)
        assert abs(wirtinger-wanted)<2e-7
        result['derivative_checks'].append(dict(n=n,partial_z_error=abs(wirtinger-wanted),
                                               partial_w_error=abs(-wirtinger+wanted)))
    # Laplace/Bessel reduction is independent of the OPE evaluator. Test it at finite endpoints.
    for n in (1,2,3,4):
        num,err = F.kernel(n,.9,1e-5,500.,.2)
        ab = F.abel(n,.9,.2)
        bound = F.endpoint_bounds(n,.9,1e-5,500.,.2)
        assert abs(num-ab)<bound['ir']+bound['uv']+err+1e-8
    model = E.currents(-1)
    for eps in (.1,.03,.01,.003,.001):
        for r in (.6,1.,1.5):
            ir,uv = 1e-6,100/eps
            kernels = {n:F.abel(n,r,eps) for n in (1,2,3,4)}
            bounds = {n:F.endpoint_bounds(n,r,ir,uv,eps) for n in (1,2,3,4)}
            stress=F.numeric_polynomial(model['T'],3)
            computed = float(np.real(2*r**4*F.moment((stress,stress),(r,0.),
                lambda x,y,i,j:F.pole_pair(x,y,(r,0.)[i],(r,0.)[j],finite=lambda n,rr:F.abel(n,rr,eps)))))
            result['abel_convergence'].append(dict(k=3,r=r,eps=eps,ir=ir,uv=uv,
                kernels=kernels,endpoint_bounds=bounds,c_from_signed_TT=computed,
                continuum_target_for_comparison=1.8,cutoff_bias=computed-1.8))
    result['gaussian_banks'] = []
    for level in (1,2,3,4,5,10):
        polys = {x:F.numeric_polynomial(model[x],level) for x in ('e','h','f','T')}
        for eps in (.03,.003,.001):
            for configuration,positions in enumerate(CONFIGURATIONS):
                def cov(x,y,i,j):
                    return F.pole_pair(x,y,positions[i],positions[j],finite=lambda n,r:F.abel(n,r,eps))
                values = {}
                for word in ('hh','ef','ehf','efef','hhef','TT','TTT','Tef','Thh'):
                    values[word] = complex_json(F.moment([polys[x] for x in word],positions,cov))
                result['gaussian_banks'].append(dict(k=level,eps=eps,configuration=configuration,
                    positions=[complex_json(v) for v in positions],values=values))
    result['quadrature_settings'] = dict(**setting,orders=[96,192],scalar_phase_nodes=8,
                                          max_observed_refinement_change=max_quad_change)
    return result


def sampling(reporter, samples, widths, seed, configuration=0):
    positions = CONFIGURATIONS[configuration]
    settings = dict(ir=.08,uv=3.,eps=.7)
    model = E.currents(-1)
    polys = {x:F.numeric_polynomial(model[x],3) for x in ('e','h','f','T')}
    fi = F.FeatureIntegral(positions,**settings,radial=192,angular=192)
    rows = []
    for shared in (True,False):
        for width in widths:
            rng = np.random.default_rng(seed+width+100000*shared)
            blocks = []
            raw_blocks = []
            total_blocks = (samples+63)//64
            with reporter.task(total=total_blocks,description=f"Finite features m={width}, shared={shared}",unit='batches') as bar:
                for i in range(total_blocks):
                    batch = min(64,samples-i*64)
                    cov,linear = F.conditional_covariances(rng,batch,width,positions,shared,settings)
                    values = {}
                    for word in ('hh','ef','ff','TT','ehf','hhef','TTT','Tef'):
                        value = F.moment([polys[x] for x in word],positions,cov,internal=True)
                        values[word] = np.broadcast_to(value,(batch,))
                    # Explicit mixed fourth cumulant, retained in the shared finite law.
                    mixed_ops = [{(('a',0),):1.},{(('a',0),):1.},{(('b',0),):1.},{(('g',0),):1.}]
                    values['mixed'] = np.broadcast_to(F.moment(mixed_ops,positions,cov,internal=True),(batch,))
                    blocks.append({word:np.mean(val) for word,val in values.items()})
                    # Ordinary amplitudes are additionally drawn on these same frequencies.
                    amplitudes = rng.normal(size=(batch,width,3))
                    fields = {key:np.sum(row*amplitudes[:,:,None,:],axis=(1,3))/np.sqrt(width)
                              for key,row in linear.items()}
                    raw_ops = {}
                    for name,poly in polys.items():
                        raw_ops[name] = sum(c*np.prod([fields[x] for x in mon],axis=0) if mon else c
                                            for mon,c in poly.items())
                    raw_blocks.append({word:np.mean(np.prod([raw_ops[x][:,j] for j,x in enumerate(word)],axis=0))
                                       for word in ('hh','ef','TT')})
                    bar.advance(1)
            summary = {}
            for word in blocks[0]:
                vals = np.array([v[word] for v in blocks])
                mean = np.mean(vals)
                re_err = np.std(vals.real,ddof=1)/np.sqrt(len(vals))
                im_err = np.std(vals.imag,ddof=1)/np.sqrt(len(vals))
                item = dict(mean=complex_json(mean),standard_error_real=float(re_err),
                            standard_error_imag=float(im_err),blocks=len(vals),
                            max_block_absolute=float(np.max(np.abs(vals))),
                            half_sample_means=[complex_json(np.mean(v)) for v in np.array_split(vals,2)])
                item['block_means']=[complex_json(v) for v in vals]
                item['reblocked_standard_errors']={str(64*factor):{
                    'real':float(np.std(vals.reshape(-1,factor).mean(axis=1).real,ddof=1)/np.sqrt(len(vals)//factor)),
                    'imag':float(np.std(vals.reshape(-1,factor).mean(axis=1).imag,ddof=1)/np.sqrt(len(vals)//factor))}
                    for factor in (2,4) if len(vals)%factor==0 and len(vals)//factor>1}
                if word in ('hh','ef','TT','mixed'):
                    if word == 'mixed':
                        fields4 = tuple(zip((('a',0),('a',0),('b',0),('g',0)),range(4)))
                        target = fi.finite(fields4,width,shared)
                    else:
                        target = fi.polynomial([polys[x] for x in word],width,shared)
                    item['finite_integral_reference'] = complex_json(target)
                    item['error_real_in_observed_SE'] = float((mean.real-target.real)/re_err) if re_err else None
                    item['error_imag_in_observed_SE'] = float((mean.imag-target.imag)/im_err) if im_err else None
                summary[word] = item
            raw_summary={}
            for word in raw_blocks[0]:
                vals=np.array([v[word] for v in raw_blocks])
                raw_summary[word]=dict(mean=complex_json(vals.mean()),
                    standard_error_real=float(vals.real.std(ddof=1)/np.sqrt(len(vals))),
                    standard_error_imag=float(vals.imag.std(ddof=1)/np.sqrt(len(vals))),
                    block_means=[complex_json(v) for v in vals])
            rows.append(dict(shared=shared,width=width,samples=samples,seed=seed+width+100000*shared,
                             conditional_amplitude_integrated=summary,
                             raw_network_estimates=raw_summary))
    return dict(level=3,configuration=configuration,positions=[complex_json(z) for z in positions],settings=settings,rows=rows,
                description='Fresh frequencies and phases; exact conditional amplitude integration includes self contractions and repeated features. Raw network means use fresh ordinary Gaussian amplitudes on the same features. No U-statistic.')




def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,default=ROOT/'tmp/section2/results')
    ap.add_argument('--samples',type=int,default=4096)
    ap.add_argument('--widths',type=int,nargs='+',default=[8,32,128])
    ap.add_argument('--seed',type=int,default=2026100101)
    ap.add_argument('--configuration',type=int,choices=(0,1,2),default=0)
    args = ap.parse_args()
    if args.samples < 128 or args.samples % 64 or min(args.widths)<1:
        ap.error('samples must be >=128 and divisible by 64; widths must be positive')
    args.output.mkdir(parents=True,exist_ok=False)
    protocol = dict(cpu_only=True,level_bank=[1,2,3,4,5,10],samples=args.samples,widths=args.widths,seed=args.seed,
                    configuration=args.configuration,positions=[complex_json(v) for v in CONFIGURATIONS[args.configuration]],
                    limits='m -> infinity at finite cutoffs; endpoints at positive momentum damping; damping -> zero at separated positions',
                    normalization='A_b=2 sqrt(L/v_b), A_g=sqrt(L/(i v_g)); no fitting',
                    finite_law=dict(ir=.08,uv=3.,eps=.7,alpha=0),
                    current_readouts={x:E.serialize(E.currents(-1)[x]) for x in ('e','h','f','T')})
    dump(args.output/'protocol.json',protocol)
    dump(args.output/'source_manifest.json',source_manifest())
    (args.output/'protocol.sha256').write_text(hashlib.sha256((args.output/'protocol.json').read_bytes()).hexdigest()+'\n')
    reporter = ProgressRun(name='Independent neural Wakimoto audit',description='Exact algebra, actual spectral integrals, finite features; CPU')
    status = 'failed'
    try:
        with reporter, reporter.task(total=3,description='Wakimoto audit phases',unit='phases') as bar:
            dump(args.output/'exact.json',symbolic()); dump(args.output/'bilinear.json',bilinear()); bar.advance(1)
            dump(args.output/'spectral.json',spectral()); bar.advance(1)
            dump(args.output/'sampling.json',sampling(reporter,args.samples,args.widths,args.seed,args.configuration)); bar.advance(1)
        status = 'completed'
    except KeyboardInterrupt:
        status = 'cancelled'
        raise
    finally:
        dump(args.output/'run.json',dict(status=status,recorded_utc=datetime.now(timezone.utc).isoformat()))
    print('Saved exact, spectral and fresh finite-width audit results to',args.output)


if __name__ == '__main__':
    main()

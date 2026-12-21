"""Offline checks for the parameter-sharing study."""
from fractions import Fraction as F
from itertools import product
import math
import numpy as np
import pytest
import sharing_study as s
from readout_circuit import Circuit
from spectral import SpectralLaw

def elementary_expression(atoms,common):
    engine=Circuit();engine.lambdas={"b0":F(1),"b1":F(1)}
    reducer=s.SharingReducer(engine,(0,1),common_amplitudes=common)
    positioned=tuple((k,"b0" if common else sid,d,i,sid) for k,sid,d,i in atoms)
    root=reducer.wick(tuple(sorted(positioned)))
    expression={tuple(sorted(reducer.kernel_patterns[n][0] for n in monomial)):(F(c),F(0))
        for monomial,c in reducer.expand_kernels(root).items()}
    return expression

def graph_value(atoms,law,positions,width=1):
    expression=elementary_expression(atoms,law.amplitudes=="shared")
    graph=s.compile_graph(expression,2,law)
    radial=s.SharingRadial([.37],positions,ir=.09,uv=3.8,epsilon=.4,regulator="symmetric",order=32)
    coefficients,_=s.evaluate_dag(graph,radial)
    return np.polynomial.polynomial.polyval(1/width,coefficients)[0]

@pytest.mark.parametrize("freq",["shared","independent"])
def test_common_amplitudes_actual_fourth_moment(freq):
    positions=(.2+.1j,-.1+.3j)
    atoms=(("s","b0",0,0),("s","b0",0,1),("s","b1",0,0),("s","b1",0,1))
    common=s.Law(freq,"independent","shared")
    independent=s.Law(freq,"independent","independent")
    actual=graph_value(atoms,common,positions)
    control=graph_value(atoms,independent,positions)
    np.testing.assert_allclose(actual,3*control,rtol=2e-12,atol=2e-12)
    law=SpectralLaw(.37,.4,.09,3.8,"symmetric",32)
    z,w=positions;r=abs(z-w);angle=np.angle(z-w)
    if freq=="shared":expected=6*law.L*np.exp(-4j*angle)*law.radial_integral(3-2*law.alpha,4,2*r)
    else:
        kernel=2*np.exp(-2j*angle)*law.radial_integral(1,2,r)
        expected=3*kernel**2
    np.testing.assert_allclose(actual,expected,rtol=2e-12,atol=2e-12)

def literal_block(atoms,law,positions):
    """Literal angular/phase quadrature; no Bessel or Fourier sign engine."""
    counts={sid:sum(a[1]==sid for a in atoms) for sid in ("b0","b1")}
    if law.amplitudes=="independent" and any(n%2 for n in counts.values()):return 0j
    if len(atoms)%2:return 0j
    gaussian=math.prod(math.prod(range(1,n,2)) for n in (counts.values() if law.amplitudes=="independent" else [len(atoms)]))
    spectral=SpectralLaw(.37,.4,.09,3.8,"symmetric",32)
    p,weights=np.polynomial.legendre.leggauss(32);p=.09+(p+1)*(3.8-.09)/2
    weights=weights*(3.8-.09)/2*np.exp(spectral.log_regulator(p))*p**(2*spectral.alpha-1)/spectral.L
    theta=np.arange(96)*2*np.pi/96;phase=np.arange(8)*2*np.pi/8
    W=p[:,None]*np.exp(1j*theta[None,:]);weight=weights[:,None]/96
    def at_frequency(selected,deltas):
        result=np.ones(W.shape,complex)
        for _,sid,d,slot in selected:
            assert d==0
            x=2*np.real(W*positions[slot])+deltas[sid]
            result*=2j*np.sqrt(spectral.L)*W*p[:,None]**(-spectral.alpha)*np.sin(x)
        return np.sum(result*weight)
    values=[]
    for a in phase:
        for b in ([a] if law.phases=="shared" else phase):
            deltas={"b0":a,"b1":b}
            if law.frequencies=="shared":values.append(at_frequency(atoms,deltas))
            else:values.append(math.prod(at_frequency([v for v in atoms if v[1]==sid],deltas) for sid in counts if counts[sid]))
    return gaussian*np.mean(values)

@pytest.mark.parametrize("law",s.LAWS)
def test_literal_neuron_assignments_and_phase_frequency_controls(law):
    # All local regulated means vanish here except ISS. Use different insertion
    # slots per species so the full-ensemble ordering correction is explicit.
    positions=(.2+.1j,-.1+.3j)
    atoms=(("s","b0",0,0),("s","b0",0,1),("s","b1",0,0),("s","b1",0,1))
    for width in (1,2):
        total=0j
        for assignment in product(range(width),repeat=4):
            total+=math.prod(literal_block([a for a,j in zip(atoms,assignment) if j==neuron],law,positions) for neuron in set(assignment))/width**2
        if law.id=="ISS":
            kz=literal_block((atoms[0],atoms[2]),law,positions)
            kw=literal_block((atoms[1],atoms[3]),law,positions)
            # Normal order each insertion: E[(s1s2-Kz)(s1s2-Kw)].
            total-=kz*kw
        np.testing.assert_allclose(graph_value(atoms,law,positions,width),total,rtol=2e-10,atol=2e-10)

def test_odd_species_mixed_covariance_and_local_subtraction():
    positions=(.2+.1j,-.1+.3j);law=s.BYID["ISS"]
    atoms=(("s","b0",0,0),("s","b1",0,1))
    value=graph_value(atoms,law,positions)
    np.testing.assert_allclose(value,literal_block(atoms,law,positions),rtol=2e-10,atol=2e-10)
    assert abs(value)>1e-3
    assert abs(graph_value((("s","b0",0,0),("s","b1",0,0)),law,positions))<1e-12

def test_batch_radial_matches_original_single_setting():
    configs=np.array([[0,.02],[.5,0],[1,.2],[-1.5,.001]])
    point=(.2+.1j,-.1+.3j)
    for regulator in s.REGULATORS:
        batch=s.BatchRadial(configs,point,regulator,24)
        for symbol in ((1,2,(1,-1)),(2,4,(2,-2)),(.5,1,(1,0)),(1.5,3,(1,-2))):
            actual=batch.radial(symbol)
            for i,(a,e) in enumerate(configs):
                single=s.SharingRadial([a],point,ir=.01,uv=1000,epsilon=e,regulator=s.REGULATORS[regulator],order=24)
                np.testing.assert_allclose(actual[i],single.radial(symbol)[0],rtol=3e-12,atol=3e-8)

def test_counts_and_deduplication():
    assert {l.id:l.counts(5,15)["total"] for l in s.LAWS}==dict(SSS=34,SSI=38,SIS=38,SII=42,ISS=72,ISI=76,IIS=76,III=80)
    assert len(s.laws("W"))==2 and len(s.laws("C"))==7

@pytest.mark.parametrize("law",s.LAWS)
def test_exchangeable_pool_reduction_preserves_full_coefficients(law):
    from sharing_label_reduction import normalize_expression
    atoms=(("s","b0",0,0),("s","b0",0,1),("s","b1",0,0),("s","b1",0,1))
    expression=elementary_expression(atoms,law.amplitudes=="shared")
    # Exercise transport of normalization radicals as well as pool incidence.
    expression={tuple((a,F(2,3) if i==0 else r) for i,(a,r) in enumerate(labels)):c for labels,c in expression.items()}
    reduced=normalize_expression(expression,law)
    results=[]
    for expr in (expression,reduced):
        graph=s.compile_graph(expr,2,law)
        radial=s.SharingRadial([-.5,.37,1.],(.2+.1j,-.1+.3j),ir=.09,uv=3.8,epsilon=.4,regulator="symmetric",order=24)
        results.append(s.evaluate_dag(graph,radial)[0])
    np.testing.assert_allclose(results[0],results[1],rtol=3e-12,atol=3e-12)

@pytest.mark.parametrize('lawid',['ISS','ISI','IIS','III'])
def test_independent_ghost_factorization_keeps_complete_width_polynomial(lawid,conditional_tt):
    from sharing_label_reduction import compile_factorized,normalize_expression
    law=s.BYID[lawid]
    # A full C TT readout checks mixed scalar/ghost terms and ISS centering.
    expression=normalize_expression(conditional_tt[law.amplitudes],law)
    results=[]
    for graph in (s.compile_graph(expression,2,law),compile_factorized(expression,2,law)):
        radial=s.SharingRadial([0.,.5,1.],(.2+.1j,-.1+.3j),ir=.09,uv=3.8,epsilon=.4,regulator='symmetric',order=24)
        results.append(s.evaluate_dag(graph,radial)[0])
    np.testing.assert_allclose(results[0],results[1],rtol=2e-11,atol=2e-10)

@pytest.fixture(scope='module')
def conditional_tt():
    s.old.select('gmpy2')
    return {a:s.compile_conditional('C',('T','T'),a=='shared')[0] for a in ('shared','independent')}

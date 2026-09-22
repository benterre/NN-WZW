"""Independent combinatorial and algebraic checks; no production relay needed."""
from atlas import *
import pytest

@pytest.mark.parametrize('n,k',[(2,2),(2,3),(3,2),(4,2),(3,3)])
def test_cartan_reduction_against_generic_species_compiler(n,k):
    pair=build_pair(n,k,stress=False);hs=cartan_vectors(n)
    for rep,model in pair.items():
        r,level=(n,k) if rep=='A' else (n*k,1);hh=hs if rep=='A' else [tuple(x for x in h for _ in range(k)) for h in hs]
        specs=generator_specs(n)
        for indices in [(0,0),(0,0,min(1,len(hs)-1)),(0,0,len(hs)-1,len(hs)-1)]:
            ops=[cp(current(model['matrix'],specs[f'H{i}'])) for i in indices]
            generic=expression_recipe(compile_exact(ops,model['lambdas']))[0]
            assert generic==cartan_moment(r,level,hh,indices)

@pytest.mark.parametrize('n,k',CORE+EXTENSION)
def test_all_order_root_tensor_scaling(n,k):
    hs=cartan_vectors(n);lift=[tuple(x for x in h for _ in range(k)) for h in hs]
    for order in [2,3,4,6]:
        aa=cartan_components(n,k,hs[-1])[1];bb=cartan_components(n*k,1,lift[-1])[1]
        assert sum(x**order for x in bb)==k*k*sum(x**order for x in aa)
    a=sum(w*w*lam for w,lam in cartan_components(n,k,hs[-1])[0]);b=sum(w*w*lam for w,lam in cartan_components(n*k,1,lift[-1])[0]);tr=sum(x*x for x in hs[-1]);assert a==(n+k)*tr;assert b==k*(n*k+1)*tr

def test_identity_control():
    for n in [2,3]:
        p=build_pair(n,1)
        assert p['A']['matrix']==p['B']['matrix'];assert p['A']['stress']==p['B']['stress'];assert not p['B']['Q']

def test_independent_angular_quadrature_cartan_pair():
    from scipy.special import jv
    law=Law();alpha=.73;z,w=POSITIONS[0][:2];p,weights=law.quadrature(32)
    eng=Engine(law,[alpha],POSITIONS[0],order=24)
    aa=cartan_moment(2,3,cartan_vectors(2),(0,0));cc,_=eng.expression({'__radial__':aa})
    # The prior report's dimensionless K1,K2 benchmark is independently
    # evaluated from their defining finite-annulus Bessel integrals.
    d=z-w;K1=2*abs(d)*np.sum(weights*p*jv(1,2*abs(d)*p));K2=2*abs(d)**2*np.sum(weights*p*p*jv(2,2*abs(d)*p))
    assert abs(cc[0,0]*d*d-(2.5*K2-K1*K1))<2e-12

def test_proper_normal_products_not_elementary_products():
    p=build_pair(2,2)
    assert p['B']['Q']
    assert matrix_sugawara(p['A']['matrix'],2,p['A']['lambdas'])==p['A']['stress']
    w=ExactWick(p['B']['lambdas']);h=current(p['B']['matrix'],generator_specs(2)['H0'])
    assert not ope(w,p['B']['Q'],h)


@pytest.mark.parametrize('n,k',[(2,3),(3,2),(4,2)])
def test_large_diagonal_constructor_matches_full_recursion(n,k):
    from large_cartan import build_large_pair,embedding_checks
    full=build_pair(n,k,stress=False);small=build_large_pair(n,k)
    for rep in ['A','B']:
        for name,spec in generator_specs(n).items():
            if name.startswith('H'):assert current(full[rep]['matrix'],spec)==current(small[rep]['matrix'],spec)
    assert embedding_checks(n,k,small)

def test_original_full_bank_lift_baseline_and_midpoint():
    path=HERE/'lift_full_bank_results/results.json'
    if not path.exists():pytest.skip('Executed full-bank artefact is not available')
    rows=json.loads(path.read_text(encoding='utf-8'))['rows']
    c=next(x for x in rows if x['positions']=='original' and x['alpha']==1.04 and x['lift']=='coset')
    mid=next(x for x in rows if x['positions']=='original' and x['alpha']==1.04 and x['lift']=='midpoint')
    assert abs(c['full_bank_width_RMS']-.00866797016337)<1e-13
    assert mid['full_bank_width_RMS']>c['full_bank_width_RMS']
    assert mid['stress_sectors']["('T', 'T')"]['exact_degrees']==[0,1,2]

def test_reversed_radial_wave_canonicalization():
    path=HERE/'lift_results/recipes.pkl'
    if not path.exists():pytest.skip('Executed lift artefact is not available')
    with path.open('rb') as f:banks=pickle.load(f)
    for bank in banks.values():assert bank['SC']==remap(bank['CS'],(1,0))

"""Independent exact checks for the derivative atlas stress extension."""
from fractions import Fraction as F
import pickle
import pytest
from stress_recipes import LazyParent, tt_recipe, compile_tt_exact, cp, MULTIRANK
from exact_readout import recursive, compile_exact, field, mul, add, scale, derivative
from symbolic_degrees import expression_recipe, moment_recipe

@pytest.mark.parametrize('rank,level',[(2,1),(3,4),(6,1),(8,2)])
def test_lazy_entries_match_original_full_recursive_matrix(rank,level):
    lazy=LazyParent(rank,level)
    matrix,stress,lambdas=recursive(rank,level)
    assert all(lazy.entry(i,j)==matrix[i][j] for i in range(rank) for j in range(rank))
    assert lazy.stress()==stress
    assert lazy.lambdas==lambdas
    lazy.entry.cache_clear()


def test_pruning_preserves_non_gaussian_one_point_terms():
    # p²q² and q⁴ have nonzero finite-width moments despite Gaussian zeros.
    assert moment_recipe((('p',0,0),('p',0,0),('q',0,0),('q',0,0)))
    assert moment_recipe((('q',0,0),)*4)
    assert not moment_recipe((('p',0,0),('q',0,0)))
    p=field('p','g0');q=field('q','g0');r=field('p','g1');s=field('q','g1');b=field('s','b0')
    stress=add(mul(p,p,q,q),scale(mul(q,q,q,q),F(2)),mul(r,r,s,s),mul(p,q,r,s),mul(b,b),derivative(b))
    slow=expression_recipe(compile_exact([cp(stress),cp(stress)],{'b0':F(3,2)}))[0]
    fast=expression_recipe(compile_tt_exact(stress,{'b0':F(3,2)})[0])[0]
    assert fast==slow


def test_production_agrees_all_frozen_core_stress_recipes():
    here=MULTIRANK/'width_alpha_atlas'/'derivatives'/'stress_work'
    if not (here/'production'/'recipes.pkl').exists():pytest.skip('Production extension not yet written')
    with (here/'production'/'recipes.pkl').open('rb') as f:got=pickle.load(f)
    with (MULTIRANK/'algebra'/'results'/'recipes.pkl').open('rb') as f:frozen=pickle.load(f)
    core=[label for label,bank in frozen.items() if 'TT' in bank['A']]
    assert len(core)==14
    for label in core:
        for rep in ('A','B'):assert got[label][rep]==frozen[label][rep]['TT']

@pytest.mark.parametrize('n,k',[(2,9),(3,8),(4,6),(6,4),(8,3)])
def test_large_denominator_trace_is_exactly_zero(n,k):
    lazy=LazyParent(n*k)
    denominator=lazy.denominator(n,k)
    assert add(*(denominator[i][i] for i in range(k)))=={}
    lazy.entry.cache_clear()

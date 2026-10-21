"""Independent field-OPE, affine-Ward, descendant and negative-control checks.

The forward side contracts saved Wakimoto polynomials.  The reference side
uses numerical Lie matrices and an independent affine Ward recursion.  They
are compared only after the forward calculation; neither replaces finite
feature means. All polynomial identities here are tolerance-based checks.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import time

import numpy as np

from models import (ROOT, build_models, common_parent, complex_poly,
                    export_models, numeric_model, numeric_generator, to_wick_polynomial)
from freefields import Wick, add, scale, derivative, field, matrix_current, su_basis
from descendants import DerivedModes, words_at_grade
from covariance_matched_control import make_wrong
from direct_wzw_progress import progress_run, configuration_presence

POSITIONS = (
    (1.37+.19j, .71-.13j, -.23+.31j, -.83-.17j),
    (1.63-.11j, .39+.29j, -.41-.27j, -1.09+.23j),
)


def continuum_moment(model, operator_labels, positions, connected=False):
    """Independent CFT target for J, normalized Eij, and up to three T fields.

    Eij means R E_ij R / sqrt(2), so its paired-root trace is 1/2.
    This routine is explicitly a benchmark: level and central charge are
    target inputs here and never enter finite neural moment compilation.
    """
    labels=tuple(operator_labels); positions=tuple(map(complex,positions))
    if len(labels)!=len(positions) or len(set(positions))!=len(positions):
        raise ValueError('Need distinct positions, one per operator.')
    n,k=model['n'],model['k']
    def generator(label):
        if label.startswith('J'):
            index=int(label[1:])-1
            return numeric_generator(model['generators'][index],model['generator_scales'][index],n)
        if label.startswith('E') and len(label)==3:
            i,j=int(label[1])-1,int(label[2])-1
            if i==j or not (0<=i<n and 0<=j<n):
                raise ValueError(label)
            value=np.zeros((n,n),complex);value[n-1-i,n-1-j]=1/np.sqrt(2)
            return value
        raise ValueError(f'Unsupported current label {label!r}')
    def current_moment(matrices,locations):
        if not matrices:return 1.+0j
        if len(matrices)==1:return 0j
        result=0j
        for j in range(1,len(matrices)):
            distance=locations[0]-locations[j]
            result+=k*np.trace(matrices[0]@matrices[j])/distance**2*current_moment(
                matrices[1:j]+matrices[j+1:],locations[1:j]+locations[j+1:])
            commutator=matrices[0]@matrices[j]-matrices[j]@matrices[0]
            if np.any(commutator):
                result+=current_moment(matrices[1:j]+[commutator]+matrices[j+1:],locations[1:])/distance
        return result
    number_t=labels.count('T')
    central=k*(n*n-1)/(k+n)
    if number_t==0:
        value=current_moment([generator(label) for label in labels],list(positions))
        if connected and len(labels)==4:
            for a,b,c,d in [(0,1,2,3),(0,2,1,3),(0,3,1,2)]:
                value-=continuum_moment(model,[labels[a],labels[b]],[positions[a],positions[b]])*continuum_moment(model,[labels[c],labels[d]],[positions[c],positions[d]])
        elif connected and len(labels)!=4:
            raise ValueError('Connected reference currently specifies four currents.')
        return value
    if len(labels)==1:return 0j
    if number_t==len(labels)==2:return central/2/(positions[0]-positions[1])**4
    if number_t==len(labels)==3:
        return central/np.prod([(positions[a]-positions[b])**2 for a,b in [(0,1),(0,2),(1,2)]])
    if len(labels)==2 or number_t==2 and len(labels)==3:return 0j
    if number_t==1 and len(labels)==3:
        index=labels.index('T');others=[i for i in range(3) if i!=index]
        a,b=others;zt=positions[index]
        return k*np.trace(generator(labels[a])@generator(labels[b]))/(zt-positions[a])**2/(zt-positions[b])**2
    raise ValueError('This reference supports currents through order four and TJ,TT,TJJ,TTT.')


def norm(poly):
    return max(map(abs, poly.values()), default=0.)


def complex_json(value):
    return [float(np.real(value)), float(np.imag(value))]


def lie_data(generators, level):
    central = np.array([[level*np.trace(a@b) for b in generators] for a in generators])
    bracket = np.array([[[2*np.trace((a@b-b@a)@c) for c in generators]
                         for b in generators] for a in generators])
    bracket[abs(bracket)<1e-13] = 0
    return central, bracket


def ward_reference(indices, positions, central, bracket):
    """Affine Ward recurrence using only generator traces and benchmark level."""
    @lru_cache(None)
    def moment(colors, locations):
        if not colors:
            return 1.+0j
        if len(colors)==1:
            return 0j
        first = colors[0]
        total = 0j
        for j in range(1, len(colors)):
            distance = locations[0]-locations[j]
            other = colors[j]
            total += central[first,other]/distance**2 * moment(
                colors[1:j]+colors[j+1:], locations[1:j]+locations[j+1:])
            for new, coefficient in enumerate(bracket[first,other]):
                if coefficient:
                    total += coefficient/distance * moment(
                        colors[1:j]+(new,)+colors[j+1:], locations[1:])
        return total
    return moment(tuple(indices), tuple(positions))


def compare_current_ope(model, wick, progress):
    currents = model['currents']
    central, bracket = lie_data(model['generator_matrices'], model['k'])
    errors = []
    measured_central = np.zeros_like(central)
    with progress.task(model['id']+' complete ordered current OPEs',
                       total=len(currents)**2, unit='OPEs') as task:
        for a,b in product(range(len(currents)), repeat=2):
            actual = wick.ope(currents[a],currents[b])
            measured_central[a,b] = actual.get(2,{}).get((),0)
            expected = add(*(scale(j,-coefficient) for j,coefficient in zip(currents,bracket[a,b])))
            errors.append(max(norm(add(actual.get(1,{}),expected)),
                              norm(add(actual.get(2,{}),{():-central[a,b]})),
                              max((norm(v) for p,v in actual.items() if p>2),default=0.)))
            task.advance()
    return {'ordered_ope_count':len(errors), 'maximum_current_ope_error':max(errors)}, central, bracket, measured_central


def tensor_checks(model, wick, central, bracket, progress, arrays):
    currents = model['currents']; count=len(currents)
    result = {'fresh_position_errors':[]}
    for position_index,positions in enumerate(POSITIONS):
        values = {}
        with progress.task(f"{model['id']} tensors at fresh points {position_index+1}",
                           total=count**2+count**3,unit='components') as task:
            for order in (2,3):
                field_tensor=np.zeros((count,)*order,complex)
                reference=np.zeros_like(field_tensor)
                for indices in product(range(count),repeat=order):
                    field_tensor[indices]=wick.moment([currents[i] for i in indices],positions[:order])
                    reference[indices]=ward_reference(indices,positions[:order],central,bracket)
                    task.advance()
                arrays[f"{model['id']}_p{position_index}_J{order}"]=field_tensor
                arrays[f"{model['id']}_p{position_index}_J{order}_reference"]=reference
                values[f'J{order}']=float(np.max(abs(field_tensor-reference)))
        choices=[(0,1,0,1),(0,0,count-1,count-1),(0,1,2,0)]
        if count==8:
            choices += [(0,5,3,7),(2,7,2,7),(3,4,5,6)]
        fourth=[]
        for indices in choices:
            actual=wick.moment([currents[i] for i in indices],positions)
            expected=ward_reference(indices,positions,central,bracket)
            disconnected=0j
            for i,j,a,b in [(0,1,2,3),(0,2,1,3),(0,3,1,2)]:
                disconnected += wick.moment([currents[indices[i]],currents[indices[j]]],[positions[i],positions[j]])*wick.moment([currents[indices[a]],currents[indices[b]]],[positions[a],positions[b]])
            expected_disconnected=sum(central[indices[i],indices[j]]*central[indices[a],indices[b]]/
                                      (positions[i]-positions[j])**2/(positions[a]-positions[b])**2
                                      for i,j,a,b in [(0,1,2,3),(0,2,1,3),(0,3,1,2)])
            fourth.append({'indices':indices,'value':complex_json(actual),
                           'connected':complex_json(actual-disconnected),
                           'absolute_error':float(abs(actual-expected)),
                           'connected_error':float(abs(actual-disconnected-expected+expected_disconnected))})
        values['selected_fourth']=fourth
        if count==8:
            roots=[add(currents[0],scale(currents[1],1j)),
                   add(currents[5],scale(currents[6],1j)),
                   add(currents[3],scale(currents[4],-1j))]
            root_value=wick.moment(roots,positions[:3])
            root_reference=sum(c*ward_reference(ix,positions[:3],central,bracket)
                               for (a,ca),(b,cb),(d,cd) in product(
                                   [(0,1),(1,1j)],[(5,1),(6,1j)],[(3,1),(4,-1j)])
                               for ix,c in [( (a,b,d), ca*cb*cd)])
            values['three_root_cycle']={'value':complex_json(root_value),
                                         'reference':complex_json(root_reference),
                                         'absolute_error':float(abs(root_value-root_reference))}
        result['fresh_position_errors'].append(values)
    return result


def stress_checks(model, wick, progress):
    stress=model['stress']; currents=model['currents']
    with progress.task(model['id']+' stress polynomials',total=3+len(currents),unit='checks') as task:
        tt=wick.ope(stress,stress)
        central=2*tt.get(4,{}).get((),0)
        residual=max(norm(add(tt.get(2,{}),scale(stress,-2))),
                     norm(add(tt.get(1,{}),scale(derivative(stress),-1))),
                     max((norm(v) for p,v in tt.items() if p not in (1,2,4)),default=0.))
        task.advance()
        tj=[]
        for current in currents:
            actual=wick.ope(stress,current)
            tj.append(max(norm(add(actual.get(2,{}),scale(current,-1))),
                          norm(add(actual.get(1,{}),scale(derivative(current),-1))),
                          max((norm(v) for p,v in actual.items() if p not in (1,2)),default=0.)))
            task.advance()
        positions=POSITIONS[1]
        ttt=wick.moment([stress]*3,positions[:3])
        expected_ttt=central/np.prod([(positions[i]-positions[j])**2 for i,j in [(0,1),(0,2),(1,2)]])
        task.advance()
        rows=[]
        for index in ([0,1,2] if len(currents)==3 else [0,2,3,5,7]):
            t_jj=wick.moment([stress,currents[index],currents[index]],positions[:3])
            jlevel=wick.moment([currents[index]]*2,[1.,0.])
            target=jlevel/(positions[0]-positions[1])**2/(positions[0]-positions[2])**2
            rows.append({'current':index,'TJJ':complex_json(t_jj),'error':float(abs(t_jj-target)),
                         'TJ':complex_json(wick.moment([stress,currents[index]],positions[:2]))})
        task.advance()
    return {'measured_central_charge':complex_json(central), 'TT_polynomial_error':residual,
            'maximum_weight_one_error':max(tj),'TTT':complex_json(ttt),
            'TTT_error':float(abs(ttt-expected_ttt)),'mixed_checks':rows}


def mode_checks(model, progress, arrays):
    with progress.task(model['id']+' measured modes and vacuum Gram',total=1,unit='models') as task:
        modes=DerivedModes(model['currents'])
        maximum_grade=4 if model['n']==2 else 3
        grades=[]
        for grade in range(1,maximum_grade+1):
            words=words_at_grade(grade,len(model['currents']))
            gram=modes.gram(words)
            arrays[f"{model['id']}_gram_grade{grade}"]=gram
            eigenvalues=np.linalg.eigvalsh((gram+gram.conj().T)/2)
            grades.append({'grade':grade,'dimension':len(words),
                           'rank_tolerance_1e-8':int(np.sum(eigenvalues>1e-8)),
                           'min_eigenvalue':float(eigenvalues[0]),
                           'hermitian_error':float(np.max(abs(gram-gram.conj().T)))})
        xy=(0,1) if model['n']==2 else (3,4)
        power=model['k']+1
        terms=[(tuple((xy[i],-1) for i in choices),1j**sum(choices))
               for choices in product((0,1),repeat=power)]
        norm_value=sum(c.conjugate()*d*modes.inner(a,b) for a,c in terms for b,d in terms)
        overlaps=[sum(c*modes.inner(word,state) for state,c in terms) for word in words]
        task.advance()
    return {'closure_error':modes.closure_residual,'grades':grades,
            'focused_highest_root_null_grade':power,'null_norm':complex_json(norm_value),
            'maximum_null_overlap':float(max(map(abs,overlaps))),
            'quotient_scope':'Numerical unitary Gram checks through stated grade. All-grade simple quotient relies on integrable vacuum branching, not auxiliary zero norm.'}


def negative_control(model):
    if model['n']==2:
        wrong=make_wrong(model,.1)['currents']
        construction='historical three-current parent-scalar mixture preserved'
    else:
        scalar_names=[name for kind,name in model['fields'] if kind=='s']
        coefficients=np.array([[j.get((('s',s,0),),0) for s in scalar_names] for j in model['currents']])
        _,_,vectors=np.linalg.svd(coefficients.real,full_matrices=True)
        gaussian=add(*(scale(field('s',s),c) for s,c in zip(scalar_names,vectors[-1])))
        wrong=list(model['currents']);wrong[0]=add(scale(wrong[0],np.cos(.1)),scale(gaussian,np.sin(.1)))
        construction='one-current mixture with scalar orthogonal to both SU(3) Cartans'
    wick=Wick(); expected=model['k']/2*np.eye(len(wrong))
    observed=np.array([[wick.moment([a,b],[1.,0.]) for b in wrong] for a in wrong])
    try:
        DerivedModes(wrong)
        closed=True
    except ValueError:
        closed=False
    return {'construction':construction,'angle':.1,'maximum_covariance_error':float(np.max(abs(observed-expected))),
            'affine_closure':closed,'scope':'continuum covariance-matched negative control, not finite-law equality'}


def coefficient_mutation_check(model):
    """A one-coefficient intervention must alter the actual forward output."""
    original=model['currents'][0];wick=Wick()
    before=wick.moment([original,original],[1.,0.])
    for monomial in sorted(original,key=lambda m:(len(m),m)):
        mutated=dict(original);mutated[monomial]*=1.01
        after=wick.moment([mutated,mutated],[1.,0.])
        if abs(after-before)>1e-9:
            return {'monomial':monomial,'multiplier':1.01,
                    'before':complex_json(before),'after':complex_json(after),
                    'absolute_change':float(abs(after-before))}
    raise AssertionError('No tested one-coefficient intervention changed the field-based correlator.')


def parent_checks(progress, full=True):
    parent=common_parent(); matrix=[]
    for row in parent['matrix']:
        matrix.append([to_wick_polynomial(complex_poly(poly),parent['lambdas']) for poly in row])
    stress=to_wick_polynomial(parent['stress'],parent['lambdas'])
    generators=su_basis(6)
    currents=[matrix_current(matrix,g) for g in generators]
    pairs=list(product(range(35),repeat=2)) if full else [(0,0),(0,1),(1,30),(30,31)]
    errors=[];wick=Wick()
    with progress.task('SU(6) parent ordered OPEs',total=len(pairs),unit='OPEs') as task:
        for a,b in pairs:
            actual=wick.ope(currents[a],currents[b])
            bracket=matrix_current(matrix,generators[a]@generators[b]-generators[b]@generators[a])
            errors.append(max(norm(add(actual.get(1,{}),scale(bracket,-1))),
                              norm(add(actual.get(2,{}),{():-np.trace(generators[a]@generators[b])})),
                              max((norm(v) for p,v in actual.items() if p>2),default=0.)))
            task.advance()
    central=2*wick.moment([stress,stress],[1.,0.])
    return {'ordered_ope_count':len(pairs),'maximum_parent_ope_error':max(errors),
            'measured_parent_central_charge':complex_json(central)}


def embedding_checks(models, progress):
    a=models['B23'];b=models['B32'];wick=Wick()
    xs=[np.kron(t,np.eye(3)) for t in a['generator_matrices']]
    ys=[np.kron(np.eye(2),t) for t in b['generator_matrices']]
    result={'commutator_matrix_error':max(float(np.max(abs(x@y-y@x))) for x in xs for y in ys),
            'cross_trace_error':max(abs(np.trace(x@y)) for x in xs for y in ys),
            'X_trace_error':float(np.max(abs(np.array([[np.trace(x@y) for y in xs] for x in xs])-1.5*np.eye(3)))),
            'Y_trace_error':float(np.max(abs(np.array([[np.trace(x@y) for y in ys] for x in ys])-np.eye(8))))}
    errors=[]; stress_errors=[]
    with progress.task('Same-parent commutant OPEs',total=24+11,unit='OPEs') as task:
        for j,d in product(a['currents'],b['currents']):
            errors.extend(norm(v) for v in wick.ope(j,d).values());task.advance()
        for stress,denominators in [(a['stress'],b['currents']),(b['stress'],a['currents'])]:
            for d in denominators:
                stress_errors.extend(norm(v) for v in wick.ope(stress,d).values());task.advance()
    result['physical_denominator_ope_error']=max(errors,default=0.)
    result['coset_stress_denominator_ope_error']=max(stress_errors,default=0.)
    result['cross_trace_error']=float(result['cross_trace_error'])
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--require-relay',action='store_true')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter();arrays={};result={'checks':'floating polynomial tolerance 2e-8, distinct from exact rational construction',
            'configuration_present':configuration_presence(),'models':{}}
    def save():
        (args.output/'continuum.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        np.savez_compressed(args.output/'continuum_tensors.npz',**arrays)
    with progress_run('Reciprocal bosonic cosets: continuum audit',
                      'Actual free-field contractions, independent Ward tensors and physical nulls',
                      require_connected=args.require_relay,close_timeout=5) as progress:
        result['relay_connected']=progress.wait_connected(timeout=10)
        with progress.task('Freeze four exact readouts',total=1,unit='phase') as task:
            export_models(args.output/'readouts');task.advance()
        models={name:numeric_model(model) for name,model in build_models().items()}
        result['parent']=parent_checks(progress,full=not args.smoke);save()
        result['embedding']=embedding_checks(models,progress);save()
        for name,model in models.items():
            if args.smoke and name not in ('A23','A32'):
                continue
            wick=Wick()
            checks,central,bracket,measured=compare_current_ope(model,wick,progress)
            arrays[name+'_measured_central']=measured
            checks.update(tensor_checks(model,wick,central,bracket,progress,arrays))
            checks['stress']=stress_checks(model,wick,progress)
            checks['modes']=mode_checks(model,progress,arrays)
            checks['coefficient_mutation']=coefficient_mutation_check(model)
            if name.startswith('B'):
                checks['negative_control']=negative_control(model)
            result['models'][name]=checks;save()
            assert checks['maximum_current_ope_error']<2e-8
            assert checks['stress']['TT_polynomial_error']<2e-8
            assert checks['stress']['maximum_weight_one_error']<2e-8
            assert checks['modes']['maximum_null_overlap']<2e-8
            for fresh in checks['fresh_position_errors']:
                assert fresh['J2']<2e-8 and fresh['J3']<2e-8
                assert all(row['absolute_error']<2e-8 and row['connected_error']<2e-8
                           for row in fresh['selected_fourth'])
                if 'three_root_cycle' in fresh:
                    assert fresh['three_root_cycle']['absolute_error']<2e-8
            if 'negative_control' in checks:
                assert checks['negative_control']['maximum_covariance_error']<2e-8
                assert not checks['negative_control']['affine_closure']
        if not args.smoke:
            result['pair_gram_max_errors']={}
            for suffix in ('23','32'):
                keys=[key for key in arrays if key.startswith('A'+suffix+'_gram')]
                result['pair_gram_max_errors'][suffix]=max(float(np.max(abs(arrays[key]-arrays['B'+key[1:]]))) for key in keys)
        save()
    result['relay_flush_ok']=progress.flush_ok
    result['relay_shutdown_timeout']=progress.shutdown_timeout_used
    result['seconds']=time.perf_counter()-started
    save()
    print(json.dumps({'seconds':result['seconds'],'relay_connected':result['relay_connected'],
                      'relay_flush_ok':result['relay_flush_ok'],'models':list(result['models'])}))


if __name__=='__main__':
    main()

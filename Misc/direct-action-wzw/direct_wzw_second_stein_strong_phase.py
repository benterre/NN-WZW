"""Nonoscillatory strong-phase extension of the second-control cubic toy.

Conditionally integrate y,z in exp[-(y^2+z^2)/2-i*eta*x*y*z]. The remaining
one-dimensional integral is real and nonoscillatory. Independent finite
Gauss-Hermite rules integrate the polynomial ratio-influence variances.
This is a toy identity/variance test, not a WZW comparison.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import math
from pathlib import Path

import numpy as np

from direct_wzw_planar_control import _write_json, protocol_hash
from direct_wzw_second_stein_control import second_control_fields


@lru_cache(maxsize=12)
def gaussian_interval_rule(order,bound):
    x,weights=np.polynomial.legendre.leggauss(order)
    x=x*bound
    return x,weights*bound*np.exp(-x*x/2)/np.sqrt(2*np.pi)


def conditional_reference(eta,order=768,bound=12.,a=1+.2j,b=.7-.35j):
    x,weights=gaussian_interval_rule(order,bound)
    t=eta*x
    d=1+t*t
    v=1/d
    cross=-1j*t/d
    conditional_partition=1/np.sqrt(d)

    @lru_cache(maxsize=None)
    def moment(p,q):
        if p<0 or q<0: return np.zeros_like(x,dtype=complex)
        if (p+q)%2: return np.zeros_like(x,dtype=complex)
        if p==q==0: return np.ones_like(x,dtype=complex)
        if p:
            return (p-1)*v*moment(p-2,q)+q*cross*moment(p-1,q-1)
        return (q-1)*v*moment(0,q-2)

    product=a*b
    conditional_raw=product*(x**4+4*x*x/d+(8-4*t*t)/d**2)
    conditional_first=15*product-3j*product*eta*x*((x*x+5)*moment(1,1)+moment(3,1)+moment(1,3))
    conditional_second=15*product-product*eta**2/5*(
        18*x*x*moment(2,2)
        +(3*x*x+43)*(moment(2,2)+x*x*(moment(2,0)+moment(0,2)))
        +3*(moment(4,2)+moment(2,4)+x*x*(moment(4,0)+2*moment(2,2)+moment(0,4))))
    mean_phase=weights@conditional_partition
    means={key:weights@(conditional_partition*value)/mean_phase
           for key,value in [('raw',conditional_raw),('first',conditional_first),('second',conditional_second)]}
    # Rigorous tail bounds for the positive conditional partition and the
    # raw numerator: |conditional raw/ab| <= x^4+4x^2+9.
    density=math.exp(-bound*bound/2)/math.sqrt(2*math.pi)
    tail0=.5*math.erfc(bound/math.sqrt(2))
    tail2=bound*density+tail0
    tail4=bound**3*density+3*tail2
    return {'order':order,'bound':bound,'eta':eta,'mean_phase':float(mean_phase),'means':means,
            'first_identity_error':float(abs(means['first']-means['raw'])),
            'second_identity_error':float(abs(means['second']-means['raw'])),
            'phase_truncation_bound':2*tail0,
            'raw_numerator_truncation_bound':2*abs(product)*(tail4+4*tail2+9*tail0),
            'x':x,'gaussian_interval_weights':weights,'conditional_partition':conditional_partition,
            'conditional_raw':conditional_raw,'conditional_first':conditional_first,
            'conditional_second':conditional_second}


def polynomial_variances(eta,reference,mean_phase,order=12,a=1+.2j,b=.7-.35j):
    x,weights=np.polynomial.hermite.hermgauss(order)
    x,weights=np.sqrt(2)*x,weights/np.sqrt(np.pi)
    q=np.stack(np.meshgrid(x,x,x,indexing='ij'),axis=-1).reshape(-1,3)
    probability=np.prod(np.stack(np.meshgrid(weights,weights,weights,indexing='ij'),axis=-1),axis=-1).ravel()
    values=second_control_fields(q,eta,a,b)
    # There is NO phase oscillation in this integral: |phase|=1 exactly.
    variances={key:float(probability@(abs(values[key]-reference)**2)/abs(mean_phase)**2)
               for key in ('raw','first','second')}
    return variances


def run(output):
    output=Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('use a new output directory')
    output.mkdir(parents=True,exist_ok=True)
    protocol={'model':'same 3D Gaussian cubic-phase toy; not WZW',
              'etas':[1.,2.,4.],'a':{'real':1.,'imag':.2},'b':{'real':.7,'imag':-.35},
              'reference_method':'analytic conditional complex Gaussian y,z moments; nonoscillatory 1D x integral',
              'reference_orders':[384,768,1152],'gaussian_interval_bound':12.,
              'variance_method':'polynomial complex-ratio influence integral under positive Gaussian; |phase|=1',
              'variance_orders':[8,12],
              'acceptance':{'identity_absolute_error':1e-8,'last_refinement_absolute_change':1e-8,
                            'variance_refinement_relative_change':1e-11},
              'known_wzw_inputs':False,'interpretation':'matching a toy average phase does not equate it with a many-mode WZW ensemble'}
    _write_json(output/'protocol.json',{'protocol':protocol,'sha256':protocol_hash(protocol)})
    a,b=complex(**protocol['a']),complex(**protocol['b'])
    rows=[]
    for eta in protocol['etas']:
        sequence=[conditional_reference(eta,order,protocol['gaussian_interval_bound'],a,b)
                  for order in protocol['reference_orders']]
        fine=sequence[-1]
        variances=[polynomial_variances(eta,fine['means']['raw'],fine['mean_phase'],order,a,b)
                   for order in protocol['variance_orders']]
        row={key:value for key,value in fine.items() if not isinstance(value,np.ndarray)}
        row['ratio_influence_variances']=variances[-1]
        row['first_to_second_variance_reduction']=variances[-1]['first']/variances[-1]['second']
        row['raw_to_first_variance_reduction']=variances[-1]['raw']/variances[-1]['first']
        row['raw_to_second_variance_reduction']=variances[-1]['raw']/variances[-1]['second']
        row['last_reference_refinement_change']=float(max(abs(sequence[-1]['means'][key]-sequence[-2]['means'][key])
                                                          for key in ('raw','first','second')))
        row['variance_refinement_relative_change']=max(abs(variances[0][key]-variances[1][key])/variances[1][key]
                                                       for key in ('raw','first','second'))
        row['reference_refinement']=[{key:value for key,value in item.items() if not isinstance(value,np.ndarray)} for item in sequence]
        criteria=protocol['acceptance']
        row['quadrature_and_identity_pass']=(max(row['first_identity_error'],row['second_identity_error'])<criteria['identity_absolute_error']
                                             and row['last_reference_refinement_change']<criteria['last_refinement_absolute_change']
                                             and row['variance_refinement_relative_change']<criteria['variance_refinement_relative_change'])
        raw=output/f'eta{eta:g}.npz'
        np.savez_compressed(raw,**{key:value for key,value in fine.items() if isinstance(value,np.ndarray)})
        row['raw_file']=str(raw)
        rows.append(row)
        _write_json(output/'results.json',rows)
        print('eta',eta,'phase',fine['mean_phase'],'first/second',row['first_to_second_variance_reduction'],
              'identity',row['second_identity_error'],'refinement',row['last_reference_refinement_change'],
              'pass',row['quadrature_and_identity_pass'],flush=True)
    result={'protocol_sha256':protocol_hash(protocol),
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'strong-phase cubic toy; no WZW result','cases':rows}
    _write_json(output/'summary.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    run(args.output)


if __name__=='__main__':
    main()

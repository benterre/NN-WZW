"""Exact same-feature Fourier recipes for conditional covariance kernels.

This isolates an algebraic optimization of the fixed draft shared-W/common-eta
law. A covariance kernel is an empirical mean of per-feature functions, so its
product moments partition covariance factors, not their already integrated
Gaussian-amplitude factors. No Gaussian approximation to finite frequencies is
made here. See conditional_polynomial_audit.py for the exact first-stage Wick
collection. The caller must use only the common-W/common-phase draft law.
"""
from collections import Counter,defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import comb


@lru_cache(maxsize=65536)
def kernel_fourier(kernel,insertions):
    """Return (power, eta_charge, wave) -> Gaussian-integer coefficient.

    The common prefactor L*q**(-2*alpha) is omitted from every kernel. After
    multiplying r kernels and integrating one feature, it supplies the existing
    radial symbol's half_degree=r normalization and alpha compensation.
    """
    kind,(d,left),(e,right)=kernel
    out=defaultdict(complex)
    if kind=='S':
        power=d+e+2
        for sigma,tau in product([-1,1],repeat=2):
            wave=[0]*insertions;wave[left]+=sigma;wave[right]+=tau
            out[power,sigma+tau,tuple(wave)]+=-1j**(sigma*(d+1)+tau*(e+1))
    elif kind in ('G','H'):
        power=d+e+1
        for sigma in [-1,1]:
            wave=[0]*insertions;wave[left]+=sigma
            if kind=='G':
                wave[right]+=sigma;coefficient=1j**(sigma*(d+e))
            else:
                wave[right]-=sigma;coefficient=sigma*1j**(1+sigma*(d-e))
            out[power,0,tuple(wave)]+=coefficient
    else:raise ValueError(kind)
    return {key:(int(value.real),int(value.imag)) for key,value in out.items() if value}


def cmul(left,right):
    return left[0]*right[0]-left[1]*right[1],left[0]*right[1]+left[1]*right[0]


@lru_cache(maxsize=131072)
def kernel_recipe(kernels,insertions):
    """Same-index block: convolve first, then integrate the common scalar phase."""
    terms={(0,0,(0,)*insertions):(1,0)}
    for kernel in kernels:
        updated=defaultdict(lambda:(0,0))
        for (power,phase,wave),left in terms.items():
            for (other_power,other_phase,other_wave),right in kernel_fourier(kernel,insertions).items():
                key=power+other_power,phase+other_phase,tuple(a+b for a,b in zip(wave,other_wave))
                a,b=updated[key];c,d=cmul(left,right);updated[key]=a+c,b+d
        terms={key:value for key,value in updated.items() if value!=(0,0)}
    result=defaultdict(lambda:(0,0))
    for (power,phase,wave),value in terms.items():
        if phase or value==(0,0) or (not any(wave) and power>0):continue
        # Angular integration contributes i**power J_power; the radial backend
        # already supplies exp(-i*power*arg(sum wave*z)). Normalize +/- waves.
        factor=1j**power
        value=cmul(value,(int(factor.real),int(factor.imag)))
        if next((entry for entry in wave if entry),1)<0:
            wave=tuple(-entry for entry in wave)
            value=tuple(v*(-1)**power for v in value)
        key=len(kernels),power,wave
        a,b=result[key];result[key]=a+value[0],b+value[1]
    return {key:(F(value[0]),F(value[1])) for key,value in result.items() if value!=(0,0)}


@lru_cache(maxsize=65536)
def kernel_block_choices(kernels):
    """First-block set partitions, with repeated-kernel multiplicities exact."""
    if not kernels:return ()
    counts=Counter(kernels);types=sorted(counts);first=kernels[0];out=[]
    ranges=[range(1,counts[k]+1) if k==first else range(counts[k]+1) for k in types]
    for selected in product(*ranges):
        block=[];rest=[];multiplicity=1
        for kernel,count in zip(types,selected):
            block.extend([kernel]*count);rest.extend([kernel]*(counts[kernel]-count))
            multiplicity*=comb(counts[kernel]-int(kernel==first),count-int(kernel==first))
        out.append((tuple(block),tuple(rest),multiplicity))
    return tuple(out)

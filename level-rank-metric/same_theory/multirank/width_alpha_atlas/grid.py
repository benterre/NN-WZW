"""Coordinates and stable, full-polynomial evaluation for the dense bias atlas."""
from __future__ import annotations
import numpy as np


def integer_widths(q=301, maximum=2**18):
    """Exactly q integer widths, endpoints and all powers of two included."""
    powers=set(2**j for j in range(int(np.log2(maximum))+1))
    required=powers|{1,int(maximum)}
    if q < len(required) or q > maximum:
        raise ValueError('Requested count cannot retain endpoints and powers of two')
    values=set(np.rint(np.geomspace(1,maximum,q)).astype(int))|required
    while len(values)>q:
        x=sorted(values)
        candidates=[(np.log(x[i+1]/x[i-1]),x[i]) for i in range(1,len(x)-1) if x[i] not in required]
        values.remove(min(candidates)[1])
    while len(values)<q:
        x=sorted(values)
        gaps=[(np.log(b/a),a,b) for a,b in zip(x[:-1],x[1:]) if b-a>1]
        _,a,b=max(gaps)
        values.add(min(b-1,max(a+1,int(round(np.sqrt(a*b))))))
    result=np.asarray(sorted(values),dtype=np.int64)
    assert len(result)==len(np.unique(result))==q
    assert result[0]==1 and result[-1]==maximum and required<=set(result)
    return result


def polynomial_delta(coefficients,widths):
    """Ignore c0; Kahan sum every inverse-width power, complex-valued."""
    c=np.asarray(coefficients);w=np.asarray(widths,dtype=float)
    ans=np.zeros(c.shape[:-1]+(len(w),),dtype=np.complex128)
    compensation=np.zeros_like(ans)
    for j in range(1,c.shape[-1]):
        term=c[...,j,None]*w**(-j)
        y=term-compensation;t=ans+y;compensation=(t-ans)-y;ans=t
    return ans


def polynomial_floor(coefficients,coefficient_errors,widths):
    c=np.asarray(coefficients);e=np.asarray(coefficient_errors);w=np.asarray(widths,dtype=float)
    total=np.zeros(c.shape[:-1]+(len(w),),dtype=float)
    for j in range(1,c.shape[-1]):
        total+=(e[...,j,None]+8*np.finfo(float).eps*np.abs(c[...,j,None]))*w**(-j)
    return total


def summarize_minima(alphas,error,floor,exact_zero):
    a=np.asarray(alphas);e=np.asarray(error);f=np.asarray(floor);z=np.asarray(exact_zero,dtype=bool)
    valid=np.isfinite(e)&np.isfinite(f)&(e>=0)&(f>=0)
    selectable=np.where(valid,e,np.inf);index=np.argmin(selectable,axis=0);columns=np.arange(e.shape[1])
    value=e[index,columns];local=f[index,columns]
    near=valid&(e<=1.05*value[None,:]+f+local[None,:])
    status=np.full(e.shape[1],'resolved',dtype='U16')
    status[(index==0)|(index==len(a)-1)]='boundary'
    status[value<=local]='unresolved'
    spread=np.max(np.where(valid,e,-np.inf),axis=0)-np.min(selectable,axis=0)
    flat=spread<=np.max(np.where(valid,f,0),axis=0)+local
    status[flat]='flat'
    status[z.all(axis=0)]='exact_zero'
    status[~valid.any(axis=0)]='failed'
    stars=a[index].copy();stars[np.isin(status,['flat','exact_zero','failed'])]=np.nan
    cells=np.zeros(e.shape,dtype=np.uint8);cells[(e<=f)&~z]=2;cells[z]=1;cells[~valid]=3
    return {'alpha_star':stars,'minimum_error':value,'near_optimal':near,'minimum_status':status,'cell_status':cells}

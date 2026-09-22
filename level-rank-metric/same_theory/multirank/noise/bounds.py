"""Positive-moment bounds for every entry and the full raw covariance.

These are analytic inequalities, not a diagonal approximation. Numerical
normalizers are evaluated by finite-interval quadrature, whose numerical
error is reported separately from the analytic inequality.
"""
from collections import defaultdict
from functools import lru_cache
from math import comb, lgamma
import numpy as np
from scipy.special import logsumexp


class Bounds:
    def __init__(self,law,alpha,width):
        self.law,self.alpha,self.width=law,float(alpha),float(width)

    @lru_cache(None)
    def feature_log_moment(self,scalar,derivative,q):
        d=derivative+(1 if scalar else .5)
        a=self.alpha
        return (q*np.log(4 if scalar else 2)+(q-1)*self.law.logL(a)+
                self.law.logL(q*d-(q-1)*a)+2*q*d*np.log(self.law.p0))

    @lru_cache(None)
    def field_log_norm(self,scalar,derivative,order):
        assert order%2==0
        q=order//2;m=self.width
        mu=np.array([0.]+[self.feature_log_moment(scalar,derivative,j) for j in range(1,q+1)])
        if np.isinf(m):logmoment=q*mu[1]
        else:
            bell=np.full((q+1,q+1),-np.inf);bell[0,0]=0.
            for n in range(1,q+1):
                for b in range(1,n+1):
                    bell[n,b]=logsumexp([np.log(comb(n-1,j-1))+mu[j]+bell[n-j,b-1]
                                        for j in range(1,n-b+2)])
            fall=0.;terms=[]
            for b in range(1,min(q,int(m))+1):
                fall+=np.log(m-b+1)
                terms.append(fall+bell[q,b]-q*np.log(m))
            logmoment=logsumexp(terms)
        doublefact=lgamma(2*q+1)-q*np.log(2)-lgamma(q+1)
        return (doublefact+logmoment)/order

    def operator_log_norm(self,op,order):
        values=[]
        for mon,coefficient in op.items():
            pools=defaultdict(list)
            for kind,sid,d in mon:pools[(kind=='s',sid)].append((kind,d))
            value=np.log(abs(coefficient))
            for fields in pools.values():
                degree=len(fields)
                value+=sum(self.field_log_norm(k=='s',d,order*degree) for k,d in fields)
            values.append(value)
        return logsumexp(values)

    def bank_log_bounds(self,model,patterns,positions,scale,order=2):
        ops={i:op for i,op in enumerate(model['currents'])};ops['T']=model['stress']
        cache={};out=[]
        for pat in patterns:
            for key in set(pat):
                if (key,len(pat)) not in cache:
                    cache[key,len(pat)]=self.operator_log_norm(ops[key],order*len(pat))
            unscaled=sum(cache[(key,len(pat))] for key in pat)
            for z in positions:out.append(order*(np.log(abs(scale(pat,z[:len(pat)])))+unscaled))
        return np.array(out)

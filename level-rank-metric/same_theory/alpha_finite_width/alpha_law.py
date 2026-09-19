"""Normalized positive finite-annulus law. No accelerator imports."""
from dataclasses import dataclass
import numpy as np
from scipy.integrate import quad
from scipy.special import logsumexp, roots_legendre


@dataclass(frozen=True)
class Law:
    ir: float = .03
    uv: float = 24.
    eps: float = .3
    p0: float = 1.

    def __post_init__(self):
        if not (0 < self.ir < self.uv and self.eps >= 0 and self.p0 > 0):
            raise ValueError('Positive ordered finite endpoints and nonnegative damping required')

    def logL(self, alpha):
        a=float(alpha); lo=np.log(self.ir/self.p0); hi=np.log(self.uv/self.p0)
        if self.eps == 0:
            x=2*a*(hi-lo)
            if abs(x)<1e-5:
                return np.log(hi-lo)+2*a*lo+np.log1p(x/2+x*x/6+x**3/24+x**4/120)
            return 2*a*lo+np.log(abs(np.expm1(x)))-np.log(abs(2*a)) if x<700 else 2*a*hi+np.log1p(-np.exp(-x))-np.log(2*a)
        mode=np.clip(np.log(2*a/(self.eps*self.p0)),lo,hi) if a>0 else lo
        peak=2*a*mode-self.eps*self.p0*np.exp(mode)
        integral=quad(lambda t:np.exp(2*a*t-self.eps*self.p0*np.exp(t)-peak),lo,hi,epsabs=2e-13,epsrel=2e-13)[0]
        return peak+np.log(integral)

    def L(self,alpha=0.): return np.exp(self.logL(alpha))

    def quadrature(self, order=20, step=.35):
        """Composite Gauss in p, with geometric intervals at the infrared end."""
        edges=[self.ir]
        while edges[-1]<self.uv:
            edges.append(min(self.uv,edges[-1]+min(step,max(.003,edges[-1]*.25))))
        x,w=roots_legendre(order); a=np.array(edges[:-1]); b=np.array(edges[1:])
        p=((a+b)[:,None]/2+(b-a)[:,None]*x/2).ravel()
        weights=((b-a)[:,None]*w/2).ravel()/p*np.exp(-self.eps*p)
        return p,weights

    def sample(self,rng,alpha,shape):
        """Exact rejection in log p using a piecewise exponential envelope.

        Uniform log bins have a separate exact supremum of the log-concave
        target. No inverse-CDF interpolation and no normalized product weights.
        """
        size=int(np.prod(shape)); lo,hi=np.log([self.ir,self.uv]); edges=np.linspace(lo,hi,129)
        a,b=edges[:-1],edges[1:]
        modes=np.clip(np.log(2*alpha/self.eps),a,b) if alpha>0 and self.eps>0 else (b if alpha>0 else a)
        top=2*alpha*(modes-np.log(self.p0))-self.eps*np.exp(modes)
        prob=np.exp(top-logsumexp(top)); result=np.empty(size); done=0
        while done<size:
            n=int((size-done)*1.1)+32; ix=rng.choice(len(a),size=n,p=prob)
            t=rng.uniform(a[ix],b[ix]); logf=2*alpha*(t-np.log(self.p0))-self.eps*np.exp(t)
            keep=np.log(rng.random(n))<=logf-top[ix]
            accepted=np.exp(t[keep]); count=min(size-done,len(accepted))
            result[done:done+count]=accepted[:count];done+=count
        return result.reshape(shape)

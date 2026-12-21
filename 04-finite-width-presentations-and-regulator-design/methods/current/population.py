"""Small response/calibration interface over freshly integrated gain components."""
from pathlib import Path
import numpy as np
from ensemble_adapter import load_program,value_jacobian,engineering_factor,realify
from run_study import DATA,PATTERNS,POSITIONS,FRESH,EXCLUDED,pattern_key


class PopulationBank:
    def __init__(self,name,regulator,alpha,width,*,bank="historical",order=40,integral_root=None):
        self.name,self.regulator,self.alpha,self.width=name,regulator,float(alpha),width
        self.patterns=EXCLUDED if bank=="excluded" else PATTERNS
        self.positions=FRESH if bank in ("fresh","excluded") else POSITIONS
        self.programs=[];self.components=[];self.references=[];self.continuum=[]
        self.bank=bank;self.order=order;self.loaded_bytes=0
        self.factors=np.array([engineering_factor(p,z) for p in self.patterns for z in self.positions])
        root=(Path(integral_root) if integral_root else DATA/"integrals")/bank
        for pi,pattern in enumerate(self.patterns):
            program=load_program(DATA/"compiled"/f"{name}_{pattern_key(pattern)}.pkl")
            values=[];refs=[];cont=[]
            for zi,z in enumerate(self.positions):
                path=root/f"{regulator}_{pi:02d}_g{zi}.npz"
                with np.load(path) as data:
                    if order=="continuum":
                        value=data[name+"_continuum"][:,None]
                    else:
                        alphas=data["alpha"]; ix=np.argmin(abs(alphas-alpha))
                        if abs(alphas[ix]-alpha)>1e-10:raise ValueError(("Alpha not integrated",alpha,alphas))
                        value=data[f"{name}_q{order}"][:,:,ix]
                    values.append(value)
                    refs.append(complex(data[name+"_reference"]))
                    cont.append(data[name+"_continuum"])
            comp=np.stack(values,axis=-1)
            self.loaded_bytes+=comp.nbytes
            self.programs.append(program);self.components.append(comp)
            self.references.extend(refs);self.continuum.append(np.stack(cont,axis=-1))
        self.reference=realify(np.asarray(self.references)*self.factors)
        self.n_parameters=len(self.programs[0].fields)
        self.fields=self.programs[0].fields

    def evaluate(self,theta=None,jacobian=False):
        theta=np.zeros(self.n_parameters) if theta is None else np.asarray(theta)
        vals=[];jac=[]
        for p,c in zip(self.programs,self.components):
            if jacobian:
                v,d=value_jacobian(p,c,theta,self.width if self.order!="continuum" else np.inf)
                jac.extend(d)
            else:
                x=0. if np.isinf(self.width) or self.order=="continuum" else 1/self.width
                integrated=np.zeros_like(c[:,0])
                for row in np.moveaxis(c,1,0)[::-1]:integrated=x*integrated+row
                v=np.exp(p.exponents@theta)@integrated
            vals.extend(v)
        values=np.asarray(vals)*self.factors
        if not jacobian:return realify(values)
        derivative=np.asarray(jac)*self.factors[:,None]
        return realify(values),realify(derivative)

    def polynomial(self,theta=None):
        """Exact integrated inverse-L coefficients, not a width fit."""
        theta=np.zeros(self.n_parameters) if theta is None else np.asarray(theta)
        degree=max(c.shape[1] for c in self.components)
        values=[]
        for p,c in zip(self.programs,self.components):
            result=np.tensordot(np.exp(p.exponents@theta),c,axes=(0,0))
            values.append(np.pad(result,((0,degree-len(result)),(0,0))))
        return np.concatenate(values,axis=1)*self.factors[None,:]

    def sector_errors(self,values):
        n=len(values)//2
        err=values-self.reference
        result={}
        for family in ("JJ","JJJ","JJJJ","TT","TJ","TJJ"):
            wanted=[]
            for i,p in enumerate(self.patterns):
                key=("TT" if p==("T","T") else "TJ" if len(p)==2 and p[0]=="T" else
                     "TJJ" if p[0]=="T" else "J"*len(p))
                if key==family:wanted.extend(range(i*len(self.positions),(i+1)*len(self.positions)))
            if wanted:
                ix=np.r_[wanted,np.array(wanted)+n]
                result[family]=dict(absolute_RMS=float(np.linalg.norm(err[ix])/np.sqrt(len(ix))),
                    full_metric_squared_contribution=float(err[ix]@err[ix]/len(values)),
                    target_RMS=float(np.linalg.norm(self.reference[ix])/np.sqrt(len(ix))))
        return result

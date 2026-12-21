"""Reusable common realified observables and their actual ensemble response."""
from pathlib import Path
import pickle
import numpy as np
from build_probes import PATTERNS,POSITIONS

def probe_scale(pattern,z):
    if len(pattern)==2:
        return (z[0]-z[1])**(sum(2 if c=='T' else 1 for c in pattern))
    if len(pattern)==3:
        if pattern[0]=='T':return (z[0]-z[1])**2*(z[0]-z[2])**2
        return (z[0]-z[1])*(z[1]-z[2])*(z[2]-z[0])
    return (z[0]-z[1])**2*(z[2]-z[3])**2

class PhysicalModel:
    def __init__(self,programs):
        self.programs=programs;self.fields=programs[0].fields
        self.scales=np.asarray([probe_scale(p,z) for p in PATTERNS for z in POSITIONS])
        self.train_complex=np.asarray([i for i in range(len(programs)) if i%4==0 and i//4 not in [1,6,8]])
        self.cal_complex=np.asarray([i for i in range(len(programs)) if i%4==1])
        self.test_complex=np.asarray([i for i in range(len(programs)) if i%4>=2 or i//4 in [1,6,8]])
        n=len(programs)
        self.train=np.r_[self.train_complex,self.train_complex+n]
        self.cal=np.r_[self.cal_complex,self.cal_complex+n]
        self.test=np.r_[self.test_complex,self.test_complex+n]
        # Historical test is the discovery holdout. Once calibration is used
        # in fitting, exclude its three overlapping withheld-pattern entries.
        self.heldout_after_calibration=np.setdiff1d(self.test,self.cal)
        # W=I/(2*number of complex probes) in these FIXED scaled coordinates.
        self.weight=1/(2*n)

    @classmethod
    def load(cls,directory,name):
        with (Path(directory)/f'{name}_programs.pkl').open('rb') as f:return cls(pickle.load(f))

    def evaluate(self,eta=None,epsilon=0.,jacobian=False,edge_factors=None):
        if jacobian:
            values=[];grad=[]
            for i,p in enumerate(self.programs):
                v,d=p.evaluate(eta,epsilon,None if edge_factors is None else edge_factors[i],True)
                values.append(v*self.scales[i]);grad.append(d*self.scales[i])
            values=np.asarray(values);grad=np.asarray(grad)
            return np.r_[values.real,values.imag],np.concatenate([grad.real,grad.imag],axis=0)
        values=np.asarray([p.evaluate(eta,epsilon,None if edge_factors is None else edge_factors[i]) for i,p in enumerate(self.programs)])*self.scales
        return np.r_[values.real,values.imag]

    def correlator(self,pattern,positions,eta=None,epsilon=0.,jacobian=False):
        """An unscaled complex correlator on new separated insertion points.

        Patterns are those actually compiled from the chosen current formulas.
        No affine/CFT formula is used to service a new position query.
        """
        import copy
        pattern=tuple(pattern)
        if pattern not in PATTERNS:raise ValueError('Compile the requested operator pattern first')
        if len(positions)!=len(pattern):raise ValueError('One position per operator is required')
        if len(set(positions))!=len(positions):raise ValueError('Contact configurations are excluded')
        q=copy.copy(self.programs[PATTERNS.index(pattern)*len(POSITIONS)])
        q.positions=np.asarray(positions,complex);q._terms_cache={}
        q.base=np.asarray([(q.positions[i]-q.positions[j])**(-n) for kind,s,i,j,n in q.edges],complex)
        q.radii=np.asarray([abs(q.positions[i]-q.positions[j]) for kind,s,i,j,n in q.edges])
        return q.evaluate(eta,epsilon,jacobian=jacobian)

    def distance(self,a,b,subset=None):
        r=np.asarray(a)-np.asarray(b)
        if subset is not None:r=r[subset]
        return float(np.linalg.norm(r)/np.sqrt(len(r)))

def geometry(d,residual,metric=None,ridge=1e-5):
    metric=np.eye(d.shape[1]) if metric is None else np.asarray(metric)
    root=np.linalg.cholesky(metric)
    a=np.linalg.solve(root,d.T).T # D M^(-T/2) with M=root*root.T
    u,s,v=np.linalg.svd(a,full_matrices=False)
    keep=s>max(1e-10,s[0]*1e-9);u=u[:,keep];s=s[keep];v=v[keep]
    projections=u.T@residual;perp=residual-u@projections
    norm2=max(float(residual@residual),1e-30)
    return dict(rank=int(len(s)),singular_values=s.tolist(),target_mass=(projections**2/norm2).tolist(),
        inaccessible_fraction=float(perp@perp/norm2),ridge_bias=float((perp@perp+np.sum((ridge/(s*s+ridge)*projections)**2))/norm2),
        minimum_cost_squared=float(np.sum((projections/s)**2)),minimum_cost_applies_to_full_target=bool(np.linalg.norm(perp)<1e-8*max(1,np.linalg.norm(residual)))),u,s,v

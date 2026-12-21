"""S5-C2 real fixed-lift reference-reduced Galerkin sewing.
The complex-bilinear chiral sewing identity is tested separately; no complex
Hermitian inverse is silently substituted for it. Compression generally fails
null descent, so the chosen reference lift is part of the finite task.
"""
from paths import *
import numpy as np,torch,importlib.util,time
spec=importlib.util.spec_from_file_location('frozen_p2f',OLD/'scripts/run_phase2f_charged_training.py');F=importlib.util.module_from_spec(spec);spec.loader.exec_module(F)
CP=F.CP
DT=torch.float64
CONFIGS=[('su2_3',6,6),('su2_3',8,6),('su2_3',10,6),('su3_2',6,6),('su3_2',8,6)]

def inverse_sqrt(g):
 w,v=np.linalg.eigh(g)
 if w.min()<=0:raise ValueError('reference reduced metric not positive')
 return (v/np.sqrt(w))@v.T

def regularized_inverse_action(g,c,metric,tau):
 # Whiten with the REFERENCE form, not a Q-dependent numerical rank.
 W=torch.tensor(inverse_sqrt(np.asarray(metric)),dtype=DT)
 a=W.T@g@W;b=W.T@c
 return W@(a@torch.linalg.solve(a@a+tau*tau*torch.eye(len(a),dtype=DT),b))

class ReducedTask:
 def __init__(self,name,mm,mp,tau=.01,width=4,depth=None):
  t0=time.perf_counter();self.name=name;self.mm=mm;self.mp=mp;self.m=mm+mp;self.tau=tau
  F.N_REF=F.N_REF_BY_SIDE[name] if depth is None else depth;F.WIDTH_REF=width
  self.task,self.blocks,self.kz,self.maps=F.build_task(F.side_data(name),mm,mp)
  F.calibrate_primaries(self.task,self.blocks)
  self.task.freeze_quotient({l:self.blocks[l].module for l,_ in self.task.channels},1e-9)
  self.lifts={};self.nulls={};self.reference_grams={};self.c={};self.d={};self.reference={};self.spectra={}
  for label,_ in self.task.channels:
   mod=self.blocks[label].module;ls=[];ns=[];gs=[];cs=[];ds=[];refs=[];spectra=[]
   for n in range(self.task.n_max+1):
    scale=mod.gram_scaling(n);gn=mod.normalised_gram(n);ev,evec=np.linalg.eigh(gn);keep=ev>1e-9*max(1.,abs(ev).max())
    U=evec[:,keep]/scale[:,None];N=evec[:,~keep]/scale[:,None];G=np.asarray(mod.gram(n),float);H=U.T@G@U;L=U@inverse_sqrt(H)
    C=np.real(self.task.ccov[label][n]).reshape(len(G),-1);D=np.real(self.task.dcov[label][n]).reshape(len(G),-1)
    c=L.T@C;d=L.T@D
    # The finite reference uses the same reduced soft inverse as compression.
    h=L.T@G@L;inv=h@np.linalg.solve(h@h+tau*tau*np.eye(len(h)),c)
    refs.append(self.task.phi[label].numpy()@(d.T@inv).reshape(-1))
    ls.append(L);ns.append(N);gs.append(G);cs.append(C);ds.append(D)
    spectra.append({'grade':n,'full_dimension':len(G),'rank':int(keep.sum()),'normalized_eigenvalues':ev.tolist(),'reference_metric_identity_max':float(abs(h-np.eye(len(h))).max()),'null_ward_c_max':float(abs(N.T@C).max()) if N.size else 0.,'null_ward_d_max':float(abs(N.T@D).max()) if N.size else 0.})
   self.lifts[label]=ls;self.nulls[label]=ns;self.reference_grams[label]=gs;self.c[label]=cs;self.d[label]=ds;self.reference[label]=np.array(refs);self.spectra[label]=spectra
  self.reduced_cache={}
  for label,lifts in self.lifts.items():
   self.reduced_cache[label]=[]
   for n,L in enumerate(lifts):
    H=L.T@self.reference_grams[label][n]@L
    self.reduced_cache[label].append((torch.tensor(L,dtype=DT),torch.tensor(L.T@self.c[label][n],dtype=DT),torch.tensor(L.T@self.d[label][n],dtype=DT),torch.tensor(inverse_sqrt(H),dtype=DT)))
  self.symbol_cache={k:torch.tensor(a,dtype=DT) for k,a in self.task.symbol_np.items()}
  self.setup_seconds=time.perf_counter()-t0
 def grams(self,q):
  syms={k:q.T@a@q for k,a in self.symbol_cache.items()};ops={k:self.task.pattern.batch_values(v) for k,v in syms.items()};out={};norms={}
  for label,_ in self.task.channels:
   prim=self.task.primaries(q,label);norm=sum((x*x).sum() for x in prim);norms[label]=norm
   # Exact declared normalization; a near-zero primary is a failed evaluation.
   if float(norm.detach())<=1e-16:raise FloatingPointError('primary norm <=1e-16')
   prim=[x*torch.sqrt(self.task._primary_trace[label]/norm) for x in prim]
   cache={};mod=self.task.modules[label]
   out[label]=[]
   for n in range(self.task.n_max+1):
    states=CP.module_states(self.task.pattern,ops,mod.basis[n],prim,cache);out[label].append(states@states.T)
  return out,norms
 def coefficients(self,q,lifts=None,return_diagnostics=False):
  grams,norms=self.grams(q);out={};diags={}
  for label,_ in self.task.channels:
   coeff=[];dd=[]
   for n,g in enumerate(grams[label]):
    Ln=(self.lifts if lifts is None else lifts)[label][n]
    if lifts is None:
     L,c,d,W=self.reduced_cache[label][n];gr=L.T@g@L;a=W.T@gr@W;sol=W@(a@torch.linalg.solve(a@a+self.tau*self.tau*torch.eye(len(a),dtype=DT),W.T@c))
    else:
     L=torch.as_tensor(Ln,dtype=DT);H=Ln.T@self.reference_grams[label][n]@Ln;gr=L.T@g@L;c=L.T@torch.tensor(self.c[label][n],dtype=DT);d=L.T@torch.tensor(self.d[label][n],dtype=DT);sol=regularized_inverse_action(gr,c,H,self.tau)
    coeff.append(self.task.phi[label]@(d.T@sol).reshape(-1))
    if return_diagnostics:
     N=self.nulls[label][n];gn=g.detach().numpy();spec=np.linalg.eigvalsh(gr.detach().numpy());dd.append({'grade':n,'reduced_eigenvalues':spec,'null_state_gram_norm':float(np.linalg.norm(N.T@gn@N)) if N.size else 0.,'null_physical_cross_norm':float(np.linalg.norm(N.T@gn@Ln)) if N.size else 0.})
   out[label]=torch.stack(coeff);diags[label]=dd
  if return_diagnostics:return out,{'primary_raw_norm':{k:float(v.detach()) for k,v in norms.items()},'grades':diags}
  return out
 def curves(self,coef,x):return self.task.block(coef,np.asarray(x))
 def reference_curves(self,x):return F.reference_curves(self.reference,self.task.alphas,np.asarray(x))
 def certified_curves(self,x,terms=60):
  r0,r1=self.kz['residue_0'],self.kz['residue_1'];ans={}
  for label,_ in self.task.channels:
   v0=self.task.phi[label].numpy()@self.blocks[label].tensors[0].reshape(-1).real;a=float(self.task.alphas[label]);coeff=[v0];run=v0.astype(complex).copy()
   for n in range(1,terms):
    v=np.linalg.solve(r0-(a+n)*np.eye(len(r0)),r1@run);coeff.append(v);run=run+v
   ans[label]=np.array([[float(z)**(a+n) for n in range(terms)] for z in x])@np.array(coeff)
  return ans

def flag_chart(task):
 qh=task.ref.hardy_isometry(task.m_minus,task.m_plus);q0=np.linalg.qr(np.column_stack([qh,np.eye(task.ref.dim)]))[0]
 # fix the first m column signs to the actual Hardy frame
 for j in range(task.m):
  if np.dot(q0[:,j],qh[:,j])<0:q0[:,j]*=-1
 mm,mp=task.m_minus,task.m_plus;labels=[0]*mm+[1]*mp+[2]*(task.ref.dim-task.m)
 pairs=[(i,j) for i in range(task.ref.dim) for j in range(i+1,task.ref.dim) if labels[i]!=labels[j]]
 return q0,pairs

def frame(z,q0,pairs,m):
 A=torch.zeros((len(q0),len(q0)),dtype=DT);i,j=zip(*pairs);A[list(i),list(j)]=z;A[list(j),list(i)]=-z
 return torch.tensor(q0,dtype=DT)@torch.matrix_exp(A)[:,:m]

class FlagModel(torch.nn.Module):
 def __init__(self,kind,z0,seed):
  super().__init__();self.kind=kind
  if kind=='D' or kind=='P':self.z=torch.nn.Parameter(torch.tensor(z0,dtype=DT))
  else:
   gen=torch.Generator().manual_seed(seed);self.register_buffer('x',torch.randn(8,generator=gen,dtype=DT))
   self.w1=torch.nn.Parameter(torch.randn(8,32,generator=gen,dtype=DT)/np.sqrt(8));self.b1=torch.nn.Parameter(torch.zeros(32,dtype=DT));self.w2=torch.nn.Parameter(.001*torch.randn(32,len(z0),generator=gen,dtype=DT));h=torch.tanh(self.x@self.w1+self.b1)
   self.b2=torch.nn.Parameter(torch.tensor(z0,dtype=DT)-(h@self.w2).detach())
 def forward(self):return self.z if self.kind in ['D','P'] else torch.tanh(self.x@self.w1+self.b1)@self.w2+self.b2

def squared_error(pred,ref):return sum(((pred[l]-ref[l])**2).sum() for l in ref)/sum((ref[l]**2).sum() for l in ref)

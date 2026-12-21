"""Learner-only S2/S3 orbit-pooled full_local encoder. No backend imports."""
import numpy as np,itertools,time

def pool_matrix(orbits,n):
 p=np.zeros((len(orbits),n))
 for a,o in enumerate(orbits):p[a,o]=1/len(o)
 return p

def group_weights(triples):
 keys=[tuple(sorted(t)) for t in triples];n={k:keys.count(k) for k in set(keys)}
 return np.array([1/n[k]/len(n) for k in keys])
def fit_scaler(features,orbits,triples):
 ids=sorted(set(i for t in triples for a in t for i in orbits[a]));x=features[ids];mu=x.mean(0);sd=x.std(0);sd[sd<1e-12]=1.;return mu,sd

class Model:
 def __init__(self,d,seed,sym='S2'):
  rng=np.random.default_rng(seed);self.sym=sym
  def W(a,b):return rng.normal(size=(a,b))*np.sqrt(2/(a+b))
  self.p={'W1':W(d,24),'b1':np.zeros(24),'W2':W(72,32),'b2':np.zeros(32),'W3':W(32,1),'b3':np.zeros(1)}
 def fwd(self,x,pool,triples):
  e=np.tanh(x@self.p['W1']+self.p['b1']);orbit=pool@e;idx=np.array(triples,int);a,b,c=[orbit[idx[:,j]] for j in range(3)]
  phi=np.concatenate([a+b,a*b,c],1) if self.sym=='S2' else np.concatenate([a+b+c,a*b+a*c+b*c,a*b*c],1)
  h=np.tanh(phi@self.p['W2']+self.p['b2']);out=(h@self.p['W3']+self.p['b3']).ravel()
  return out,(e,orbit,idx,a,b,c,phi,h)
 def grad(self,x,pool,cache,dout):
  e,orbit,idx,a,b,c,phi,h=cache;v=dout[:,None];g={};g['W3']=h.T@v;g['b3']=v.sum(0);dh=(v@self.p['W3'].T)*(1-h*h);g['W2']=phi.T@dh;g['b2']=dh.sum(0);dp=dh@self.p['W2'].T;u,v,w=np.split(dp,3,axis=1)
  da,db,dc=(u+v*b,u+v*a,w) if self.sym=='S2' else (u+v*(b+c)+w*b*c,u+v*(a+c)+w*a*c,u+v*(a+b)+w*a*b)
  do=np.zeros_like(orbit)
  for j,d in enumerate([da,db,dc]):np.add.at(do,idx[:,j],d)
  de=(pool.T@do)*(1-e*e);g['W1']=x.T@de;g['b1']=de.sum(0);return g

def train(features,orbits,train_t,train_y,valid_t,valid_y,seed,lr=.01,epochs=500,sym='S2',select_every=25):
 t0=time.perf_counter();mu,sd=fit_scaler(features,orbits,train_t);x=(features-mu)/sd;pool=pool_matrix(orbits,len(features));model=Model(features.shape[1],seed,sym);state={k:(np.zeros_like(v),np.zeros_like(v)) for k,v in model.p.items()};weights=group_weights(train_t);vw=group_weights(valid_t);best=np.inf;bestp=None;hist=[];selected=0
 for ep in range(1,epochs+1):
  pr,cache=model.fwd(x,pool,train_t);grad=model.grad(x,pool,cache,2*weights*(pr-train_y))
  for k in model.p:
   m,v=state[k];m=.9*m+.1*grad[k];v=.999*v+.001*grad[k]**2;state[k]=(m,v);model.p[k]-=lr*m/(1-.9**ep)/(np.sqrt(v/(1-.999**ep))+1e-8)
  if ep%select_every==0:
   pv,_=model.fwd(x,pool,valid_t);vl=float(vw@abs(pv-valid_y));tp,_=model.fwd(x,pool,train_t);tl=float(weights@((tp-train_y)**2));hist.append({'epoch':ep,'train_group_MSE':tl,'validation_group_MAE':vl})
   if np.isfinite(vl) and vl<best:best=vl;bestp={k:v.copy() for k,v in model.p.items()};selected=ep
 if bestp is None:raise FloatingPointError('no finite validation checkpoint')
 model.p=bestp
 return model,{'mean':mu,'scale':sd,'selected_epoch':selected,'validation_group_MAE':best,'history':hist,'wall_seconds':time.perf_counter()-t0,'epochs':epochs,'seed':seed,'lr':lr,'symmetry':sym}

def predict(model,meta,features,orbits,triples):return model.fwd((features-meta['mean'])/meta['scale'],pool_matrix(orbits,len(features)),triples)[0]
def kernel_features(features,orbits,train_t):
 mu,sd=fit_scaler(features,orbits,train_t);x=(features-mu)/sd;rng=np.random.default_rng(4152026);W=rng.normal(size=(x.shape[1],32));b=rng.uniform(0,2*np.pi,size=32);emb=pool_matrix(orbits,len(x))@np.cos(x@W+b);return emb,mu,sd

def kernel_triples(emb,tri):
 idx=np.array(tri,int);a,b,c=[emb[idx[:,j]] for j in range(3)];return np.concatenate([a+b,a*b,c],1)
def kernel_fit(features,orbits,tri,y):
 e,mu,sd=kernel_features(features,orbits,tri);x=kernel_triples(e,tri);dist=((x[:,None,:]-x[None,:,:])**2).mean(2);positive=dist[dist>1e-12];scale=float(np.median(positive)) if len(positive) else 1.;K=np.exp(-dist/scale);weights=group_weights(tri);alpha=np.linalg.solve(K+.01*np.diag(1/weights/len(weights)),y)
 return {'embedding':e,'train_x':x,'alpha':alpha,'kernel_scale':scale,'ridge':.01,'mean':mu,'scale':sd}
def kernel_predict(state,tri):
 x=kernel_triples(state['embedding'],tri);dist=((x[:,None,:]-state['train_x'][None,:,:])**2).mean(2);return np.exp(-dist/state['kernel_scale'])@state['alpha']

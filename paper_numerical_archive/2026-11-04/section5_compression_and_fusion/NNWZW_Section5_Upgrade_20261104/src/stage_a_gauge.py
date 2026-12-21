from paths import *
from transfer_model import Model,pool_matrix,fit_scaler,group_weights
import numpy as np
rows=[]
for q in [3,5]:
 data=json.loads((ROOT/f'stage_a/partition_records/q{q}.json').read_text());p=next(r for r in data['partitions'] if r['seed']==1000)
 for side,tk,yk,sgi in [('source','source_fit','teacher_fitting_labels',1),('target','target_fit',None,0)]:
  meta=data['metadata'][side];features=np.array(meta['features']);tri=p[tk];y=np.array(p[yk]) if yk else np.sin(np.arange(len(tri)));mu,sd=fit_scaler(features,meta['orbits'],tri);x=(features-mu)/sd;model=Model(features.shape[1],440410,'S2');pool=pool_matrix(meta['orbits'],len(features));pr,cache=model.fwd(x,pool,tri);weights=group_weights(tri);g=model.grad(x,pool,cache,2*weights*(pr-y));delta=0.
  for sl,sr in data['gauges']:
   sig=[sl,sr][sgi];orb=[None]*q
   for a,ids in enumerate(meta['orbits']):orb[sig[a]]=ids
   tris=[tuple(sig[i] for i in t) for t in tri];mm,ss=fit_scaler(features,orb,tris);assert np.array_equal(mm,mu) and np.array_equal(ss,sd);pp,cc=model.fwd(x,pool_matrix(orb,len(features)),tris);gg=model.grad(x,pool_matrix(orb,len(features)),cc,2*group_weights(tris)*(pp-y));delta=max(delta,float(max(abs(pp-pr))),*[float(np.max(abs(gg[k]-g[k]))) for k in g]);assert delta<1e-10
  rows.append({'Q':q,'side':side,'relabelings_checked':len(data['gauges']),'forward_and_gradient_covariance_max':delta,'scaler_exact_covariance':True,'model_reuse_proof':'same initialization and identical rowwise objectives/gradients under relabeling imply identical deterministic Adam sequence and selected state; candidate concrete maps still cached separately'})
dump(ROOT/'stage_a/gauge_covariance.json',rows)

"""Scorer/replay metrics independent of all training loss implementations."""
import numpy as np,itertools

def errors(pred,y,triples):
 delta=np.abs(np.asarray(pred)-np.asarray(y));groups={}
 for t,e in zip(triples,delta):groups.setdefault(tuple(sorted(t)),[]).append(float(e))
 per={','.join(map(str,g)):float(np.mean(v)) for g,v in groups.items()}
 return {'group_MAE':float(np.mean(list(per.values()))),'ordered_MAE':float(delta.mean()),'group_errors':per,'n_groups':len(groups),'n_ordered':len(delta)}

def rrms(pred,reference,indices):
 num=den=0.
 for l in reference:
  a=np.asarray(pred[l])[indices];b=np.asarray(reference[l])[indices];num+=float(np.vdot(a-b,a-b).real);den+=float(np.vdot(b,b).real)
 return float(np.sqrt(num/den)) if den>0 else float('nan')

def paired_partition_simultaneous(values,boot=10000,seed=609401):
 # rows=paired partition units; columns=all prespecified contrasts across directions.
 x=np.asarray(values,float);rng=np.random.default_rng(seed);mu=x.mean(0);draw=np.array([x[rng.integers(len(x),size=len(x))].mean(0) for _ in range(boot)]);radius=float(np.quantile(np.max(abs(draw-mu),axis=1),.95))
 return {'means':mu.tolist(),'simultaneous_ci95':np.column_stack([mu-radius,mu+radius]).tolist(),'radius':radius,'replicates':boot,'unit':'paired partition means after initialization/relabeling averages; conditional fixed-tensor partition mechanism; no independent semantic-group/theory claim'}

def seed_interval(values):
 x=np.array(values,float);weights=np.array(list(itertools.product(range(len(x)),repeat=len(x))),int);means=x[weights].mean(1)
 return {'mean':float(x.mean()),'descriptive_bootstrap95':[float(np.quantile(means,.025)),float(np.quantile(means,.975))],'unit':'five fixed optimizer starts; descriptive finite-seed variability, not physical data or gate significance'}

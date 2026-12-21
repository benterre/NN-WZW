"""Saved neural-state NumPy replay plus independent Fourier GLS check; no training."""
from pathlib import Path
import json,hashlib
import numpy as np,torch
ROOT=Path(__file__).resolve().parent
freeze=json.loads((ROOT/'PREPARATION_FREEZE.json').read_text());assert freeze['source_sha256']==hashlib.sha256((ROOT/'preparation_family.py').read_bytes()).hexdigest()
result=json.loads((ROOT/'PREPARATION_CONFIRMATION.json').read_text());records=[]
for row in result['results']:
 out=ROOT/'confirmation'/f"family{row['family_seed']}_noise{row['noise_seed']}";a=np.load(out/'data_predictions.npz');s=a['s_test'][:,None];truth=a['test_truth'];H=a['target_test_design']
 scores={};delta=0
 for statefile,key,latentkey in [('source_neural.pt','source_neural_duality','source_neural_latent'),('target_neural_equal_total.pt','target_only_neural_equal_total','target_neural_latent')]:
  state={k:v.numpy() for k,v in torch.load(out/statefile,map_location='cpu').items()};v=s
  for layer in [0,2]:v=np.tanh(v@state[f'net.{layer}.weight'].T+state[f'net.{layer}.bias'])
  v=v@state['net.4.weight'].T+state['net.4.bias'];delta=max(delta,float(abs(v-a[latentkey]).max()));pred=np.einsum('nij,nj->ni',H,v);score=float(np.linalg.norm(pred-truth)/np.linalg.norm(truth));scores[key]=score;assert abs(score-row['RRMS'][key])<1e-10
 assert delta<1e-10
 # Independently assemble the source scalar design by explicit loops.
 def phi(x):return [1.,*np.sin(np.array([.7,1.4,2.1])*x),*np.cos(np.array([.7,1.4,2.1])*x)]
 X=[];ys=[]
 for sk,Hk,Yk in [(a['s_train'],a['source_training_design'],a['source_train']),(a['s_validation'],a['source_validation_design'],a['source_validation'])]:
  for si,hi,yi in zip(sk,Hk,Yk):
   for obsidx in range(2):X.append([p*hi[obsidx,j] for p in phi(si) for j in range(2)]);ys.append(yi[obsidx])
 X=np.array(X);ys=np.array(ys);prior=a['public_prior_variances'];C=np.linalg.solve(np.diag(1/prior)+X.T@X/.0004,X.T@ys/.0004).reshape(7,2)
 assert np.max(abs(C-a['source_GLS_coefficients']))<1e-10
 records.append(dict(family_seed=row['family_seed'],neural_max_delta=delta,source_GLS_coefficient_max_delta=float(abs(C-a['source_GLS_coefficients']).max()),scores=scores))
report=dict(status='PASS',scope='clean saved-state NumPy neural forward and independently assembled source Gaussian estimator; no new training',records=records,source_sha256=freeze['source_sha256'],max_neural_discrepancy=max(r['neural_max_delta'] for r in records))
(ROOT/'PREPARATION_REPLAY.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

"""Independent saved-state replay of separately frozen reverse direction."""
from pathlib import Path
import hashlib,json,numpy as np,torch
BASE=Path(__file__).resolve().parent;ROOT=BASE/'reverse';spec=json.loads((ROOT/'FREEZE.json').read_text())
for p,h in spec['dependencies_sha256'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
result=json.loads((ROOT/'CONFIRMATION.json').read_text());rows=[];trans=np.load(BASE/'KZ_TRANSPORTS.npz')
def phi(s):return np.column_stack([np.ones(len(s)),np.sin(s[:,None]*np.array([.7,1.4,2.1])),np.cos(s[:,None]*np.array([.7,1.4,2.1]))])
for r in result['results']:
 out=ROOT/'confirmation'/f"family{r['family_seed']}_noise{r['noise_seed']}";a=np.load(out/'data_predictions.npz');s=a['s_test'][:,None];truth=a['test_truth'];H=a['target_test_design'];scores={};delta=0
 for statefile,key,latentkey in [('source_neural.pt','source_neural_duality','source_neural_latent'),('target_neural_equal_total.pt','target_only_neural_equal_total','target_neural_latent')]:
  state={k:v.numpy() for k,v in torch.load(out/statefile,map_location='cpu').items()};v=s
  for layer in [0,2]:v=np.tanh(v@state[f'net.{layer}.weight'].T+state[f'net.{layer}.bias'])
  v=v@state['net.4.weight'].T+state['net.4.bias'];delta=max(delta,float(abs(v-a[latentkey]).max()));pred=np.einsum('nij,nj->ni',H,v);scores[key]=float(np.linalg.norm(pred-truth)/np.linalg.norm(truth));assert abs(scores[key]-r['RRMS'][key])<1e-10
 assert delta<1e-10
 X=[];ys=[]
 for sk,Hk,Yk in [(a['s_train'],a['source_training_design'],a['source_train']),(a['s_validation'],a['source_validation_design'],a['source_validation'])]:
  for features,hi,yi in zip(phi(sk),Hk,Yk):
   for i in range(2):X.append([p*hi[i,j] for p in features for j in range(2)]);ys.append(yi[i])
 X=np.array(X);c=np.linalg.solve(np.diag(1/a['public_prior_variances'])+X.T@X/.0004,X.T@np.array(ys)/.0004).reshape(7,2);dc=float(abs(c-a['source_GLS_coefficients']).max());assert dc<1e-10
 # supplementary Cartesian check does not amend the frozen paired-point gate.
 hcart=trans['A_test']@np.linalg.inv(a['P0']);truthcart=np.einsum('xij,sj->sxi',hcart,phi(a['s_test'])@a['truth_coefficients']);predcart=np.einsum('xij,sj->sxi',hcart,a['source_neural_latent']);cart=float(np.linalg.norm(predcart-truthcart)/np.linalg.norm(truthcart))
 rows.append(dict(family_seed=r['family_seed'],scores=scores,neural_max_delta=delta,source_GLS_coefficient_max_delta=dc,postconfirmation_supplementary_Cartesian_source_RRMS=cart))
report=dict(status='PASS',all_frozen_dependency_hashes_unchanged=True,scope='independentNumPyweights/GLScoefficientreplay; supplementalCartesian201controls×161crossratios notamendedprimarygate',records=rows,max_neural_discrepancy=max(r['neural_max_delta'] for r in rows),mean_postconfirmation_Cartesian_source_RRMS=float(np.mean([r['postconfirmation_supplementary_Cartesian_source_RRMS'] for r in rows])))
(ROOT/'REPLAY.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

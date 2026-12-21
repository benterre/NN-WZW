"""Post-confirmation supplementary Cartesian test; not a changed primary gate."""
from pathlib import Path
import numpy as np,json,torch
ROOT=Path(__file__).resolve().parent
transport=np.load(ROOT/'KZ_TRANSPORTS.npz');conf=json.loads((ROOT/'PREPARATION_CONFIRMATION.json').read_text());rows=[]
for row in conf['results']:
 a=np.load(ROOT/'confirmation'/f"family{row['family_seed']}_noise{row['noise_seed']}"/'data_predictions.npz');H=transport['B_test']@np.linalg.inv(a['P0']);s=a['s_test'];F=np.column_stack([np.ones(len(s)),np.sin(s[:,None]*np.array([.7,1.4,2.1])),np.cos(s[:,None]*np.array([.7,1.4,2.1]))]);latent=F@a['truth_coefficients'];truth=np.einsum('xij,sj->sxi',H,latent)
 score={}
 for key in ['source_neural_latent','target_neural_latent']:
  pred=np.einsum('xij,sj->sxi',H,a[key]);score[key]=float(np.linalg.norm(pred-truth)/np.linalg.norm(truth))
 rows.append(dict(family_seed=row['family_seed'],**score))
result=dict(status='SUPPLEMENTARY POST-CONFIRMATION TEST; no retraining or amended primary gate',learned_variable='ell(s), not crossratio propagation; KZ propagation is public exact physics',test_design='Cartesian201preparationcontrols x161crossratios(.1,.9); compare primarypaired201(s,x)positions',rows=rows,mean_source_neural_RRMS=float(np.mean([r['source_neural_latent'] for r in rows])))
(ROOT/'PREPARATION_CARTESIAN_CHECK.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

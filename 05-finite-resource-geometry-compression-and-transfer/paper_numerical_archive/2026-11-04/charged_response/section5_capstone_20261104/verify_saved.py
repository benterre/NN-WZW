"""Package-relative saved neural replay; no historical backend, training or network."""
from pathlib import Path
import hashlib,json
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
records=[]
for folder,summary_path in [(ROOT/'learning_probe',ROOT/'learning_probe/PREPARATION_CONFIRMATION.json'),
                            (ROOT/'learning_probe/reverse',ROOT/'learning_probe/reverse/CONFIRMATION.json')]:
    summary=json.loads(summary_path.read_text())
    for row in summary['results']:
        out=folder/'confirmation'/f"family{row['family_seed']}_noise{row['noise_seed']}"
        data=np.load(out/'data_predictions.npz')
        def forward(filename):
            state=torch.load(out/filename,map_location='cpu')
            state={k:v.numpy() for k,v in state.items()}
            x=data['s_test'][:,None]
            for i in [0,2]:
                x=np.tanh(x@state[f'net.{i}.weight'].T+state[f'net.{i}.bias'])
            return x@state['net.4.weight'].T+state['net.4.bias']
        source=forward('source_neural.pt');target=forward('target_neural_equal_total.pt')
        max_delta=max(float(abs(source-data['source_neural_latent']).max()),
                      float(abs(target-data['target_neural_latent']).max()))
        assert max_delta<1e-12
        design=data['target_test_design'];truth=data['test_truth']
        errors={}
        for key,latent in [('source_neural_duality',source),('target_only_neural_equal_total',target)]:
            pred=np.einsum('nij,nj->ni',design,latent)
            error=float(np.linalg.norm(pred-truth)/np.linalg.norm(truth))
            assert abs(error-row['RRMS'][key])<1e-12
            errors[key]=error
        records.append(dict(direction='reverse' if folder.name=='reverse' else 'forward',
                            family=row['family_seed'],max_forward_difference=max_delta,RRMS=errors))
forward_hash=json.loads((ROOT/'learning_probe/PREPARATION_FREEZE.json').read_text())['source_sha256']
assert hashlib.sha256((ROOT/'learning_probe/preparation_family.py').read_bytes()).hexdigest()==forward_hash
result={'status':'PASS','neural_selected_states_replayed':2*len(records),
        'max_forward_difference':max(r['max_forward_difference'] for r in records),
        'forward_frozen_source_unchanged':True,'training_fits':0,
        'historical_backend_required_for_this_check':False,'records':records}
(ROOT/'SAVED_STATE_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2))
